"""
backend/auth.py — Fail-Closed API Key & Signed Browser Session Token Auth
=========================================================================
Supports two distinct authentication paths:
  1. Browser clients (React UI):
     Short-lived HMAC-SHA256 tokens signed with `SESSION_SECRET` (never `API_KEY`).
     Tokens validate signature, expiry (`exp`), subject (`sub` == `phone`),
     and allowed browser origin (`Origin` / `Referer` against `FRONTEND_URLS`).
  2. Direct / hardware clients (ESP32-S3, CLI, tests):
     Constant-time `X-API-KEY` header check against server `API_KEY`.

Both paths strictly fail closed if the required server secret is missing,
empty, or still set to a placeholder value.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

from .config import Settings, get_settings, is_secret_configured

_VALID_SUBJECT_RE = re.compile(r"^[A-Za-z0-9._:@+-]{1,80}$")


class AuthError(Exception):
    """Structured auth failure carrying an HTTP status code and safe detail."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class AuthContext:
    """Verified authentication result attached to `request.state.auth`."""

    auth_type: str  # "api_key" | "session_token"
    subject: Optional[str] = None


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode((encoded + padding).encode("ascii"))


def _normalize_origin(raw_url: str) -> Optional[str]:
    if not raw_url:
        return None
    try:
        parsed = urlparse(raw_url.strip())
        if parsed.scheme in ("http", "https") and parsed.netloc:
            return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
    except Exception:
        return None
    return None


def get_allowed_browser_origins(settings: Optional[Settings] = None) -> set[str]:
    """Return allowed browser origins from `FRONTEND_URLS` plus localhost backend self-origin."""
    cfg = settings or get_settings()
    allowed: set[str] = set()
    for url in cfg.frontend_urls:
        norm = _normalize_origin(url)
        if norm:
            allowed.add(norm)
    # Allow local Swagger/same-origin testing on localhost/127.0.0.1 backend port
    allowed.add(f"http://localhost:{cfg.port}")
    allowed.add(f"http://127.0.0.1:{cfg.port}")
    return allowed


def validate_browser_origin(
    origin_header: Optional[str],
    referer_header: Optional[str],
    *,
    settings: Optional[Settings] = None,
) -> str:
    """Validate that a browser token request originates from an allowed local/configured origin."""
    cfg = settings or get_settings()
    allowed = get_allowed_browser_origins(cfg)

    candidate = _normalize_origin(origin_header or "")
    if not candidate and referer_header:
        candidate = _normalize_origin(referer_header)

    if not candidate or candidate not in allowed:
        raise AuthError(403, "Forbidden: Untrusted or missing browser origin")
    return candidate


def validate_subject(subject: str) -> str:
    cleaned = (subject or "").strip()
    if not _VALID_SUBJECT_RE.match(cleaned):
        raise AuthError(400, "Invalid session identity format")
    return cleaned


def issue_session_token(
    subject: str,
    *,
    origin: str,
    settings: Optional[Settings] = None,
    ttl_sec: Optional[int] = None,
    now: Optional[float] = None,
) -> tuple[str, int]:
    """Create a short-lived HMAC-SHA256 signed token bound to `subject` and `origin`."""
    cfg = settings or get_settings()
    if not is_secret_configured(cfg.session_secret):
        raise AuthError(503, "Session authentication is not configured on server")

    clean_sub = validate_subject(subject)
    lifetime = int(ttl_sec if ttl_sec is not None else cfg.session_token_ttl_sec)
    if lifetime <= 0:
        raise AuthError(500, "Invalid session token TTL configuration")

    issued_at = int(now if now is not None else time.time())
    expires_at = issued_at + lifetime
    payload = {
        "sub": clean_sub,
        "ori": origin,
        "iat": issued_at,
        "exp": expires_at,
        "jti": secrets.token_urlsafe(8),
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)

    sig = hmac.new(
        cfg.session_secret.strip().encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    token = f"{payload_b64}.{_b64url_encode(sig)}"
    return token, expires_at


def verify_session_token(
    token: str,
    *,
    origin_header: Optional[str] = None,
    referer_header: Optional[str] = None,
    expected_subject: Optional[str] = None,
    settings: Optional[Settings] = None,
    now: Optional[float] = None,
) -> AuthContext:
    """Verify HMAC signature, expiry, optional browser origin, and bound session identity."""
    cfg = settings or get_settings()
    if not is_secret_configured(cfg.session_secret):
        raise AuthError(503, "Session authentication is not configured on server")

    if not token or "." not in token:
        raise AuthError(401, "Unauthorized: Malformed session token")

    parts = token.strip().split(".")
    if len(parts) != 2:
        raise AuthError(401, "Unauthorized: Malformed session token")
    payload_b64, sig_b64 = parts

    expected_sig = hmac.new(
        cfg.session_secret.strip().encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()

    try:
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(actual_sig, expected_sig):
            raise AuthError(401, "Unauthorized: Invalid session token signature")
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except AuthError:
        raise
    except Exception as exc:
        raise AuthError(401, "Unauthorized: Invalid session token") from exc

    if not isinstance(payload, dict):
        raise AuthError(401, "Unauthorized: Invalid session token payload")

    sub = payload.get("sub")
    exp = payload.get("exp")
    iat = payload.get("iat")
    token_origin = payload.get("ori")

    if not isinstance(sub, str) or not _VALID_SUBJECT_RE.match(sub):
        raise AuthError(401, "Unauthorized: Invalid session subject")
    if not isinstance(exp, int) or not isinstance(iat, int):
        raise AuthError(401, "Unauthorized: Invalid token timestamps")

    current_ts = int(now if now is not None else time.time())
    if current_ts >= exp:
        raise AuthError(401, "Unauthorized: Session token expired")
    if iat > current_ts + 60:
        raise AuthError(401, "Unauthorized: Session token issued in the future")

    # If request supplies Origin or Referer, confirm it matches allowed origins & token origin
    req_origin = _normalize_origin(origin_header or "") or _normalize_origin(referer_header or "")
    if req_origin:
        if req_origin not in get_allowed_browser_origins(cfg):
            raise AuthError(403, "Forbidden: Untrusted browser origin")
        if token_origin and req_origin != token_origin:
            raise AuthError(403, "Forbidden: Session token origin mismatch")

    if expected_subject is not None and expected_subject.strip() and expected_subject.strip() != sub:
        raise AuthError(403, "Forbidden: Session identity mismatch")

    return AuthContext(auth_type="session_token", subject=sub)


def verify_api_key_header(client_key: Optional[str], *, settings: Optional[Settings] = None) -> AuthContext:
    """Fail-closed constant-time verification for `X-API-KEY` direct clients (e.g., ESP32-S3)."""
    cfg = settings or get_settings()
    if not is_secret_configured(cfg.api_key):
        raise AuthError(503, "API key authentication is not configured on server")

    if not client_key or not client_key.strip():
        raise AuthError(401, "Unauthorized: Missing X-API-KEY")

    if not hmac.compare_digest(client_key.strip(), cfg.api_key.strip()):
        raise AuthError(401, "Unauthorized: Invalid X-API-KEY")

    return AuthContext(auth_type="api_key", subject=None)


def authenticate_request(
    *,
    api_key_header: Optional[str],
    authorization_header: Optional[str],
    origin_header: Optional[str] = None,
    referer_header: Optional[str] = None,
    expected_subject: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> AuthContext:
    """
    Authenticate an incoming `/api/*` request via either `X-API-KEY` or
    `Authorization: Bearer <session_token>`. Strictly fails closed when secrets
    are missing or invalid.
    """
    cfg = settings or get_settings()

    if api_key_header is not None:
        return verify_api_key_header(api_key_header, settings=cfg)

    if authorization_header:
        scheme, _, token = authorization_header.partition(" ")
        if scheme.lower() == "bearer" and token.strip():
            return verify_session_token(
                token.strip(),
                origin_header=origin_header,
                referer_header=referer_header,
                expected_subject=expected_subject,
                settings=cfg,
            )
        raise AuthError(401, "Unauthorized: Invalid Authorization header format")

    # Fail closed with 503 if neither server secret is configured yet
    if not is_secret_configured(cfg.api_key) and not is_secret_configured(cfg.session_secret):
        raise AuthError(503, "Authentication secrets are not configured on server")

    raise AuthError(401, "Unauthorized: Missing authentication credentials")
