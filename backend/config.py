"""
backend/config.py — Lightweight Cloud-First Backend Configuration
==================================================================
Loads configuration from `.env` and environment variables without importing
or initializing any local AI models (no PyTorch, SentenceTransformers, or Ollama).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT_DIR / ".env"

_PLACEHOLDER_PREFIXES = (
    "your_",
    "change-this",
    "replace_",
    "placeholder",
    "<",
)
_PLACEHOLDER_EXACT = {"", "xxx", "none", "null", "dummy_key"}


def _parse_bool(raw: Optional[str], default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(raw: Optional[str], default: int, *, name: str) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _parse_float(raw: Optional[str], default: float, *, name: str) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc


def _parse_csv(raw: Optional[str], default: tuple[str, ...]) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return default
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    return items or default


def is_secret_configured(value: Optional[str]) -> bool:
    """Return True if a secret looks populated and is not an obvious placeholder."""
    if not value:
        return False
    cleaned = value.strip()
    lower = cleaned.lower()
    if lower in _PLACEHOLDER_EXACT:
        return False
    return not any(lower.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


@dataclass(frozen=True)
class Settings:
    """Immutable cloud-first application settings."""

    # Runtime & Safety
    app_env: str
    allow_local_models: bool
    host: str
    port: int

    # Cloud LLM Providers (Groq primary; NVIDIA optional in later phase)
    model_provider: str
    provider_priority: tuple[str, ...]
    groq_api_key: Optional[str] = field(repr=False)
    groq_base_url: str
    groq_model: str
    groq_model_priority: tuple[str, ...]
    groq_models_cache_ttl: float
    groq_timeout_sec: float
    nvidia_nim_api_key: Optional[str] = field(repr=False)
    nvidia_nim_api_base: str
    nvidia_models: tuple[str, ...]
    llm_max_tokens: int
    llm_temperature: float
    llm_top_p: float
    llm_cooldown_sec: float

    # Cloud Embeddings & Voice (Cloudflare Qwen primary; Google Gemini voice/legacy)
    embedding_provider: str
    cloudflare_account_id: Optional[str] = field(repr=False)
    cloudflare_api_token: Optional[str] = field(repr=False)
    cloudflare_embedding_model: str
    cloudflare_embedding_dimension: int
    cloudflare_embedding_timeout_sec: float
    cloudflare_embedding_max_retries: int
    cloudflare_embedding_batch_size: int
    cloudflare_embedding_inter_batch_delay_sec: float
    gemini_api_key: Optional[str] = field(repr=False)
    gemini_api_key_secondary: Optional[str] = field(repr=False)
    gemini_tts_backup_api_key: Optional[str] = field(repr=False)
    gemini_embedding_model: str
    gemini_embedding_dimension: int
    gemini_embedding_timeout_sec: float
    gemini_embedding_max_retries: int
    gemini_embedding_batch_size: int
    gemini_embedding_max_texts_per_min: int
    gemini_embedding_max_tokens_per_min: int
    gemini_embedding_inter_batch_delay_sec: float

    # Paths, Index Selection & Retrieval
    data_dir: Path
    faiss_dir: Path
    active_index_mode: str
    sample_index_dir: Path
    sample_index_prefix: str
    full_index_dir: Path
    full_index_prefix: str
    full_sqlite_db_path: Path
    backup_dir: Path
    retrieval_k: int
    dense_top_n: int
    sparse_top_n: int

    # Local Dev Storage (SQLite) & Optional External DB/Cache
    use_sqlite: bool
    sqlite_db_path: Path
    database_url: Optional[str] = field(repr=False)
    redis_url: Optional[str] = field(repr=False)
    session_ttl: int
    cache_ttl: int

    # Optional Web Search
    serpapi_key: Optional[str] = field(repr=False)
    serp_always_search: bool
    serp_site_restrict: str
    serp_max_results: int

    # Security & Browser Session Auth
    api_key: Optional[str] = field(repr=False)
    session_secret: Optional[str] = field(repr=False)
    session_token_ttl_sec: int
    frontend_urls: tuple[str, ...]

    # Cloud Voice Models & Timeouts (defaults kept after non-default fields)
    groq_api_key_secondary: Optional[str] = field(default=None, repr=False)
    cloudflare_account_id_secondary: Optional[str] = field(default=None, repr=False)
    cloudflare_api_token_secondary: Optional[str] = field(default=None, repr=False)
    gemini_stt_model: str = "gemini-3.5-transcribe"
    gemini_tts_model: str = "gemini-3.8-flash-tts"
    gemini_tts_voice: str = "Kore"
    stt_timeout_sec: float = 30.0
    tts_timeout_sec: float = 60.0

    @property
    def groq_api_base(self) -> str:
        """Backwards-compatible alias for `groq_base_url`."""
        return self.groq_base_url

    def cloudflare_credentials(self) -> list[tuple[str, str]]:
        """Return configured Cloudflare (account_id, api_token) pairs (primary first, secondary fallback)."""
        creds: list[tuple[str, str]] = []
        for raw_id, raw_tok in (
            (self.cloudflare_account_id, self.cloudflare_api_token),
            (self.cloudflare_account_id_secondary, self.cloudflare_api_token_secondary),
        ):
            if is_secret_configured(raw_id) and is_secret_configured(raw_tok):
                pair = (raw_id.strip(), raw_tok.strip())
                if pair not in creds:
                    creds.append(pair)
        return creds

    @property
    def cloudflare_configured(self) -> bool:
        return bool(self.cloudflare_credentials())

    @property
    def active_embedding_model(self) -> str:
        if self.embedding_provider == "cloudflare":
            return self.cloudflare_embedding_model
        return self.gemini_embedding_model

    @property
    def active_embedding_dimension(self) -> int:
        if self.embedding_provider == "cloudflare":
            return self.cloudflare_embedding_dimension
        return self.gemini_embedding_dimension

    @property
    def gemini_configured(self) -> bool:
        return is_secret_configured(self.gemini_api_key) or is_secret_configured(
            self.gemini_api_key_secondary
        )

    def gemini_voice_api_keys(self) -> list[str]:
        """
        Return configured Gemini API keys ordered for voice isolation.

        Order is unchanged (secondary first, primary fallback) so the primary key
        stays available for RAG embedding quota. STT uses this list directly.
        """
        keys: list[str] = []
        for raw in (self.gemini_api_key_secondary, self.gemini_api_key):
            if is_secret_configured(raw):
                cleaned = raw.strip()
                if cleaned not in keys:
                    keys.append(cleaned)
        return keys

    def gemini_tts_api_keys(self) -> list[str]:
        """
        Return configured Gemini API keys for text-to-speech only.

        Order:
          1. `gemini_api_key`            - primary TTS key
          2. `gemini_tts_backup_api_key` - optional dedicated backup (rate-limit fallback)
          3. `gemini_api_key_secondary`  - existing secondary key (last-resort fallback)

        The TTS path in `backend/voice.py` walks this list once, retrying the next key
        only for transient provider failures (429/503/504). Permanent client errors
        (400/401/403) abort immediately without wasting another key.
        """
        keys: list[str] = []
        for raw in (
            self.gemini_api_key,
            self.gemini_tts_backup_api_key,
            self.gemini_api_key_secondary,
        ):
            if is_secret_configured(raw):
                cleaned = raw.strip()
                if cleaned not in keys:
                    keys.append(cleaned)
        return keys

    @property
    def groq_configured(self) -> bool:
        return is_secret_configured(self.groq_api_key) or is_secret_configured(
            self.groq_api_key_secondary
        )

    def groq_api_keys(self) -> list[str]:
        """Return configured Groq API keys ordered for LLM usage (primary first, secondary fallback)."""
        keys: list[str] = []
        for raw in (self.groq_api_key, self.groq_api_key_secondary):
            if is_secret_configured(raw):
                cleaned = raw.strip()
                if cleaned not in keys:
                    keys.append(cleaned)
        return keys

    def groq_voice_api_keys(self) -> list[str]:
        """
        Return configured Groq API keys ordered for Whisper STT isolation.

        Secondary key is tried first so voice transcription does not consume
        the primary chat LLM quota, falling back to primary if needed.
        """
        keys: list[str] = []
        for raw in (self.groq_api_key_secondary, self.groq_api_key):
            if is_secret_configured(raw):
                cleaned = raw.strip()
                if cleaned not in keys:
                    keys.append(cleaned)
        return keys

    @property
    def nvidia_configured(self) -> bool:
        return is_secret_configured(self.nvidia_nim_api_key)

    @property
    def api_key_configured(self) -> bool:
        return is_secret_configured(self.api_key)

    @property
    def session_secret_configured(self) -> bool:
        return is_secret_configured(self.session_secret)

    def redacted_summary(self) -> dict[str, object]:
        """Return safe non-secret diagnostics suitable for logs and verification."""
        return {
            "app_env": self.app_env,
            "allow_local_models": self.allow_local_models,
            "host": self.host,
            "port": self.port,
            "model_provider": self.model_provider,
            "provider_priority": list(self.provider_priority),
            "groq_configured": self.groq_configured,
            "groq_base_url": self.groq_base_url,
            "groq_model": self.groq_model,
            "groq_model_priority": list(self.groq_model_priority),
            "groq_timeout_sec": self.groq_timeout_sec,
            "nvidia_configured": self.nvidia_configured,
            "embedding_provider": self.embedding_provider,
            "cloudflare_configured": self.cloudflare_configured,
            "cloudflare_embedding_model": self.cloudflare_embedding_model,
            "cloudflare_embedding_dimension": self.cloudflare_embedding_dimension,
            "active_embedding_model": self.active_embedding_model,
            "active_embedding_dimension": self.active_embedding_dimension,
            "gemini_configured": self.gemini_configured,
            "gemini_embedding_model": self.gemini_embedding_model,
            "gemini_embedding_dimension": self.gemini_embedding_dimension,
            "gemini_embedding_timeout_sec": self.gemini_embedding_timeout_sec,
            "gemini_embedding_max_retries": self.gemini_embedding_max_retries,
            "gemini_embedding_batch_size": self.gemini_embedding_batch_size,
            "gemini_embedding_max_texts_per_min": self.gemini_embedding_max_texts_per_min,
            "gemini_embedding_max_tokens_per_min": self.gemini_embedding_max_tokens_per_min,
            "gemini_embedding_inter_batch_delay_sec": self.gemini_embedding_inter_batch_delay_sec,
            "active_index_mode": self.active_index_mode,
            "sample_index_dir": str(self.sample_index_dir),
            "sample_index_prefix": self.sample_index_prefix,
            "full_index_dir": str(self.full_index_dir),
            "full_index_prefix": self.full_index_prefix,
            "full_sqlite_db_path": str(self.full_sqlite_db_path),
            "backup_dir": str(self.backup_dir),
            "use_sqlite": self.use_sqlite,
            "sqlite_db_path": str(self.sqlite_db_path),
            "postgres_configured": bool(self.database_url),
            "redis_configured": bool(self.redis_url),
            "serpapi_configured": is_secret_configured(self.serpapi_key),
            "api_key_configured": self.api_key_configured,
            "session_secret_configured": self.session_secret_configured,
            "session_token_ttl_sec": self.session_token_ttl_sec,
            "frontend_urls": list(self.frontend_urls),
        }


def _resolve_repo_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (ROOT_DIR / p)


def load_settings(*, reload_env: bool = False, env_file: Optional[Path] = ENV_FILE) -> Settings:
    """Load settings from `.env` and environment variables."""
    if env_file is not None and env_file.exists():
        load_dotenv(env_file, override=reload_env)

    data_dir_raw = os.getenv("DATA_DIR", "data").strip() or "data"
    faiss_dir_raw = os.getenv("FAISS_DIR", "backend/faiss_store").strip() or "backend/faiss_store"
    sqlite_raw = os.getenv("SQLITE_DB_PATH", "data/gndec_assistant.db").strip() or "data/gndec_assistant.db"
    sample_index_raw = os.getenv("SAMPLE_INDEX_DIR", "data/sample_index").strip() or "data/sample_index"
    full_index_raw = os.getenv("FULL_INDEX_DIR", "data/full_index").strip() or "data/full_index"
    full_sqlite_raw = os.getenv("FULL_SQLITE_DB_PATH", "data/gndec_full.db").strip() or "data/gndec_full.db"
    backup_dir_raw = os.getenv("BACKUP_DIR", "data/backups").strip() or "data/backups"

    data_dir = _resolve_repo_path(data_dir_raw)
    faiss_dir = _resolve_repo_path(faiss_dir_raw)
    sqlite_db_path = _resolve_repo_path(sqlite_raw)
    sample_index_dir = _resolve_repo_path(sample_index_raw)
    full_index_dir = _resolve_repo_path(full_index_raw)
    full_sqlite_db_path = _resolve_repo_path(full_sqlite_raw)
    backup_dir = _resolve_repo_path(backup_dir_raw)

    active_index_mode = (os.getenv("ACTIVE_INDEX_MODE", "sample") or "sample").strip().lower()
    if active_index_mode not in {"sample", "full"}:
        raise ValueError(f"ACTIVE_INDEX_MODE must be 'sample' or 'full', got {active_index_mode!r}")

    sample_index_prefix = (os.getenv("SAMPLE_INDEX_PREFIX", "phase4b_sample") or "phase4b_sample").strip()
    full_index_prefix = (os.getenv("FULL_INDEX_PREFIX", "full_corpus") or "full_corpus").strip()

    emb_dim = _parse_int(os.getenv("GEMINI_EMBEDDING_DIMENSION"), 768, name="GEMINI_EMBEDDING_DIMENSION")
    if emb_dim <= 0 or emb_dim > 3072:
        raise ValueError(f"GEMINI_EMBEDDING_DIMENSION must be between 1 and 3072, got {emb_dim}")

    emb_timeout = _parse_float(
        os.getenv("GEMINI_EMBEDDING_TIMEOUT_SEC"), 30.0, name="GEMINI_EMBEDDING_TIMEOUT_SEC"
    )
    if emb_timeout <= 0:
        raise ValueError(f"GEMINI_EMBEDDING_TIMEOUT_SEC must be > 0, got {emb_timeout}")

    emb_retries = _parse_int(
        os.getenv("GEMINI_EMBEDDING_MAX_RETRIES"), 3, name="GEMINI_EMBEDDING_MAX_RETRIES"
    )
    if emb_retries < 0:
        raise ValueError(f"GEMINI_EMBEDDING_MAX_RETRIES must be >= 0, got {emb_retries}")

    emb_batch_size = _parse_int(
        os.getenv("GEMINI_EMBEDDING_BATCH_SIZE"), 16, name="GEMINI_EMBEDDING_BATCH_SIZE"
    )
    if emb_batch_size <= 0 or emb_batch_size > 100:
        raise ValueError(f"GEMINI_EMBEDDING_BATCH_SIZE must be 1..100, got {emb_batch_size}")

    emb_max_texts = _parse_int(
        os.getenv("GEMINI_EMBEDDING_MAX_TEXTS_PER_MIN"), 80, name="GEMINI_EMBEDDING_MAX_TEXTS_PER_MIN"
    )
    if emb_max_texts <= 0:
        raise ValueError(f"GEMINI_EMBEDDING_MAX_TEXTS_PER_MIN must be > 0, got {emb_max_texts}")

    emb_max_tokens = _parse_int(
        os.getenv("GEMINI_EMBEDDING_MAX_TOKENS_PER_MIN"), 24000, name="GEMINI_EMBEDDING_MAX_TOKENS_PER_MIN"
    )
    if emb_max_tokens < 100:
        raise ValueError(f"GEMINI_EMBEDDING_MAX_TOKENS_PER_MIN must be >= 100, got {emb_max_tokens}")

    emb_delay = _parse_float(
        os.getenv("GEMINI_EMBEDDING_INTER_BATCH_DELAY_SEC"),
        0.5,
        name="GEMINI_EMBEDDING_INTER_BATCH_DELAY_SEC",
    )
    if emb_delay < 0:
        raise ValueError(f"GEMINI_EMBEDDING_INTER_BATCH_DELAY_SEC must be >= 0, got {emb_delay}")

    groq_model = (os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b") or "qwen/qwen3.8-27b").strip()
    groq_base_url = (
        os.getenv("GROQ_BASE_URL")
        or os.getenv("GROQ_API_BASE")
        or "https://api.groq.com/openai/v1"
    ).strip()

    raw_priority = _parse_csv(
        os.getenv("GROQ_MODEL_PRIORITY"),
        ("qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"),
    )
    ordered_groq_models: list[str] = []
    for candidate in (groq_model, *raw_priority):
        if candidate and candidate not in ordered_groq_models:
            ordered_groq_models.append(candidate)

    groq_timeout = _parse_float(os.getenv("GROQ_TIMEOUT_SEC"), 20.0, name="GROQ_TIMEOUT_SEC")
    if groq_timeout <= 0:
        raise ValueError(f"GROQ_TIMEOUT_SEC must be > 0, got {groq_timeout}")

    session_token_ttl = _parse_int(
        os.getenv("SESSION_TOKEN_TTL_SEC"), 3600, name="SESSION_TOKEN_TTL_SEC"
    )
    if session_token_ttl <= 0:
        raise ValueError(f"SESSION_TOKEN_TTL_SEC must be > 0, got {session_token_ttl}")

    return Settings(
        app_env=os.getenv("APP_ENV", "development").strip() or "development",
        allow_local_models=_parse_bool(os.getenv("ALLOW_LOCAL_MODELS"), default=False),
        host=os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=_parse_int(os.getenv("PORT"), 8000, name="PORT"),
        model_provider=(os.getenv("MODEL_PROVIDER", "GROQ").strip() or "GROQ").upper(),
        provider_priority=tuple(
            p.upper() for p in _parse_csv(os.getenv("PROVIDER_PRIORITY"), ("GROQ",))
        ),
        groq_api_key=(os.getenv("GROQ_API_KEY") or "").strip() or None,
        groq_api_key_secondary=(os.getenv("GROQ_API_KEY_SECONDARY") or "").strip() or None,
        groq_base_url=groq_base_url,
        groq_model=groq_model,
        groq_model_priority=tuple(ordered_groq_models),
        groq_models_cache_ttl=_parse_float(
            os.getenv("GROQ_MODELS_CACHE_TTL"), 21600.0, name="GROQ_MODELS_CACHE_TTL"
        ),
        groq_timeout_sec=groq_timeout,
        nvidia_nim_api_key=(os.getenv("NVIDIA_NIM_API_KEY") or "").strip() or None,
        nvidia_nim_api_base=os.getenv("NVIDIA_NIM_API_BASE", "https://integrate.api.nvidia.com/v1").strip(),
        nvidia_models=_parse_csv(
            os.getenv("NVIDIA_MODELS"), ("nvidia/nemotron-3.5-bolt-e4b",)
        ),
        llm_max_tokens=_parse_int(os.getenv("LLM_MAX_TOKENS"), 1024, name="LLM_MAX_TOKENS"),
        llm_temperature=_parse_float(os.getenv("LLM_TEMPERATURE"), 0.1, name="LLM_TEMPERATURE"),
        llm_top_p=_parse_float(os.getenv("LLM_TOP_P"), 0.9, name="LLM_TOP_P"),
        llm_cooldown_sec=_parse_float(os.getenv("LLM_COOLDOWN_SEC"), 60.0, name="LLM_COOLDOWN_SEC"),
        embedding_provider=(os.getenv("EMBEDDING_PROVIDER", "cloudflare").strip() or "cloudflare").lower(),
        cloudflare_account_id=(os.getenv("CLOUDFLARE_ACCOUNT_ID") or "").strip() or None,
        cloudflare_api_token=(os.getenv("CLOUDFLARE_API_TOKEN") or "").strip() or None,
        cloudflare_account_id_secondary=(os.getenv("CLOUDFLARE_ACCOUNT_ID_SECONDARY") or "").strip() or None,
        cloudflare_api_token_secondary=(os.getenv("CLOUDFLARE_API_TOKEN_SECONDARY") or "").strip() or None,
        cloudflare_embedding_model=os.getenv("CLOUDFLARE_EMBEDDING_MODEL", "@cf/qwen/qwen3-embedding-0.6b").strip()
        or "@cf/qwen/qwen3-embedding-0.6b",
        cloudflare_embedding_dimension=_parse_int(
            os.getenv("CLOUDFLARE_EMBEDDING_DIMENSION"), 1024, name="CLOUDFLARE_EMBEDDING_DIMENSION"
        ),
        cloudflare_embedding_timeout_sec=_parse_float(
            os.getenv("CLOUDFLARE_EMBEDDING_TIMEOUT_SEC"), 45.0, name="CLOUDFLARE_EMBEDDING_TIMEOUT_SEC"
        ),
        cloudflare_embedding_max_retries=_parse_int(
            os.getenv("CLOUDFLARE_EMBEDDING_MAX_RETRIES"), 3, name="CLOUDFLARE_EMBEDDING_MAX_RETRIES"
        ),
        cloudflare_embedding_batch_size=_parse_int(
            os.getenv("CLOUDFLARE_EMBEDDING_BATCH_SIZE"), 16, name="CLOUDFLARE_EMBEDDING_BATCH_SIZE"
        ),
        cloudflare_embedding_inter_batch_delay_sec=_parse_float(
            os.getenv("CLOUDFLARE_EMBEDDING_INTER_BATCH_DELAY_SEC"),
            0.2,
            name="CLOUDFLARE_EMBEDDING_INTER_BATCH_DELAY_SEC",
        ),
        gemini_api_key=(os.getenv("GEMINI_API_KEY") or "").strip() or None,
        gemini_api_key_secondary=(os.getenv("GEMINI_API_KEY_SECONDARY") or "").strip() or None,
        gemini_tts_backup_api_key=(os.getenv("GEMINI_TTS_BACKUP_API_KEY") or "").strip() or None,
        gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
        or "gemini-embedding-001",
        gemini_embedding_dimension=emb_dim,
        gemini_embedding_timeout_sec=emb_timeout,
        gemini_embedding_max_retries=emb_retries,
        gemini_embedding_batch_size=emb_batch_size,
        gemini_embedding_max_texts_per_min=emb_max_texts,
        gemini_embedding_max_tokens_per_min=emb_max_tokens,
        gemini_embedding_inter_batch_delay_sec=emb_delay,
        gemini_stt_model=os.getenv("GEMINI_STT_MODEL", "gemini-3.5-transcribe").strip()
        or "gemini-3.5-transcribe",
        gemini_tts_model=os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts").strip()
        or "gemini-3.8-flash-tts",
        gemini_tts_voice=os.getenv("GEMINI_TTS_VOICE", "Kore").strip() or "Kore",
        stt_timeout_sec=_parse_float(os.getenv("STT_TIMEOUT_SEC"), 30.0, name="STT_TIMEOUT_SEC"),
        tts_timeout_sec=_parse_float(os.getenv("TTS_TIMEOUT_SEC"), 60.0, name="TTS_TIMEOUT_SEC"),
        data_dir=data_dir,
        faiss_dir=faiss_dir,
        active_index_mode=active_index_mode,
        sample_index_dir=sample_index_dir,
        sample_index_prefix=sample_index_prefix,
        full_index_dir=full_index_dir,
        full_index_prefix=full_index_prefix,
        full_sqlite_db_path=full_sqlite_db_path,
        backup_dir=backup_dir,
        retrieval_k=_parse_int(os.getenv("RETRIEVAL_K"), 6, name="RETRIEVAL_K"),
        dense_top_n=_parse_int(os.getenv("DENSE_TOP_N"), 30, name="DENSE_TOP_N"),
        sparse_top_n=_parse_int(os.getenv("SPARSE_TOP_N"), 30, name="SPARSE_TOP_N"),
        use_sqlite=_parse_bool(os.getenv("USE_SQLITE"), default=True),
        sqlite_db_path=sqlite_db_path,
        database_url=(os.getenv("DATABASE_URL") or "").strip() or None,
        redis_url=(os.getenv("REDIS_URL") or "").strip() or None,
        session_ttl=_parse_int(os.getenv("SESSION_TTL"), 86400, name="SESSION_TTL"),
        cache_ttl=_parse_int(os.getenv("CACHE_TTL"), 86400, name="CACHE_TTL"),
        serpapi_key=(os.getenv("SERPAPI_KEY") or "").strip() or None,
        serp_always_search=_parse_bool(os.getenv("SERP_ALWAYS_SEARCH"), default=False),
        serp_site_restrict=os.getenv("SERP_SITE_RESTRICT", "site:gndec.ac.in").strip(),
        serp_max_results=_parse_int(os.getenv("SERP_MAX_RESULTS"), 5, name="SERP_MAX_RESULTS"),
        api_key=(os.getenv("API_KEY") or "").strip() or None,
        session_secret=(os.getenv("SESSION_SECRET") or "").strip() or None,
        session_token_ttl_sec=session_token_ttl,
        frontend_urls=_parse_csv(
            os.getenv("FRONTEND_URLS"),
            ("http://localhost:5173", "http://127.0.0.1:5173"),
        ),
    )


_settings: Optional[Settings] = None


def get_settings(*, reload: bool = False) -> Settings:
    """Return cached application settings, optionally reloading `.env`."""
    global _settings
    if _settings is None or reload:
        _settings = load_settings(reload_env=reload)
    return _settings
