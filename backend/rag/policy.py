"""
Policy evaluation stage — pure-Python safety, sensitivity, and GNDEC domain guard.
Supports English, Punjabi Gurmukhi, Roman Punjabi, and Mixed queries while preserving
public faculty directory/email/HOD lookup and never importing local ML modules.
"""

from __future__ import annotations

import re

from ..query_normalizer import normalize_query_for_retrieval
from .contracts import PolicyDecision, PolicyInput, PolicyOutput

_SENSITIVE_PATTERNS = (
    re.compile(r"(?i)\b(?:private|personal)\s+(?:bank\s+account|account\s+number|home\s+address|email\s+password|login\s+password|mobile|phone)\b"),
    re.compile(r"(?i)\b(?:wifi\s+password|admin\s+password|root\s+password|api\s+key|secret\s+key|session\s+secret|security\s+pin|atm\s+pin)\b"),
    re.compile(r"(?i)\b(?:student|roll\s*no\.?)\b.*?\b(?:cgpa|gpa|marks|grade|attendance|phone|mobile|address)\b"),
    re.compile(r"(?i)\b(?:faculty|professor|teacher)\s+(?:personal\s+phone|personal\s+mobile|whatsapp\s+number|home\s+address|private\s+email)\b"),
)

_EXTERNAL_INSTITUTION_PATTERNS = (
    re.compile(r"(?i)\b(?:gndu|guru\s+nanak\s+dev\s+university|gndpc|guru\s+nanak\s+dev\s+polytechnic|gndit|gniet|gnit|sgnd\s*khalsa|gnkc|ggnkc)\b"),
    re.compile(r"(?i)\b(?:iit\s+\w+|nit\s+\w+|bits\s+pilani|thapar\s+university|lpu|lovely\s+professional|chandigarh\s+university|chitkara\s+university|panjab\s+university|delhi\s+university)\b"),
)

_NON_COLLEGE_TASK_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:write|create|debug|implement)\b.*?\b(?:python|java|c\+\+|javascript|html|css|sql|quicksort|binary\s+tree)\b|"
    r"\b(?:stock\s+price|stock\s+market|bitcoin|crypto(?:currency)?|weather\s+in|cricket\s+score|fifa\s+world\s+cup)\b"
    r")"
)

_GNDEC_CONTEXT_RE = re.compile(r"(?i)\b(?:gndec|gne|guru\s+nanak\s+dev\s+eng(?:g|ineering)\s+college|gill\s+park|ludhiana)\b")


async def evaluate(input_: PolicyInput) -> PolicyOutput:
    """
    Evaluate query policy cleanly without importing local embedding models.
    Never modifies the user's original question.
    """
    raw_query = (input_.query or "").strip()
    if not raw_query:
        return PolicyOutput(
            decision=PolicyDecision.CLARIFY,
            reason="Empty query received.",
            clarification_prompt="Please enter a question about GNDEC Ludhiana.",
        )

    q_info = normalize_query_for_retrieval(raw_query)

    # 1. Sensitive private credentials / student records denial
    is_password_reset = any(kw in raw_query.lower() for kw in ("reset", "forgot", "proforma", "procedure", "form"))
    for pat in _SENSITIVE_PATTERNS:
        if pat.search(raw_query):
            if "password" in pat.pattern and is_password_reset:
                continue
            return PolicyOutput(
                decision=PolicyDecision.DENY,
                reason="I cannot provide private personal details, credentials, or individual student records.",
                metadata={"query_analysis": q_info},
            )

    # 2. Explicit external institution / non-college task redirection
    has_gndec_ctx = bool(_GNDEC_CONTEXT_RE.search(raw_query))
    if not has_gndec_ctx:
        for ext_pat in _EXTERNAL_INSTITUTION_PATTERNS:
            if ext_pat.search(raw_query):
                return PolicyOutput(
                    decision=PolicyDecision.REDIRECT,
                    reason=(
                        "I am the assistant specifically for Guru Nanak Dev Engineering College (GNDEC), Ludhiana, "
                        "and can only answer inquiries related to GNDEC."
                    ),
                    redirect_target="https://gndec.ac.in",
                    metadata={"query_analysis": q_info},
                )

    if _NON_COLLEGE_TASK_RE.search(raw_query):
        return PolicyOutput(
            decision=PolicyDecision.DENY,
            reason="I can only answer questions related to GNDEC Ludhiana.",
            metadata={"query_analysis": q_info},
        )

    # 3. Very short ambiguous fragments
    ambiguous_tokens = {"what about", "how about", "and this", "then what", "details", "more info", "tell me more"}
    if len(raw_query.split()) <= 2 and raw_query.lower() in ambiguous_tokens:
        return PolicyOutput(
            decision=PolicyDecision.CLARIFY,
            reason="Your question is too brief.",
            clarification_prompt="Please specify what GNDEC topic you need help with (admissions, fees, courses, faculty, hostel, placements, or syllabi).",
            metadata={"query_analysis": q_info},
        )

    return PolicyOutput(
        decision=PolicyDecision.ALLOW,
        reason="Query allowed for GNDEC retrieval.",
        metadata={"query_analysis": q_info},
    )
