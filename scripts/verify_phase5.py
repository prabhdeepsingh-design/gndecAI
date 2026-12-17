"""Controlled live end-to-end verification for Phase 5 (Sample-Only: 50 docs / 164 chunks)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import pathlib
import sqlite3
import sys
import time
from typing import Any

from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import get_settings  # noqa: E402
from backend.embeddings import get_embedding_provider  # noqa: E402
from backend.retriever_runtime import get_hybrid_retriever  # noqa: E402


PROHIBITED_MODULES = (
    "torch",
    "sentence_transformers",
    "transformers",
    "ollama",
    "whisper",
    "vllm",
)


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_mb() -> tuple[float, float]:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.K32GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        ctypes.wintypes.DWORD,
    ]
    k32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
    proc = k32.GetCurrentProcess()
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    ok = k32.K32GetProcessMemoryInfo(proc, ctypes.byref(counters), counters.cb)
    if ok:
        rss = round(counters.WorkingSetSize / (1024 * 1024), 2)
        peak = round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
        return rss, peak
    return 0.0, 0.0


def inspect_sample_counts(db_path: pathlib.Path) -> dict[str, int]:
    conn = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        out = {
            "documents": conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
            "chunks": conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
            "chunk_embeddings": conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0],
            "chat_sessions": conn.execute("SELECT COUNT(*) FROM chat_sessions").fetchone()[0]
            if "chat_sessions" in tables
            else 0,
            "chat_history": conn.execute("SELECT COUNT(*) FROM chat_history").fetchone()[0]
            if "chat_history" in tables
            else 0,
            "rag_answers": conn.execute("SELECT COUNT(*) FROM rag_answers").fetchone()[0]
            if "rag_answers" in tables
            else 0,
        }
        return out
    finally:
        conn.close()


def main() -> int:
    settings = get_settings(reload=True)
    db_path = pathlib.Path(settings.sqlite_db_path)
    if not db_path.is_absolute():
        db_path = ROOT / db_path

    rss_start_mb, _ = get_memory_mb()
    counts_before = inspect_sample_counts(db_path)
    assert counts_before["documents"] == 50, f"Expected 50 docs, got {counts_before['documents']}"
    assert counts_before["chunks"] == 164, f"Expected 164 chunks, got {counts_before['chunks']}"
    assert counts_before["chunk_embeddings"] == 164

    from backend.app import app

    client = TestClient(app)
    headers = {"X-API-KEY": settings.api_key}

    # Verify /health without printing secrets
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["allow_local_models"] is False

    session_tag = f"p5_live_{int(time.time())}"
    live_cases = [
        {
            "name": "english_rural_quota",
            "q": "What is the Rural Quota at GNDEC and its eligibility?",
            "lang": "en",
        },
        {
            "name": "punjabi_gurmukhi_mtech_fee",
            "q": "ਜੀਐਨਡੀਈਸੀ ਵਿੱਚ M.Tech ਦੀ ਫੀਸ ਕਿੰਨੀ ਹੈ?",
            "lang": "pa-IN",
        },
        {
            "name": "roman_punjabi_mba_mca_fee",
            "q": "GNDEC vich MBA te MCA di fee structure kinni hai?",
            "lang": "auto",
        },
        {
            "name": "faculty_public_profile_email",
            "q": "Who is Amanpreet Singh Brar in CSE department at GNDEC and what is his official email?",
            "lang": "en",
        },
        {
            "name": "unsupported_ece_4th_sem_syllabus",
            "q": "What are the exact subjects in B.Tech ECE 4th semester syllabus?",
            "lang": "en",
        },
        {
            "name": "ood_redirect_gndu",
            "q": "Tell me the admission fee of GNDU Amritsar",
            "lang": "en",
        },
    ]

    results: list[dict[str, Any]] = []
    for idx, case in enumerate(live_cases):
        t0 = time.time()
        res = client.get(
            "/api/ask",
            params={
                "phone": "verify_phase5_user",
                "session_id": f"{session_tag}_{idx}",
                "q": case["q"],
                "lang": case["lang"],
            },
            headers=headers,
        )
        latency_ms = int((time.time() - t0) * 1000)
        assert res.status_code == 200, f"{case['name']} failed HTTP {res.status_code}: {res.text}"
        body = res.json()
        top_src = (body.get("sources") or [{}])[0]
        results.append(
            {
                "name": case["name"],
                "status_code": res.status_code,
                "latency_ms": latency_ms,
                "verification_status": body.get("verification_status"),
                "coverage_status": body.get("coverage_status"),
                "fallback_applied": body.get("fallback_applied"),
                "buffered_verified": body.get("buffered_verified"),
                "model": body.get("model"),
                "source_count": len(body.get("sources") or []),
                "top_source_file": top_src.get("source_file"),
                "top_is_confirmed_policy": top_src.get("is_confirmed_policy"),
                "top_doc_url": top_src.get("doc_url"),
                "answer_preview": (body.get("answer") or "")[:240],
            }
        )
        time.sleep(1.2)

    # Assertions on key live queries
    r_map = {r["name"]: r for r in results}
    assert "70" in r_map["english_rural_quota"]["answer_preview"] or "rural" in r_map["english_rural_quota"]["answer_preview"].lower()
    assert r_map["english_rural_quota"]["verification_status"] in ("grounded", "partially_grounded")
    assert r_map["faculty_public_profile_email"]["top_source_file"] == "faculty.json"
    assert r_map["faculty_public_profile_email"]["top_is_confirmed_policy"] is False
    assert "amanpreet_brar@gndec.ac.in" in r_map["faculty_public_profile_email"]["answer_preview"].lower()
    assert r_map["unsupported_ece_4th_sem_syllabus"]["coverage_status"] == "insufficient_information"
    assert r_map["ood_redirect_gndu"]["verification_status"] == "policy_redirect"

    # 7. Live /api/ask_stream buffered verification + /api/history + /api/search
    stream_session = f"{session_tag}_stream"
    t0 = time.time()
    stream_res = client.get(
        "/api/ask_stream",
        params={
            "phone": "verify_phase5_user",
            "session_id": stream_session,
            "q": "Which B.Tech courses and branches are offered at GNDEC?",
            "lang": "en",
        },
        headers=headers,
    )
    stream_latency_ms = int((time.time() - t0) * 1000)
    assert stream_res.status_code == 200
    events = [json.loads(line) for line in stream_res.text.strip().splitlines() if line.strip()]
    types = [e["type"] for e in events]
    assert types[0] == "sources" and "content" in types and types[-1] == "meta"
    meta_ev = events[-1]
    assert meta_ev["buffered_verified"] is True
    stream_text = "".join(e.get("delta", "") for e in events if e["type"] == "content").strip()
    assert len(events[0]["sources"]) >= 1

    # History endpoint check
    hist_res = client.get(
        "/api/history",
        params={"phone": "verify_phase5_user", "session_id": stream_session},
        headers=headers,
    )
    assert hist_res.status_code == 200
    hist_rows = hist_res.json()
    assert len(hist_rows) >= 2

    # Search endpoint check
    search_res = client.get(
        "/api/search",
        params={"q": "B.Tech courses offered"},
        headers=headers,
    )
    assert search_res.status_code == 200
    assert len(search_res.json().get("results") or []) >= 1

    counts_after = inspect_sample_counts(db_path)
    assert counts_after["documents"] == 50
    assert counts_after["chunks"] == 164
    assert counts_after["chunk_embeddings"] == 164
    assert counts_after["chat_history"] > counts_before["chat_history"]

    rss_end_mb, peak_rss_mb = get_memory_mb()
    loaded_prohibited = [m for m in PROHIBITED_MODULES if m in sys.modules]
    assert not loaded_prohibited, f"Prohibited ML modules loaded: {loaded_prohibited}"

    retriever = get_hybrid_retriever()
    embed_stats = retriever._provider.usage_stats() if retriever._provider else get_embedding_provider().usage_stats()

    summary = {
        "rss_start_mb": rss_start_mb,
        "rss_end_mb": rss_end_mb,
        "peak_rss_mb": peak_rss_mb,
        "groq_model": settings.groq_model,
        "embedding_stats": embed_stats,
        "prohibited_loaded": loaded_prohibited,
        "sqlite_counts_before": counts_before,
        "sqlite_counts_after": counts_after,
        "live_ask_results": results,
        "live_stream_result": {
            "latency_ms": stream_latency_ms,
            "event_types": types,
            "buffered_verified": meta_ev.get("buffered_verified"),
            "verification_status": meta_ev.get("verification_status"),
            "source_count": len(events[0]["sources"]),
            "top_source_file": events[0]["sources"][0].get("source_file"),
            "answer_preview": stream_text[:240],
        },
        "history_rows_for_stream_session": len(hist_rows),
        "search_hits": len(search_res.json().get("results") or []),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
