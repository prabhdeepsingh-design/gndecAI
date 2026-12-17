"""Phase 5.3 tests: Source card dedupe/badges, insufficient-info citation suppression,
blocked-turn persistence, SQLite sources_json migration, and Roman Punjabi prompt rules.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import sqlite3
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import backend.config as cfg_mod  # noqa: E402
from backend.chunking import classify_source_trust_and_recency  # noqa: E402
from backend.embeddings import GeminiEmbeddingProvider  # noqa: E402
from backend.hybrid_retriever import HybridRetriever  # noqa: E402
from backend.indexer import index_pending_chunks, prepare_documents_for_indexing  # noqa: E402
from backend.rag import generation  # noqa: E402
from backend.retriever_runtime import reset_runtime_retriever, set_runtime_retriever  # noqa: E402
from backend.sqlite_store import SQLiteDocumentStore  # noqa: E402


def _make_fake_embedder(dim: int = 768) -> GeminiEmbeddingProvider:
    class _Emb:
        def __init__(self, v):
            self.values = v

    class _Resp:
        def __init__(self, e):
            self.embeddings = e

    class _Models:
        def embed_content(self, *, model, contents, config):
            items = contents if isinstance(contents, list) else [contents]
            out = []
            for t in items:
                v = np.zeros(dim, dtype=np.float32)
                low = t.lower()
                if any(k in low for k in ("syllabus", "mcit", "m.tech", "cs and it")):
                    v[0] += 1.0
                if any(k in low for k in ("fee", "tuition", "admission", "rural", "quota")):
                    v[1] += 1.0
                if any(k in low for k in ("faculty", "professor", "amanpreet")):
                    v[2] += 1.0
                if np.linalg.norm(v) == 0:
                    bucket = 16 + (abs(hash(low)) % (dim - 16))
                    v[bucket] = 1.0
                out.append(_Emb((v / np.linalg.norm(v)).tolist()))
            return _Resp(out)

    class _Client:
        models = _Models()

    return GeminiEmbeddingProvider(
        api_key="AIzaSyFakePhase53TestKey1234567890",
        dimension=dim,
        max_retries=0,
        client=_Client(),
    )


def test_phase5_3_syllabus_classification_and_source_dedupe():
    # Official syllabus retains verified_official reliability but is NOT confirmed admission/fee policy
    syl_cls = classify_source_trust_and_recency(
        {"id": "s1", "source_file": "syllabi.json", "category": "Syllabi", "last_updated": "2020"}
    )
    assert syl_cls["source_classification"] == "official_syllabus"
    assert syl_cls["source_reliability"] == "verified_official"
    assert syl_cls["is_confirmed_policy"] is False

    from backend.agent import _deduplicate_sources, format_source_item

    # Even if legacy DB row carries is_confirmed_policy=True, runtime source formatting corrects badge
    legacy_chunk_1 = {
        "chunk_id": "syl_c1",
        "parent_doc_id": "syl_2df3a7bc6fef",
        "source_file": "syllabi.json",
        "section": "Syllabus M.Tech.(CS and IT) Second sem",
        "doc_url": "https://it.gndec.ac.in/sites/default/files/sample.pdf",
        "last_updated": "2020",
        "source_classification": "official_syllabus",
        "source_reliability": "verified_official",
        "is_confirmed_policy": True,
        "is_archived": False,
        "is_future": False,
        "content": "Part 1 MCIT-109 Advanced Algorithms",
    }
    legacy_chunk_2 = {**legacy_chunk_1, "chunk_id": "syl_c2", "content": "Part 7 MCIT-110 UML"}
    adm_chunk = {
        "chunk_id": "adm_c1",
        "parent_doc_id": "doc_rural",
        "source_file": "admission_process.json",
        "section": "Admissions & Quotas",
        "source_classification": "official_admission_rule",
        "source_reliability": "verified_official",
        "is_confirmed_policy": True,
        "content": "70% Rural Quota",
    }
    fac_chunk = {
        "chunk_id": "fac_c1",
        "parent_doc_id": "fac_50",
        "source_file": "faculty.json",
        "section": "CSE",
        "source_classification": "official_faculty_profile",
        "source_reliability": "verified_official",
        "is_confirmed_policy": False,
        "content": "Associate Professor amanpreet_brar@gndec.ac.in",
    }

    formatted = [format_source_item(c, i + 1) for i, c in enumerate([legacy_chunk_1, legacy_chunk_2, adm_chunk, fac_chunk])]
    deduped = _deduplicate_sources(formatted)
    assert len(deduped) == 3
    assert [d["index"] for d in deduped] == [1, 2, 3]
    assert deduped[0]["chunk_count"] == 2
    assert deduped[0]["source_badge"] == "Official Syllabus / Curriculum"
    assert deduped[0]["source_reliability"] == "verified_official"
    assert deduped[0]["is_confirmed_policy"] is False
    assert deduped[1]["source_badge"] == "Official Policy"
    assert deduped[2]["source_badge"] == "Faculty Profile"


def test_phase5_3_roman_punjabi_instruction_avoids_hindi_connectors():
    instr = generation._language_instruction("auto", "roman_punjabi")
    assert "Roman Punjabi" in instr
    assert "vich" in instr and "layi" in instr
    assert "ke liye" in instr  # explicitly instructs avoiding Hindi connector


def test_phase5_3_history_citations_blocked_save_insufficient_suppression_and_migration(tmp_path, monkeypatch):
    reset_runtime_retriever()

    # Copy real 50-doc sample DB if available to verify non-destructive ALTER TABLE migration
    real_db = ROOT / "data" / "gndec_assistant.db"
    test_db = tmp_path / "migrated_sample.db"
    if real_db.exists():
        shutil.copy2(real_db, test_db)
        # Strip sources_json if test runs repeatedly against an already-migrated DB copy
        conn0 = sqlite3.connect(str(test_db))
        cols0 = {r[1] for r in conn0.execute("PRAGMA table_info(chat_history)").fetchall()}
        pre_docs = conn0.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        pre_chunks = conn0.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        pre_embs = conn0.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0]
        conn0.close()
        assert pre_docs >= 50 and pre_chunks >= 164 and pre_embs == pre_chunks

    # Build isolated test index in separate SQLite DB for controlled API integration
    api_db = tmp_path / "phase53_api.db"
    store = SQLiteDocumentStore(api_db)
    embedder = _make_fake_embedder()
    # Long syllabus document chunked into >= 2 chunks + single faculty doc
    long_syl = " ".join(
        [
            "M.Tech CS and IT Second Sem syllabus Batch 2020 MCIT-109 Advanced Algorithms MCIT-110 UML.",
        ] * 45
    )
    records = [
        {
            "id": "syl_doc_multi",
            "source_file": "syllabi.json",
            "category": "Academics & Syllabi",
            "section": "Syllabus M.Tech.(CS and IT) Second sem",
            "doc_url": "https://it.gndec.ac.in/sites/default/files/syl.pdf",
            "last_updated": "2020",
            "question": "What are M.Tech CS and IT Second Sem syllabus subjects?",
            "answer": long_syl,
            "metadata": {"program": "M.Tech", "department": "IT", "semester": "2"},
        }
    ]
    prepare_documents_for_indexing(store, records)
    index_pending_chunks(store, provider=embedder, scope="p53", batch_size=32, inter_batch_delay_sec=0.0)
    retriever = HybridRetriever.from_sqlite_store(store, embedding_provider=embedder)
    set_runtime_retriever(retriever)

    # First create legacy chat_history WITHOUT sources_json to verify safe ALTER TABLE migration
    conn_legacy = sqlite3.connect(str(api_db))
    conn_legacy.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_sessions (
            phone TEXT PRIMARY KEY, session_id TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL, closed_at TEXT
        );
        """
    )
    conn_legacy.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, phone TEXT NOT NULL, session_id TEXT NOT NULL,
            role TEXT NOT NULL, message TEXT NOT NULL, created_at TEXT NOT NULL
        );
        """
    )
    conn_legacy.execute(
        "INSERT INTO chat_history (phone, session_id, role, message, created_at) VALUES (?, ?, ?, ?, ?)",
        ("u_mig", "s_mig", "assistant", "Legacy reply without sources_json", "2026-12-01T00:00:00+00:00"),
    )
    conn_legacy.commit()
    conn_legacy.close()

    monkeypatch.setenv("ALLOW_LOCAL_MODELS", "false")
    monkeypatch.setenv("MODEL_PROVIDER", "GROQ")
    monkeypatch.setenv("PROVIDER_PRIORITY", "GROQ")
    monkeypatch.setenv("USE_SQLITE", "true")
    monkeypatch.setenv("SQLITE_DB_PATH", str(api_db))
    monkeypatch.setenv("API_KEY", "test-api-key-1234567890")
    monkeypatch.setenv("SESSION_SECRET", "test-session-secret-1234567890")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_phase53_mock")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyFakePhase53TestKey1234567890")
    monkeypatch.setenv("FRONTEND_URLS", "http://localhost:5173")
    monkeypatch.delenv("REDIS_URL", raising=False)

    settings = cfg_mod.load_settings(reload_env=False, env_file=None)
    monkeypatch.setattr(cfg_mod, "_settings", settings)
    monkeypatch.setattr("backend.config.get_settings", lambda reload=False: settings)
    monkeypatch.setattr("backend.app.get_settings", lambda reload=False: settings)
    monkeypatch.setattr("backend.chat_store.get_settings", lambda reload=False: settings)
    monkeypatch.setattr("backend.rag.persistence.get_settings", lambda reload=False: settings)
    monkeypatch.setattr("backend.rag.generation.get_settings", lambda reload=False: settings)

    async def fake_stream(prompt: str, temperature: float = 0.1, settings=None, **kwargs):
        yield "M.Tech CS and IT Second Sem includes MCIT-109 Advanced Algorithms and MCIT-110 UML. [1: syllabi.json]"

    monkeypatch.setattr("backend.rag.generation.call_model_async_stream", fake_stream)

    from backend.app import app

    client = TestClient(app)
    headers = {"X-API-KEY": "test-api-key-1234567890"}

    # Legacy migrated row preserves old data with sources == []
    mig_hist = client.get("/api/history?phone=u_mig&session_id=s_mig", headers=headers)
    assert mig_hist.status_code == 200
    assert mig_hist.json()[0]["message"] == "Legacy reply without sources_json"
    assert mig_hist.json()[0]["sources"] == []

    # 1. Grounded multi-chunk syllabus stream -> deduplicated to 1 card with Official Syllabus badge + saved to history
    r_syl = client.get(
        "/api/ask_stream?phone=u53&session_id=s53&q=What+is+MTech+CS+and+IT+Second+Sem+syllabus",
        headers=headers,
    )
    assert r_syl.status_code == 200
    ev1 = [json.loads(l) for l in r_syl.text.strip().splitlines() if l.strip()]
    assert ev1[0]["type"] == "sources"
    assert len(ev1[0]["sources"]) == 1  # Deduplicated from >=2 chunks of syl_doc_multi!
    assert ev1[0]["sources"][0]["chunk_count"] >= 2
    assert ev1[0]["sources"][0]["source_badge"] == "Official Syllabus / Curriculum"
    assert ev1[0]["sources"][0]["is_confirmed_policy"] is False

    # 2. Missing ECE 4th sem syllabus -> insufficient_information suppresses candidate SourceCards ([])
    r_miss = client.get(
        "/api/ask_stream?phone=u53&session_id=s53&q=What+are+subjects+in+BTech+ECE+4th+semester+syllabus",
        headers=headers,
    )
    assert r_miss.status_code == 200
    ev2 = [json.loads(l) for l in r_miss.text.strip().splitlines() if l.strip()]
    assert ev2[0]["type"] == "sources"
    assert ev2[0]["sources"] == []  # No misleading candidate cards shown on insufficient-info refusal!

    # 3. Policy-blocked out-of-scope GNDU turn IS saved in chat history
    r_ood = client.get(
        "/api/ask_stream?phone=u53&session_id=s53&q=Tell+me+admission+fee+of+GNDU+Amritsar",
        headers=headers,
    )
    assert r_ood.status_code == 200
    ev3 = [json.loads(l) for l in r_ood.text.strip().splitlines() if l.strip()]
    assert ev3[0]["type"] == "blocked"

    # Reload /api/history -> all 6 messages (3 turns: grounded + insufficient + blocked) restored, WITH Turn 1 citations!
    hist = client.get("/api/history?phone=u53&session_id=s53", headers=headers)
    assert hist.status_code == 200
    rows = hist.json()
    assert len(rows) == 6
    assert [r["role"] for r in rows] == ["user", "assistant", "user", "assistant", "user", "assistant"]
    assert len(rows[1]["sources"]) == 1
    assert rows[1]["sources"][0]["source_badge"] == "Official Syllabus / Curriculum"
    assert rows[1]["sources"][0]["doc_url"] == "https://it.gndec.ac.in/sites/default/files/syl.pdf"
    assert rows[3]["sources"] == []
    assert "GNDEC" in rows[5]["message"] and "GNDU" in rows[4]["message"]
    assert rows[5]["sources"] == []

    # /api/sessions lists active session cleanly
    sess_res = client.get("/api/sessions?phone=u53", headers=headers)
    assert sess_res.status_code == 200
    assert any(s["id"] == "s53" for s in sess_res.json()["sessions"])

    # Verify non-destructive check on real_db copy preserves 50/164/164 counts
    if real_db.exists():
        monkeypatch.setenv("SQLITE_DB_PATH", str(test_db))
        settings2 = cfg_mod.load_settings(reload_env=False, env_file=None)
        monkeypatch.setattr(cfg_mod, "_settings", settings2)
        monkeypatch.setattr("backend.config.get_settings", lambda reload=False: settings2)
        monkeypatch.setattr("backend.chat_store.get_settings", lambda reload=False: settings2)
        from backend import chat_store
        import asyncio
        asyncio.run(chat_store.save_message("u_chk", "s_chk", "user", "Hi"))
        asyncio.run(chat_store.save_message("u_chk", "s_chk", "assistant", "Hello", sources=[ev1[0]["sources"][0]]))
        conn_after = sqlite3.connect(str(test_db))
        assert conn_after.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == pre_docs
        assert conn_after.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == pre_chunks
        assert conn_after.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0] == pre_embs
        conn_after.close()

    reset_runtime_retriever()
    cfg_mod._settings = None
