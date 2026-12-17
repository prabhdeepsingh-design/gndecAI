"""Phase 6A.1 indexing safeguards tests (classification, isolation, atomic FAISS, quota limiter, backup/rollback)."""

from __future__ import annotations

import json
import pathlib
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import chat_store  # noqa: E402
from backend.chunking import (  # noqa: E402
    POLICY_ELIGIBLE_CLASSIFICATIONS,
    classify_source_trust_and_recency,
)
from backend.config import load_settings  # noqa: E402
from backend.embeddings import (  # noqa: E402
    EmbeddingRateLimitError,
    EmbeddingValidationError,
    GeminiEmbeddingProvider,
    SlidingWindowQuotaLimiter,
)
from backend.hybrid_retriever import HybridRetriever  # noqa: E402
from backend.indexer import index_pending_chunks, prepare_documents_for_indexing  # noqa: E402
from backend.retriever_runtime import (  # noqa: E402
    get_hybrid_retriever,
    reset_runtime_retriever,
    resolve_index_configuration,
)
from backend.sqlite_store import (  # noqa: E402
    SQLiteDocumentStore,
    backup_sqlite_database,
    restore_sqlite_database,
    verify_sqlite_database,
)


def _fake_provider(dim: int = 768, *, fail_on_call: int | None = None, fail_exc: Exception | None = None):
    class _Emb:
        def __init__(self, vals):
            self.values = vals

    class _Resp:
        def __init__(self, embs):
            self.embeddings = embs

    class _Models:
        def __init__(self):
            self.calls = 0

        def embed_content(self, *, model, contents, config):
            self.calls += 1
            if fail_on_call is not None and self.calls == fail_on_call:
                raise (fail_exc or RuntimeError("Simulated API failure"))
            items = contents if isinstance(contents, list) else [contents]
            embs = []
            for idx, txt in enumerate(items):
                vec = np.zeros(dim, dtype=np.float32)
                vec[idx % min(dim, 8)] = 1.0
                vec[(abs(hash(txt)) % (dim - 8)) + 8] = 0.5
                vec = vec / np.linalg.norm(vec)
                embs.append(_Emb(vec.tolist()))
            return _Resp(embs)

    class _Client:
        def __init__(self):
            self.models = _Models()

    sleep_calls: list[float] = []
    client = _Client()
    prov = GeminiEmbeddingProvider(
        api_key="AIzaSyFakePhase6A1TestKeyOnly1234567890",
        dimension=dim,
        max_retries=0,
        client=client,
        sleep_fn=sleep_calls.append,
    )
    return prov, client, sleep_calls


def test_phase6a1_2027_records_archive_precedence_and_policy_eligibility():
    ref = date(2026, 12, 1)

    # 1. Policy set must exclude official_curriculum_list
    assert "official_curriculum_list" not in POLICY_ELIGIBLE_CLASSIFICATIONS
    courses = classify_source_trust_and_recency(
        {"id": "c1", "source_file": "courses_offered.json", "category": "Courses and Branches", "last_updated": None},
        reference_date=ref,
    )
    assert courses["source_reliability"] == "verified_official"
    assert courses["is_confirmed_policy"] is False

    # 2. Undated notice vs dated current notice
    undated_notice = classify_source_trust_and_recency(
        {"id": "n_und", "source_file": "notices.json", "category": "Notices and Circulars", "last_updated": None},
        reference_date=ref,
    )
    assert undated_notice["source_reliability"] == "verified_official"
    assert undated_notice["recency_status"] == "undated"
    assert undated_notice["is_confirmed_policy"] is False

    dated_notice = classify_source_trust_and_recency(
        {"id": "n_cur", "source_file": "notices.json", "category": "Notices and Circulars", "last_updated": "2026-07-23"},
        reference_date=ref,
    )
    assert dated_notice["recency_status"] == "current"
    assert dated_notice["is_confirmed_policy"] is True

    # 3. Genuine future schedule remains future_scheduled (NOT auto-archived)
    genuine_future = classify_source_trust_and_recency(
        {
            "id": "n_fut",
            "source_file": "notices.json",
            "category": "Notices and Circulars",
            "section": "Academic Calendar",
            "question": "Scheduled Convocation and Odd Semester 2027 notification",
            "answer": "Effective January 2027 for upcoming session.",
            "doc_url": "https://gndec.ac.in/notices/calendar_2027.pdf",
            "last_updated": "2027",
        },
        reference_date=ref,
    )
    assert genuine_future["is_future"] is True
    assert genuine_future["is_archived"] is False
    assert genuine_future["recency_status"] == "future_scheduled"
    assert genuine_future["is_confirmed_policy"] is False

    # 4. Archive precedence beats bare future date
    archive_with_future_yr = classify_source_trust_and_recency(
        {
            "id": "arch_fut",
            "source_file": "gndec_data.json",
            "section": "Archives | Department of CSE",
            "question": "Old notice mentioning batch 2027",
            "answer": "Historical instruction from archive.",
            "last_updated": "2027",
        },
        reference_date=ref,
    )
    assert archive_with_future_yr["is_archived"] is True
    assert archive_with_future_yr["is_future"] is False
    assert archive_with_future_yr["recency_status"] == "archived"

    # 5. All 8 real cleaned records dated '2027' (4 archived, 4 current active, 0 false-future)
    ck = json.loads((ROOT / "data" / "cleaned" / "college_knowledge.json").read_text(encoding="utf-8"))
    recs_2027 = {r["id"]: r for r in ck if str(r.get("last_updated") or "").startswith("2027")}
    assert len(recs_2027) == 8

    expected_archived = {"doc_0b6382504553", "doc_97c6ca3f9dcd", "doc_b6e2841eb2b8", "doc_4bfc1577a376"}
    expected_current = {"doc_944957502f66", "doc_af0671ea251e", "doc_315d9559e364", "doc_81f4cbc042fb"}
    for doc_id, rec in recs_2027.items():
        res = classify_source_trust_and_recency(rec, reference_date=ref)
        assert res["is_future"] is False
        assert res["is_confirmed_policy"] is False
        if doc_id in expected_archived:
            assert res["is_archived"] is True
            assert res["recency_status"] == "archived"
        elif doc_id in expected_current:
            assert res["is_archived"] is False
            assert res["recency_status"] == "current"
        else:
            pytest.fail(f"Unexpected 2027 doc_id: {doc_id}")


def test_phase6a1_index_separation_and_atomic_faiss_no_duplication(tmp_path: pathlib.Path, monkeypatch):
    # Separate configured dirs without switching default sample mode
    monkeypatch.delenv("ACTIVE_INDEX_MODE", raising=False)
    monkeypatch.delenv("FULL_SQLITE_DB_PATH", raising=False)
    cfg_default = load_settings(reload_env=False, env_file=None)
    assert cfg_default.active_index_mode == "sample"
    sample_spec = resolve_index_configuration(cfg_default)
    assert sample_spec["mode"] == "sample"
    assert sample_spec["index_dir"] == cfg_default.sample_index_dir
    assert sample_spec["index_dir"] != cfg_default.full_index_dir
    assert sample_spec["db_path"] != cfg_default.full_sqlite_db_path

    # Build isolated sample + full test stores and verify strict mode isolation
    sample_db = tmp_path / "sample.db"
    full_db = tmp_path / "full.db"
    sample_dir = tmp_path / "sample_index"
    full_dir = tmp_path / "full_index"
    prov, _, _ = _fake_provider(768)

    s_store = SQLiteDocumentStore(db_path=sample_db)
    prepare_documents_for_indexing(
        s_store,
        [{"id": "s1", "source_file": "fee_structures.json", "category": "Fees", "question": "Sample fee?", "answer": "Sample B.Tech fee Rs. 48000.", "last_updated": "2026"}],
    )
    index_pending_chunks(s_store, provider=prov, inter_batch_delay_sec=0.0)
    s_ret = HybridRetriever.from_sqlite_store(s_store, embedding_provider=prov)
    s_bundle = s_ret.save_index_bundle(sample_dir, prefix="phase4b_sample")
    assert "faiss_sha256" in s_bundle
    assert not list(sample_dir.glob("*.tmp"))

    # Load verified bundle WITHOUT full-matrix reconstruct_n copy
    monkeypatch.setattr(
        "faiss.IndexFlatIP.reconstruct_n",
        lambda self, i0, n: (_ for _ in ()).throw(AssertionError("reconstruct_n should not be called on load_index_bundle")),
        raising=False,
    )
    loaded_sample = HybridRetriever.load_index_bundle(
        sample_dir, s_store, prefix="phase4b_sample", embedding_provider=prov, expected_dimension=768
    )
    assert loaded_sample.chunk_count == 1
    assert loaded_sample.vector_search("Sample B.Tech fee", k=1)[0]["parent_doc_id"] == "s1"

    # Tampered FAISS checksum detection
    faiss_file = pathlib.Path(s_bundle["faiss_path"])
    raw_bytes = bytearray(faiss_file.read_bytes())
    raw_bytes[-4] ^= 0xFF
    corrupt_dir = tmp_path / "corrupt_idx"
    corrupt_dir.mkdir()
    (corrupt_dir / "phase4b_sample.faiss").write_bytes(bytes(raw_bytes))
    (corrupt_dir / "phase4b_sample_manifest.json").write_text(
        pathlib.Path(s_bundle["manifest_path"]).read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        HybridRetriever.load_index_bundle(corrupt_dir, s_store, prefix="phase4b_sample", embedding_provider=prov)

    # Interrupted atomic write preserves prior valid bundle + cleans temp files
    monkeypatch.setattr("backend.hybrid_retriever.os.replace", lambda src, dst: (_ for _ in ()).throw(OSError("Disk interrupted")))
    with pytest.raises(OSError, match="Disk interrupted"):
        s_ret.save_index_bundle(sample_dir, prefix="phase4b_sample")
    monkeypatch.undo()
    assert not list(sample_dir.glob("*.tmp"))
    still_valid = HybridRetriever.load_index_bundle(
        sample_dir, s_store, prefix="phase4b_sample", embedding_provider=prov
    )
    assert still_valid.chunk_count == 1

    # Mode isolation via runtime loader
    monkeypatch.setenv("ACTIVE_INDEX_MODE", "full")
    monkeypatch.setenv("SAMPLE_INDEX_DIR", str(sample_dir))
    monkeypatch.setenv("FULL_INDEX_DIR", str(full_dir))
    monkeypatch.setenv("SQLITE_DB_PATH", str(sample_db))
    monkeypatch.setenv("FULL_SQLITE_DB_PATH", str(full_db))
    cfg_full = load_settings(reload_env=False, env_file=None)
    reset_runtime_retriever()
    with pytest.raises(FileNotFoundError):
        get_hybrid_retriever(settings=cfg_full, embedding_provider=prov)
    reset_runtime_retriever()


def test_phase6a1_quota_limiter_and_indexing_pause_resume(tmp_path: pathlib.Path):
    # 1. Deterministic rolling-window limiter counting INDIVIDUAL TEXTS and tokens (zero wall sleep)
    now = [0.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    limiter = SlidingWindowQuotaLimiter(
        max_texts_per_min=10,
        max_tokens_per_min=500,
        window_sec=60.0,
        clock_fn=fake_clock,
        sleep_fn=fake_sleep,
    )
    assert limiter.acquire(6, 120) == 0.0
    assert limiter.acquire(4, 100) == 0.0
    assert limiter.current_window_usage() == (10, 220)
    # Next batch of 4 texts would push window from 10 to 14 > 10 => must sleep until 60.05s!
    waited = limiter.acquire(4, 80)
    assert waited >= 60.0
    assert sleeps and limiter.waits_triggered == 1
    with pytest.raises(EmbeddingValidationError):
        limiter.acquire(11, 50)

    # 2. Pause via max_chunks & resume cleanly
    store = SQLiteDocumentStore(db_path=tmp_path / "pause_resume.db")
    docs = [
        {
            "id": f"doc_{i:02d}",
            "source_file": "verified_facts.json",
            "category": "Facilities",
            "question": f"Facility question {i}?",
            "answer": f"Verified GNDEC facility detail number {i}.",
            "last_updated": "2026",
        }
        for i in range(7)
    ]
    prepare_documents_for_indexing(store, docs)
    prov, _, _ = _fake_provider(768)

    p1 = index_pending_chunks(
        store,
        provider=prov,
        scope="stage_test",
        batch_size=3,
        max_chunks=4,
        inter_batch_delay_sec=0.0,
        quota_limiter=SlidingWindowQuotaLimiter(max_texts_per_min=50, max_tokens_per_min=50000, clock_fn=fake_clock, sleep_fn=fake_sleep),
    )
    assert p1["status"] == "paused"
    assert p1["paused"] is True
    assert p1["pause_reason"] == "max_chunks"
    assert p1["embedded_now"] == 4
    assert p1["remaining_pending"] == 3
    assert store.status_summary()["by_status"] == {"indexed": 4, "pending": 3}

    # Resume completes remaining 3 and skips already-indexed 4
    p2 = index_pending_chunks(
        store,
        provider=prov,
        scope="stage_test_resume",
        batch_size=3,
        inter_batch_delay_sec=0.0,
        quota_limiter=SlidingWindowQuotaLimiter(max_texts_per_min=50, max_tokens_per_min=50000, clock_fn=fake_clock, sleep_fn=fake_sleep),
    )
    assert p2["status"] == "completed"
    assert p2["embedded_now"] == 3
    assert p2["skipped_unchanged"] == 4
    assert store.status_summary()["embeddings"] == 7

    # 3. 429 rate-limit graceful pause leaves remaining chunks pending (not errored) and resumes cleanly
    store_rl = SQLiteDocumentStore(db_path=tmp_path / "ratelimit.db")
    prepare_documents_for_indexing(store_rl, docs[:5])
    prov_rl, _, _ = _fake_provider(
        768,
        fail_on_call=2,
        fail_exc=RuntimeError("429 RESOURCE_EXHAUSTED: please retry in 14s"),
    )
    r_paused = index_pending_chunks(
        store_rl,
        provider=prov_rl,
        scope="rl_test",
        batch_size=2,
        max_api_calls=None,
        pause_on_rate_limit=True,
        inter_batch_delay_sec=0.0,
        quota_limiter=SlidingWindowQuotaLimiter(max_texts_per_min=50, max_tokens_per_min=50000, clock_fn=fake_clock, sleep_fn=fake_sleep),
    )
    assert r_paused["status"] == "paused"
    assert r_paused["pause_reason"] == "rate_limit"
    assert r_paused["retry_after_sec"] == pytest.approx(15.0)
    assert r_paused["embedded_now"] == 2
    assert store_rl.status_summary()["by_status"] == {"indexed": 2, "pending": 3}

    prov_ok, _, _ = _fake_provider(768)
    r_resumed = index_pending_chunks(
        store_rl,
        provider=prov_ok,
        scope="rl_resume",
        batch_size=2,
        inter_batch_delay_sec=0.0,
        quota_limiter=SlidingWindowQuotaLimiter(max_texts_per_min=50, max_tokens_per_min=50000, clock_fn=fake_clock, sleep_fn=fake_sleep),
    )
    assert r_resumed["status"] == "completed"
    assert r_resumed["embedded_now"] == 3
    assert r_resumed["skipped_unchanged"] == 2
    assert store_rl.status_summary()["embeddings"] == 5


def test_phase6a1_sqlite_backup_verification_restore_and_concurrent_chat(tmp_path: pathlib.Path, monkeypatch):
    db_path = tmp_path / "sample_with_chat.db"
    backup_dir = tmp_path / "backups"
    monkeypatch.setenv("USE_SQLITE", "true")
    monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
    monkeypatch.setattr("backend.config._settings", None)
    cfg = load_settings(reload_env=False, env_file=None)
    monkeypatch.setattr("backend.config._settings", cfg)
    assert chat_store.get_settings().sqlite_db_path == db_path

    store = SQLiteDocumentStore(db_path=db_path)
    docs = [
        {
            "id": f"doc_{i}",
            "source_file": "admission_process.json",
            "category": "Admissions",
            "question": f"Rule {i}?",
            "answer": f"Official rule text {i}.",
            "last_updated": "2026",
        }
        for i in range(4)
    ]
    prepare_documents_for_indexing(store, docs)
    prov, _, _ = _fake_provider(768)
    index_pending_chunks(store, provider=prov, inter_batch_delay_sec=0.0)

    # Add chat history into same WAL DB and verify concurrent indexing + chat writes
    chat_store._sqlite_save_message("u_test", "sess_1", "user", "Hello?")
    chat_store._sqlite_save_message("u_test", "sess_1", "assistant", "Hi there!", sources=[{"file_name": "admission_process.json"}])

    more_docs = [
        {
            "id": f"extra_{i}",
            "source_file": "verified_facts.json",
            "category": "Facilities",
            "question": f"Extra {i}?",
            "answer": f"GNDEC detail {i}.",
            "last_updated": "2026",
        }
        for i in range(45)
    ]

    def run_chat_writes():
        for j in range(10):
            chat_store._sqlite_save_message("u_conc", "sess_c", "user", f"Concurrent query {j}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(prepare_documents_for_indexing, store, more_docs, tx_batch_size=15)
        f2 = pool.submit(run_chat_writes)
        f1.result()
        f2.result()

    # Create WAL-checkpointed backup & verify table counts
    bak = backup_sqlite_database(db_path, backup_dir=backup_dir, label="pre_index", checkpoint_mode="TRUNCATE")
    assert bak["verified"] is True
    assert bak["table_counts"]["documents"] == 49
    assert bak["table_counts"]["chunks"] == 49
    assert bak["table_counts"]["chunk_embeddings"] == 4
    assert bak["table_counts"]["chat_history"] == 12
    assert not list(backup_dir.glob("*.tmp"))

    # Simulate corruption on active DB and verify atomic restore
    db_path.write_bytes(b"corrupted sqlite header bytes" * 20)
    with pytest.raises((sqlite3.DatabaseError, ValueError)):
        verify_sqlite_database(db_path)

    restored = restore_sqlite_database(pathlib.Path(bak["backup_path"]), db_path)
    assert restored["restored"] is True
    assert restored["table_counts"]["documents"] == 49
    assert restored["table_counts"]["chat_history"] == 12
    post = verify_sqlite_database(db_path)
    assert post["integrity"] == "ok"


def test_phase6a1_gitignore_excludes_large_index_and_backup_artifacts():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for required_pattern in ("*.faiss", "data/full_index/*", "data/backups/*", ".faiss.tmp", "_manifest.json.tmp", "*.db.tmp"):
        assert required_pattern in gi


def test_phase6a1_transient_dns_connecterror_triggers_retry():
    from backend.embeddings import _is_transient_error

    class _FakeConnectError(Exception):
        pass

    dns_exc = _FakeConnectError("[Errno 11001] getaddrinfo failed")
    assert _is_transient_error(dns_exc) is True

    prov_ok, client_ok, sleeps = _fake_provider(768)
    prov_ok.max_retries = 1
    orig_embed = client_ok.models.embed_content
    attempts = [0]

    def flaky_then_ok(*, model, contents, config):
        attempts[0] += 1
        if attempts[0] == 1:
            raise _FakeConnectError("[Errno 11001] getaddrinfo failed")
        return orig_embed(model=model, contents=contents, config=config)

    client_ok.models.embed_content = flaky_then_ok
    vecs = prov_ok.embed_documents(["hello gndec"], batch_size=1)
    assert len(vecs) == 1
    assert prov_ok.total_retries == 1
    assert len(sleeps) == 1
