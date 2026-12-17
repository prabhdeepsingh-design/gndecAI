"""Phase 5.1 tests: Punjabi verification, Groq failover telemetry, and AsyncOpenAI/httpx client cleanup."""

from __future__ import annotations

import json
import logging
import pathlib
import sys
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import RateLimitError

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import backend.config as cfg_mod  # noqa: E402
from backend.embeddings import GeminiEmbeddingProvider  # noqa: E402
from backend.hybrid_retriever import HybridRetriever  # noqa: E402
from backend.indexer import index_pending_chunks, prepare_documents_for_indexing  # noqa: E402
from backend.llm.llm import (  # noqa: E402
    call_model_async,
    call_model_async_stream,
    clear_llm_runtime_state,
    get_last_llm_telemetry,
)
from backend.rag import contracts, generation, verification  # noqa: E402
from backend.retriever_runtime import reset_runtime_retriever, set_runtime_retriever  # noqa: E402
from backend.sqlite_store import SQLiteDocumentStore  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_llm_state():
    clear_llm_runtime_state()
    yield
    clear_llm_runtime_state()


def _make_dummy_429() -> RateLimitError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(status_code=429, request=req)
    return RateLimitError("Rate limit reached", response=resp, body=None)


# ---------------------------------------------------------------------------
# 1. Punjabi Verification (Gurmukhi, Roman, Mixed + Strict Factual Guards)
# ---------------------------------------------------------------------------

def _mtech_fee_retrieval_output() -> contracts.RetrievalOutput:
    return contracts.RetrievalOutput(
        results=[],
        total_retrieved=1,
        combined_documents=[
            {
                "id": "fee_mtech",
                "chunk_id": "fee_mtech_c0",
                "source_file": "fee_structures.json",
                "category": "Admissions & Fees",
                "section": "M.Tech Fee Structure",
                "doc_url": "https://admission.gndec.ac.in/Fee_Structure.php",
                "source_classification": "official_fee_document",
                "source_reliability": "verified_official",
                "is_confirmed_policy": True,
                "is_archived": False,
                "is_future": False,
                "recency_status": "current",
                "content": (
                    "Detailed fee structure for M.Tech at GNDEC Ludhiana: "
                    "| Sem | Hostel Boys | Hostel Girls | PMS Total | TFW Total | Gen Total | "
                    "| 1 | 27839 | 28600 | 12639 | 17600 | 50600 | "
                    "| 2 | 19020 | 20320 | 5439 | 19159 | 42320 | "
                    "Admission rules apply for Punjab State Quota 85% and Rural Quota 70%."
                ),
            }
        ],
    )


@pytest.mark.asyncio
async def test_phase5_1_gurmukhi_roman_and_mixed_punjabi_verification_pass_and_guard():
    ret_out = _mtech_fee_retrieval_output()

    # Valid Gurmukhi answer with table/prose (exact structure that failed with 0.172 previously)
    gurmukhi_ans = (
        "GNDEC ਵਿੱਚ M.Tech. ਦੀ ਫੀਸ ਸੈਮਸਟਰ ਅਤੇ ਵਿਦਿਆਰਥੀ ਦੀ ਸ਼੍ਰੇਣੀ (ਜਿਵੇਂ ਕਿ PMS, TFW, ਜਾਂ General) "
        "ਅਤੇ ਹਸਟਲ ਦੀ ਸਹੂਲਤ ਦੇ ਆਧਾਰ 'ਤੇ ਵੱਖਰੀ ਹੈ। ਹੇਠਾਂ ਦਿੱਤੀ ਗਈ ਸਾਰਣੀ ਵਿੱਚ ਅਧਿਕਾਰਤ ਫੀਸ ਵੇਰਵੇ ਹਨ [1: fee_structures.json]:\n"
        "| 1 | PMS | 12639 | TFW | 17600 | Gen | 50600 | ਹਸਟਲ (ਲੜਕੇ) 27839 | ਹਸਟਲ (ਲੜਕੀਆਂ) 28600 |"
    )
    res_pa = await verification.verify(
        contracts.VerificationInput(
            query="ਜੀਐਨਡੀਈਸੀ ਵਿੱਚ M.Tech ਦੀ ਫੀਸ ਕਿੰਨੀ ਹੈ?",
            generation_output=contracts.GenerationOutput(
                answer=gurmukhi_ans,
                metadata={"language_profile": "punjabi_gurmukhi"},
            ),
            retrieval_output=ret_out,
        )
    )
    assert res_pa.status == contracts.VerificationStatus.GROUNDED
    assert res_pa.metadata["fallback_applied"] is False
    assert res_pa.metadata["overlap_ratio"] >= 0.50

    # Roman Punjabi with narrow-space grouped currency (19 020)
    roman_ans = (
        "GNDEC vich M.Tech di semester fee structure PMS layi Rs. 12\u202f639 ate "
        "General total fee Rs. 50\u202f600 pehle semester vich hai, "
        "te duje semester vich hostel boys 19\u202f020 rupees hai. [1: fee_structures.json]"
    )
    res_roman = await verification.verify(
        contracts.VerificationInput(
            query="GNDEC vich M.Tech di fee kinni hai?",
            generation_output=contracts.GenerationOutput(
                answer=roman_ans,
                metadata={"language_profile": "roman_punjabi"},
            ),
            retrieval_output=ret_out,
        )
    )
    assert res_roman.status == contracts.VerificationStatus.GROUNDED
    assert res_roman.metadata["fallback_applied"] is False

    # Mixed Punjabi-English
    mixed_ans = (
        "GNDEC ਵਿੱਚ M.Tech fee structure ਤੋਂ ਇਲਾਵਾ B.Tech ਲਈ 70% Rural Quota ਅਤੇ 85% Punjab State Quota ਲਾਗੂ ਹੈ।"
    )
    res_mixed = await verification.verify(
        contracts.VerificationInput(
            query="GNDEC ਵਿੱਚ rural quota ਕੀ ਹੈ?",
            generation_output=contracts.GenerationOutput(
                answer=mixed_ans,
                metadata={"language_profile": "mixed_gurmukhi_english"},
            ),
            retrieval_output=ret_out,
        )
    )
    assert res_mixed.status == contracts.VerificationStatus.GROUNDED

    # Guard 1: Unsupported narrow-space grouped fake number in Gurmukhi MUST fail as HALLUCINATED
    bad_num_pa = await verification.verify(
        contracts.VerificationInput(
            query="ਜੀਐਨਡੀਈਸੀ ਵਿੱਚ M.Tech ਦੀ ਫੀਸ ਕਿੰਨੀ ਹੈ?",
            generation_output=contracts.GenerationOutput(
                answer="GNDEC ਵਿੱਚ M.Tech ਦੀ ਫੀਸ 99\u202f999 ਰੁਪਏ ਪ੍ਰਤੀ ਸੈਮਸਟਰ ਹੈ।",
                metadata={"language_profile": "punjabi_gurmukhi"},
            ),
            retrieval_output=ret_out,
        )
    )
    assert bad_num_pa.status == contracts.VerificationStatus.HALLUCINATED
    assert bad_num_pa.metadata["fallback_applied"] is True

    # Guard 2: Off-topic Gurmukhi claim without numbers (wrong topic) MUST fail as UNGROUNDED
    offtopic_pa = await verification.verify(
        contracts.VerificationInput(
            query="ਲਾਈਬ੍ਰੇਰੀ ਅਤੇ ਖੇਡਾਂ ਬਾਰੇ ਦੱਸੋ",
            generation_output=contracts.GenerationOutput(
                answer="ਕਾਲਜ ਦੀ ਲਾਈਬ੍ਰੇਰੀ ਅਤੇ ਖੇਡਾਂ ਦੇ ਮੈਦਾਨ ਵਿੱਚ ਵਿਦਿਆਰਥੀਆਂ ਲਈ ਵਿਸ਼ੇਸ਼ ਸਹੂਲਤ ਹੈ।",
                metadata={"language_profile": "punjabi_gurmukhi"},
            ),
            retrieval_output=ret_out,
        )
    )
    assert offtopic_pa.status == contracts.VerificationStatus.UNGROUNDED
    assert offtopic_pa.metadata["fallback_applied"] is True

    # Guard 3: Fake email or URL in Gurmukhi MUST fail as HALLUCINATED
    bad_email_pa = await verification.verify(
        contracts.VerificationInput(
            query="ਫੀਸ ਸੰਪਰਕ ਦੱਸੋ",
            generation_output=contracts.GenerationOutput(
                answer="M.Tech ਫੀਸ ਲਈ fake.office@gndec.ac.in ਜਾਂ https://fake-fees.gndec.ac.in ਵੇਖੋ।",
                metadata={"language_profile": "punjabi_gurmukhi"},
            ),
            retrieval_output=ret_out,
        )
    )
    assert bad_email_pa.status == contracts.VerificationStatus.HALLUCINATED
    assert bad_email_pa.metadata["fallback_applied"] is True


# ---------------------------------------------------------------------------
# 2. Groq Failover Telemetry (Sync + Stream + Generation/Agent Metadata)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_phase5_1_groq_failover_telemetry_and_client_close(monkeypatch, caplog):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_phase51_mock_key")
    monkeypatch.setenv("MODEL_PROVIDER", "GROQ")
    monkeypatch.setenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    monkeypatch.setenv("GROQ_MODEL_PRIORITY", "qwen/qwen3.8-27b,openai/gpt-oss-120b")
    settings = cfg_mod.load_settings(reload_env=False, env_file=None)

    closed_count = 0

    class FakeCompletions:
        async def create(self, *, model, messages, stream=False, **kwargs):
            if model == "qwen/qwen3.8-27b":
                raise _make_dummy_429()
            if stream:
                async def _gen():
                    yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Verified "))])
                    yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="failover text."))])
                return _gen()
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Sync failover answer."))]
            )

    class FakeAsyncClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=FakeCompletions())

        async def close(self):
            nonlocal closed_count
            closed_count += 1

    monkeypatch.setattr("backend.llm.llm._build_groq_client", lambda _cfg: FakeAsyncClient())

    # Sync failover + telemetry + client close
    with caplog.at_level(logging.INFO, logger="backend.llm.llm"):
        tele_sync: dict = {}
        ans = await call_model_async("Hello GNDEC", settings=settings, telemetry_out=tele_sync)

    assert ans == "Sync failover answer."
    assert tele_sync["configured_model"] == "qwen/qwen3.8-27b"
    assert tele_sync["model_used"] == "openai/gpt-oss-120b"
    assert tele_sync["failover_used"] is True
    assert tele_sync["attempted_models"] == ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
    assert get_last_llm_telemetry()["model_used"] == "openai/gpt-oss-120b"
    assert closed_count == 1
    assert any("LLM failover active" in rec.message and "openai/gpt-oss-120b" in rec.message for rec in caplog.records)

    # Clear cooldowns so stream test also exercises primary->secondary failover
    clear_llm_runtime_state()
    caplog.clear()

    tele_stream: dict = {}
    stream_parts: list[str] = []
    async for delta in call_model_async_stream("Stream hello", settings=settings, telemetry_out=tele_stream):
        stream_parts.append(delta)

    assert "".join(stream_parts) == "Verified failover text."
    assert tele_stream["configured_model"] == "qwen/qwen3.8-27b"
    assert tele_stream["model_used"] == "openai/gpt-oss-120b"
    assert tele_stream["failover_used"] is True
    assert closed_count == 2


@pytest.mark.asyncio
async def test_phase5_1_end_to_end_failover_metadata_and_lifecycle_via_api(tmp_path, monkeypatch):
    reset_runtime_retriever()

    # Tiny isolated sample store + embedder
    def _embedder():
        import numpy as np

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
                    v = np.zeros(768, dtype=np.float32)
                    v[0] = 1.0
                    out.append(_Emb((v / np.linalg.norm(v)).tolist()))
                return _Resp(out)

        return GeminiEmbeddingProvider(
            api_key="AIzaSyFakePhase51TestKey1234567890",
            dimension=768,
            max_retries=0,
            client=SimpleNamespace(models=_Models()),
        )

    db_path = tmp_path / "phase51.db"
    store = SQLiteDocumentStore(db_path)
    records = [
        {
            "id": "p51_mtech_fee",
            "source_file": "fee_structures.json",
            "category": "Admissions & Fees",
            "section": "M.Tech Fee Structure",
            "question": "What is M.Tech fee structure at GNDEC?",
            "answer": "M.Tech 1st semester PMS fee is 12639, TFW fee is 17600, General total fee is 50600, hostel boys 27839.",
            "last_updated": "2026-07-01",
        }
    ]
    embedder = _embedder()
    prepare_documents_for_indexing(store, records)
    index_pending_chunks(store, provider=embedder, scope="p51", batch_size=16, inter_batch_delay_sec=0.0)
    retriever = HybridRetriever.from_sqlite_store(store, embedding_provider=embedder)
    set_runtime_retriever(retriever)

    monkeypatch.setenv("ALLOW_LOCAL_MODELS", "false")
    monkeypatch.setenv("MODEL_PROVIDER", "GROQ")
    monkeypatch.setenv("PROVIDER_PRIORITY", "GROQ")
    monkeypatch.setenv("USE_SQLITE", "true")
    monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
    monkeypatch.setenv("API_KEY", "test-api-key-1234567890")
    monkeypatch.setenv("SESSION_SECRET", "test-session-secret-1234567890")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_phase51_mock")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyFakePhase51TestKey1234567890")
    monkeypatch.setenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    monkeypatch.setenv("GROQ_MODEL_PRIORITY", "qwen/qwen3.8-27b,openai/gpt-oss-120b")
    monkeypatch.setenv("FRONTEND_URLS", "http://localhost:5173")
    monkeypatch.delenv("REDIS_URL", raising=False)

    settings = cfg_mod.load_settings(reload_env=False, env_file=None)
    monkeypatch.setattr(cfg_mod, "_settings", settings)
    monkeypatch.setattr("backend.config.get_settings", lambda reload=False: settings)
    monkeypatch.setattr("backend.app.get_settings", lambda reload=False: settings)
    monkeypatch.setattr("backend.chat_store.get_settings", lambda reload=False: settings)
    monkeypatch.setattr("backend.rag.persistence.get_settings", lambda reload=False: settings)
    monkeypatch.setattr("backend.rag.generation.get_settings", lambda reload=False: settings)

    closed_clients = 0

    class FakeFailoverCompletions:
        async def create(self, *, model, messages, stream=False, **kwargs):
            if model == "qwen/qwen3.8-27b":
                raise _make_dummy_429()
            pa_reply = (
                "GNDEC ਵਿੱਚ M.Tech ਦੀ ਫੀਸ ਪਹਿਲੇ ਸੈਮਸਟਰ ਲਈ PMS 12639, TFW 17600 ਅਤੇ General 50600 ਰੁਪਏ ਹੈ "
                "(ਹਸਟਲ ਲੜਕੇ 27839)। [1: fee_structures.json]"
            )
            if stream:
                async def _g():
                    yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=pa_reply))])
                return _g()
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=pa_reply))])

    class FakeClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=FakeFailoverCompletions())

        async def close(self):
            nonlocal closed_clients
            closed_clients += 1

    monkeypatch.setattr("backend.llm.llm._build_groq_client", lambda _cfg: FakeClient())

    from backend.app import app

    client = TestClient(app)
    headers = {"X-API-KEY": "test-api-key-1234567890"}

    # Stream request with Gurmukhi query + failover to gpt-oss-120b
    res_stream = client.get(
        "/api/ask_stream?phone=p51_u&session_id=p51_s1&lang=pa-IN&q=ਜੀਐਨਡੀਈਸੀ+ਵਿੱਚ+M.Tech+ਦੀ+ਫੀਸ+ਕਿੰਨੀ+ਹੈ",
        headers=headers,
    )
    assert res_stream.status_code == 200
    events = [json.loads(line) for line in res_stream.text.strip().splitlines() if line.strip()]
    meta = events[-1]
    assert meta["type"] == "meta"
    assert meta["verification_status"] == "grounded"
    assert meta["model"] == "openai/gpt-oss-120b"
    assert meta["configured_model"] == "qwen/qwen3.8-27b"
    assert meta["failover_used"] is True
    assert closed_clients == 1

    # Sync request after primary is on cooldown reports same failover telemetry cleanly
    res_sync = client.get(
        "/api/ask?phone=p51_u&session_id=p51_s2&lang=pa-IN&q=ਜੀਐਨਡੀਈਸੀ+ਵਿੱਚ+M.Tech+ਦੀ+ਫੀਸ+ਕਿੰਨੀ+ਹੈ",
        headers=headers,
    )
    assert res_sync.status_code == 200
    body = res_sync.json()
    assert body["verification_status"] == "grounded"
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["failover_used"] is True
    assert closed_clients == 2

    reset_runtime_retriever()
    cfg_mod._settings = None
