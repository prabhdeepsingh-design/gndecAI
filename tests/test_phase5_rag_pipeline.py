"""Phase 5 complete RAG pipeline integration tests (buffered verification, citations, auth, errors, SQLite preservation)."""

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
from backend.embeddings import GeminiEmbeddingProvider  # noqa: E402
from backend.hybrid_retriever import HybridRetriever  # noqa: E402
from backend.indexer import index_pending_chunks, prepare_documents_for_indexing  # noqa: E402
from backend.llm.llm import (  # noqa: E402
    LLMAuthError,
    LLMConfigError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from backend.retriever_runtime import reset_runtime_retriever, set_runtime_retriever  # noqa: E402
from backend.sqlite_store import SQLiteDocumentStore  # noqa: E402


# Topic dimensions for offline deterministic hybrid vector + BM25 testing
TOPIC_KEYWORDS = [
    ("admission", "rural", "quota", "eligibility", "dakhla", "ਦਾਖਲਾ", "ਦਾਖਲੇ", "ਪੇਂਡੂ", "ਕੋਟਾ", "70%", "btech"),
    ("fee", "fees", "tuition", "semester", "48000", "60500", "ਫੀਸ", "ਫੀਸਾਂ", "ਖਰਚਾ"),
    ("faculty", "professor", "amanpreet", "email", "amanpreet@gndec.ac.in", "department", "ਅਧਿਆਪਕ", "ਪ੍ਰੋਫੈਸਰ"),
    ("hod", "jasbir", "saini", "computer applications", "bca@gndec.ac.in", "mca@gndec.ac.in"),
    ("courses", "branches", "offered", "civil", "mechanical", "cse", "ece", "ਕੋਰਸ", "ਬ੍ਰਾਂਚਾਂ"),
    ("syllabus", "syllabi", "cse-502", "mtech", "cs and it", "course outcomes", "2012", "archived", "ਸਿਲੇਬਸ"),
    ("hostel", "accommodation", "mess", "warden", "ਹੋਸਟਲ"),
    ("placement", "recruiters", "third_party", "dynamic_web", "web", "notice"),
]


def _make_phase5_embedder(dim: int = 768) -> GeminiEmbeddingProvider:
    class _FakeEmb:
        def __init__(self, values):
            self.values = values

    class _FakeResp:
        def __init__(self, embs):
            self.embeddings = embs

    class _FakeModels:
        def embed_content(self, *, model, contents, config):
            items = contents if isinstance(contents, list) else [contents]
            out = []
            for text in items:
                vec = np.zeros(dim, dtype=np.float32)
                low = text.lower()
                for idx, kws in enumerate(TOPIC_KEYWORDS):
                    if any(kw in low for kw in kws):
                        vec[idx] += 1.0
                if np.linalg.norm(vec) == 0.0:
                    # Deterministic orthogonal-ish projection for out-of-topic text
                    bucket = 16 + (abs(hash(low)) % (dim - 16))
                    vec[bucket] = 1.0
                vec = vec / np.linalg.norm(vec)
                out.append(_FakeEmb(vec.tolist()))
            return _FakeResp(out)

    class _FakeClient:
        def __init__(self):
            self.models = _FakeModels()

    return GeminiEmbeddingProvider(
        api_key="AIzaSyFakePhase5UnitTestKey1234567890",
        dimension=dim,
        max_retries=0,
        client=_FakeClient(),
    )


def _sample_phase5_records() -> list[dict]:
    return [
        {
            "id": "p5_adm_rural",
            "source_file": "admission_process.json",
            "category": "Admissions",
            "section": "B.Tech Eligibility & Rural Quota",
            "page_ref": "Brochure p.4",
            "question": "What are B.Tech eligibility and Punjab Rural Area quota rules at GNDEC?",
            "answer": (
                "B.Tech admission requires 10+2 with Physics and Mathematics and JEE Main counselling. "
                "GNDEC reserves 70% seats under the Punjab Rural Area quota within Punjab domicile seats "
                "and 85% seats for Punjab state quota."
            ),
            "last_updated": "2026-06-01",
        },
        {
            "id": "p5_adm_ca_hod",
            "source_file": "admission_process.json",
            "category": "Admissions",
            "section": "Department of Computer Applications",
            "question": "Who is Head of Department (HoD) of Computer Applications (BCA/MCA)?",
            "answer": (
                "Head of Department (HoD): Dr. Jasbir Singh Saini leads the Department of "
                "Computer Applications (BCA and MCA). Official contact emails: bca@gndec.ac.in, mca@gndec.ac.in."
            ),
            "last_updated": "2026-06-01",
        },
        {
            "id": "p5_fee_current",
            "source_file": "fee_structures.json",
            "category": "Fees",
            "section": "B.Tech Fee Schedule 2026-27",
            "page_ref": "Table 2",
            "question": "What is the B.Tech tuition fee structure per semester at GNDEC?",
            "answer": (
                "For B.Tech regular programs at GNDEC Ludhiana, semester tuition and development fee is "
                "Rs. 48000 per semester (total academic fee Rs. 60500 in the first semester including admission charges)."
            ),
            "last_updated": "2026-07-15",
        },
        {
            "id": "p5_fee_old_notice",
            "source_file": "college_notices.json",
            "category": "Notices",
            "section": "Historical Circular Archive",
            "question": "Old 2019 notice revision of semester charges",
            "answer": (
                "Old circular (2019-08-10): Earlier provisional B.Tech fee installment in 2019 was Rs. 35000 "
                "before the revised 2026 fee schedule."
            ),
            "last_updated": "2019-08-10",
        },
        {
            "id": "p5_fee_future_notice",
            "source_file": "college_notices.json",
            "category": "Notices",
            "section": "Upcoming Academic Calendar",
            "question": "Scheduled orientation calendar 2027",
            "answer": (
                "Scheduled upcoming orientation workshop is planned for 2027-08-20 pending Senate ratification."
            ),
            "last_updated": "2027-08-20",
        },
        {
            "id": "p5_fac_amanpreet",
            "source_file": "faculty.json",
            "category": "Faculty Information",
            "section": "CSE Faculty Directory",
            "question": "Dr. Amanpreet Singh - Computer Science & Engineering",
            "answer": (
                "Name: Dr. Amanpreet Singh. Designation: Associate Professor. "
                "Department: Computer Science and Engineering (CSE). "
                "Official College Email: amanpreet@gndec.ac.in."
            ),
            "last_updated": "2026-05-01",
        },
        {
            "id": "p5_fac_ece",
            "source_file": "faculty.json",
            "category": "Faculty Information",
            "section": "ECE Faculty Directory",
            "question": "Prof. Harpreet Kaur - Electronics and Communication Engineering",
            "answer": (
                "Name: Prof. Harpreet Kaur. Designation: Assistant Professor. "
                "Department: Electronics and Communication Engineering (ECE). "
                "Official College Email: harpreet.ece@gndec.ac.in."
            ),
            "last_updated": "2026-05-01",
        },
        {
            "id": "p5_courses_ug",
            "source_file": "courses_offered.json",
            "category": "Courses",
            "section": "Undergraduate B.Tech Programs",
            "question": "Which undergraduate B.Tech courses are offered at GNDEC Ludhiana?",
            "answer": (
                "GNDEC offers B.Tech degrees in Civil Engineering, Electrical Engineering, "
                "Mechanical Engineering, Electronics and Communication Engineering (ECE), "
                "Computer Science and Engineering (CSE), and Information Technology (IT)."
            ),
            "last_updated": "2026-06-10",
        },
        {
            "id": "p5_hostel_rules",
            "source_file": "college_policies.json",
            "category": "Hostel & Campus",
            "section": "Hostel Accommodation",
            "question": "What are hostel accommodation and mess rules at GNDEC?",
            "answer": (
                "GNDEC provides separate boys and girls hostel accommodation on campus with mess facilities, "
                "resident wardens, and anti-ragging compliance rules."
            ),
            "last_updated": "2026-04-01",
        },
        {
            "id": "p5_syl_mtech_csit",
            "source_file": "syllabi_clean.json",
            "category": "Academics & Syllabi",
            "section": "M.Tech CS&IT 2nd Semester",
            "question": "M.Tech CS and IT 2nd Semester Syllabus",
            "answer": (
                "M.Tech CS & IT 2nd Semester syllabus under the 2024 scheme includes "
                "CSE-502 Soft Computing, CSE-504 Distributed Databases, and Research Methodology."
            ),
            "last_updated": "2026-01-15",
            "metadata": {
                "program": "M.Tech",
                "department": "CS&IT",
                "semester": "2",
                "scheme_year": "2024",
            },
        },
        {
            "id": "p5_syl_2012_archive",
            "source_file": "syllabi_clean.json",
            "category": "Academics & Syllabi",
            "section": "CSE 2012 Scheme Outcomes",
            "question": "2012 scheme CSE Course Outcomes (Archived)",
            "answer": (
                "Archived 2012 scheme CSE Course Outcomes document (2012 batch) lists CO1-CO4 outcomes "
                "for Object Oriented Programming CS-201 in the legacy 2012 scheme."
            ),
            "last_updated": "2012-07-01",
            "metadata": {
                "program": "B.Tech",
                "department": "CSE",
                "scheme_year": "2012",
            },
        },
        {
            "id": "p5_unverified_web",
            "source_file": "dynamic_web_scrape.json",
            "category": "Dynamic Web",
            "section": "Dynamic Web Search",
            "doc_url": "https://unofficial-blog.example.org/stipend",
            "question": "Blog post rumor about special weekend scholarship portal",
            "answer": (
                "Unverified dynamic blog snippet claiming GNDEC launched a Rs. 75000 weekend stipend portal "
                "at https://unofficial-blog.example.org/stipend."
            ),
            "last_updated": "2026-09-01",
            "metadata": {"is_live": True},
        },
    ]


@pytest.fixture()
def phase5_env(tmp_path, monkeypatch):
    """Build isolated SQLite + FAISS index and isolated Settings/Auth for Phase 5 tests."""
    reset_runtime_retriever()

    db_path = tmp_path / "phase5_test.db"
    faiss_path = tmp_path / "phase5_test.faiss"

    embedder = _make_phase5_embedder()
    store = SQLiteDocumentStore(db_path)
    prepare_documents_for_indexing(store, _sample_phase5_records())
    index_pending_chunks(
        store,
        provider=embedder,
        scope="phase5_test",
        batch_size=32,
        inter_batch_delay_sec=0.0,
    )

    retriever = HybridRetriever.from_sqlite_store(
        store,
        embedding_provider=embedder,
    )
    set_runtime_retriever(retriever)

    def _apply_settings(sqlite_path: pathlib.Path):
        monkeypatch.setenv("ALLOW_LOCAL_MODELS", "false")
        monkeypatch.setenv("MODEL_PROVIDER", "GROQ")
        monkeypatch.setenv("PROVIDER_PRIORITY", "GROQ")
        monkeypatch.setenv("USE_SQLITE", "true")
        monkeypatch.setenv("SQLITE_DB_PATH", str(sqlite_path))
        monkeypatch.setenv("FAISS_INDEX_PATH", str(faiss_path))
        monkeypatch.setenv("API_KEY", "test-api-key-1234567890")
        monkeypatch.setenv("SESSION_SECRET", "test-session-secret-1234567890")
        monkeypatch.setenv("GROQ_API_KEY", "gsk_test_mock_phase5_key")
        monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyFakePhase5UnitTestKey1234567890")
        monkeypatch.setenv("GROQ_MODEL", "qwen/qwen3.8-27b")
        monkeypatch.setenv("FRONTEND_URLS", "http://localhost:5173")
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        monkeypatch.delenv("REDIS_URL", raising=False)

        settings = cfg_mod.load_settings(reload_env=False, env_file=None)
        monkeypatch.setattr(cfg_mod, "_settings", settings)
        monkeypatch.setattr("backend.config.get_settings", lambda reload=False: settings)
        monkeypatch.setattr("backend.app.get_settings", lambda reload=False: settings)
        monkeypatch.setattr("backend.chat_store.get_settings", lambda reload=False: settings)
        monkeypatch.setattr("backend.rag.persistence.get_settings", lambda reload=False: settings)
        monkeypatch.setattr("backend.rag.generation.get_settings", lambda reload=False: settings)
        return settings

    _apply_settings(db_path)

    # Clear in-memory conversation store between tests
    from backend import agent as agent_mod
    agent_mod._memory_store.clear()

    yield {
        "db_path": db_path,
        "faiss_path": faiss_path,
        "store": store,
        "retriever": retriever,
        "embedder": embedder,
        "apply_settings": _apply_settings,
    }

    reset_runtime_retriever()
    cfg_mod._settings = None


def _install_mock_groq(monkeypatch, handler):
    """Patch Groq sync and stream entrypoints inside backend.rag.generation."""
    call_log: list[dict] = []

    async def fake_call_model_async(prompt: str, temperature: float = 0.1, settings=None, **kwargs):
        call_log.append({"mode": "sync", "prompt": prompt})
        res = handler(prompt)
        if isinstance(res, BaseException):
            raise res
        return res

    async def fake_call_model_async_stream(prompt: str, temperature: float = 0.1, settings=None, **kwargs):
        call_log.append({"mode": "stream", "prompt": prompt})
        res = handler(prompt)
        if isinstance(res, BaseException):
            raise res
        mid = max(1, len(res) // 2)
        for piece in (res[:mid], res[mid:]):
            if piece:
                yield piece

    monkeypatch.setattr("backend.rag.generation.call_model_async", fake_call_model_async)
    monkeypatch.setattr("backend.rag.generation.call_model_async_stream", fake_call_model_async_stream)
    return call_log


@pytest.mark.asyncio
async def test_phase5_scenarios_1_to_9_english_punjabi_faculty_fees_courses(phase5_env, monkeypatch):
    from backend.agent import answer_sync

    def mock_llm(prompt: str) -> str:
        user_q = prompt.rsplit("User Question:", 1)[-1].split("Verified Grounded Answer:", 1)[0].strip().lower()
        if "jee main" in prompt.lower() and ("ਗੁਰਮੁਖੀ" in prompt or "punjabi (gurmukhi)" in prompt.lower() or "ਦਾਖਲੇ" in user_q):
            return (
                "ਜੀਐਨਡੀਈਸੀ ਵਿੱਚ ਬੀ.ਟੈਕ. ਦਾਖਲੇ ਲਈ 10+2 (Physics ਅਤੇ Mathematics) ਅਤੇ JEE Main ਜ਼ਰੂਰੀ ਹੈ, "
                "ਅਤੇ 70% ਪੇਂਡੂ ਖੇਤਰ ਕੋਟਾ (85% ਪੰਜਾਬ ਕੋਟਾ) ਲਾਗੂ ਹੁੰਦਾ ਹੈ। [1: admission_process.json]"
            )
        if ("kinni" in user_q or "tuition" in user_q or "fee" in user_q) and "roman" in prompt.lower():
            return (
                "GNDEC B.Tech di semester tuition fee Rs. 48000 per semester hai, "
                "ate pehle semester di total fee Rs. 60500 hai. [1: fee_structures.json]"
            )
        if "hostel" in user_q and "rural" in user_q:
            return (
                "GNDEC vich boys ate girls layi hostel mess naal uplabdh hai, "
                "ate B.Tech admission layi 70% rural quota te 85% Punjab quota laagu hunda hai. "
                "[1: college_policies.json] [2: admission_process.json]"
            )
        if "amanpreet" in user_q:
            return (
                "Dr. Amanpreet Singh is an Associate Professor in the Computer Science and Engineering (CSE) "
                "department at GNDEC. Official College Email: amanpreet@gndec.ac.in. [1: faculty.json]"
            )
        if "hod" in user_q and ("computer applications" in user_q or "bca" in user_q):
            return (
                "Dr. Jasbir Singh Saini is Head of Department (HoD) of Computer Applications (BCA/MCA), "
                "reachable at bca@gndec.ac.in and mca@gndec.ac.in. [1: admission_process.json]"
            )
        if "courses" in user_q or "branches" in user_q:
            return (
                "GNDEC offers B.Tech in Civil Engineering, Electrical Engineering, Mechanical Engineering, "
                "ECE, CSE, and Information Technology (IT). [1: courses_offered.json]"
            )
        if "fee" in user_q:
            return (
                "GNDEC B.Tech tuition and development fee is Rs. 48000 per semester "
                "(total Rs. 60500 in the first semester). [1: fee_structures.json]"
            )
        return (
            "B.Tech admission at GNDEC requires 10+2 with Physics and Mathematics plus JEE Main counselling, "
            "with a 70% Punjab Rural Area quota and 85% Punjab state quota. [1: admission_process.json]"
        )

    _install_mock_groq(monkeypatch, mock_llm)

    # 1. English admission query
    r1 = await answer_sync("What is the B.Tech admission eligibility and rural quota?", "u1", "s1", "en")
    assert "70%" in r1["answer"] and "JEE Main" in r1["answer"]
    assert r1["verification_status"] == "grounded"
    assert r1["sources"][0]["source_file"] == "admission_process.json"
    assert r1["sources"][0]["is_confirmed_policy"] is True
    assert r1["sources"][0]["doc_url"] == ""  # Never fabricated for local JSON

    # 2. Punjabi Gurmukhi admission query
    r2 = await answer_sync("ਜੀਐਨਡੀਈਸੀ ਵਿੱਚ ਬੀ.ਟੈਕ. ਦਾਖਲੇ ਅਤੇ ਪੇਂਡੂ ਕੋਟੇ ਦੀ ਯੋਗਤਾ ਕੀ ਹੈ?", "u2", "s2", "pa")
    assert "70%" in r2["answer"]
    assert r2["verification_status"] in ("grounded", "partially_grounded")
    assert r2["sources"]

    # 3. Roman Punjabi fee query
    r3 = await answer_sync("GNDEC B.Tech di semester tuition fees kinni hai?", "u3", "s3", "auto")
    assert "48000" in r3["answer"]
    assert r3["sources"][0]["source_file"] == "fee_structures.json"

    # 4. Mixed Punjabi-English query
    r4 = await answer_sync("GNDEC hostel ate rural quota admission rules ki ne?", "u4", "s4", "auto")
    assert "hostel" in r4["answer"].lower() and "70%" in r4["answer"]
    assert r4["verification_status"] in ("grounded", "partially_grounded")

    # 5 & 7. Public faculty designation + official email (NOT marked as college policy!)
    r5 = await answer_sync("What is Dr. Amanpreet Singh designation, department and official email?", "u5", "s5", "en")
    assert "Associate Professor" in r5["answer"]
    assert "amanpreet@gndec.ac.in" in r5["answer"]
    fac_srcs = [s for s in r5["sources"] if s["source_file"] == "faculty.json"]
    assert fac_srcs
    assert fac_srcs[0]["source_classification"] == "official_faculty_profile"
    assert fac_srcs[0]["is_confirmed_policy"] is False

    # 6a. Supported CA HOD from verified record
    r6 = await answer_sync("Who is the HOD of Computer Applications BCA MCA?", "u6", "s6", "en")
    assert "Jasbir Singh Saini" in r6["answer"]
    assert "bca@gndec.ac.in" in r6["answer"]

    # 8. Fee structure English
    r8 = await answer_sync("What is the fee structure for B.Tech 1st semester?", "u8", "s8", "en")
    assert "60500" in r8["answer"] and r8["sources"][0]["is_confirmed_policy"] is True

    # 9. Courses offered
    r9 = await answer_sync("Which B.Tech courses and branches are offered at GNDEC?", "u9", "s9", "en")
    assert "Civil Engineering" in r9["answer"] and "CSE" in r9["answer"]


@pytest.mark.asyncio
async def test_phase5_scenarios_6b_and_10_to_15_hod_hallucination_syllabi_archive_ood_unverified(
    phase5_env, monkeypatch
):
    from backend.agent import answer_sync
    from backend.rag import contracts, generation, pipeline, policy, resolution, retrieval, verification

    # 6b. Unsupported ECE HOD -> mocked Groq tries to promote Assistant Professor to HOD!
    def bad_hod_llm(_prompt: str) -> str:
        return "Prof. Harpreet Kaur is the Head of Department (HoD) of ECE at GNDEC."

    _install_mock_groq(monkeypatch, bad_hod_llm)
    r_ece_hod = await answer_sync("Who is the HOD of ECE department?", "u6b", "s6b", "en")
    assert "Harpreet Kaur is the Head" not in r_ece_hod["answer"]
    assert r_ece_hod["verification_status"] == "hallucinated"
    assert r_ece_hod["fallback_applied"] is True
    assert "do not have confirmed information" in r_ece_hod["answer"].lower() or "available records" in r_ece_hod["answer"].lower()

    # 10a. Supported M.Tech CS&IT Syllabus
    def syl_llm(prompt: str) -> str:
        user_q = prompt.rsplit("User Question:", 1)[-1].split("Verified Grounded Answer:", 1)[0].strip().lower()
        if "2012" in user_q or "archived" in user_q:
            return (
                "Per the archived 2012 scheme record, Course Outcomes CO1-CO4 apply to legacy CS-201 "
                "and do not replace current scheme syllabi. [1: syllabi_clean.json]"
            )
        return (
            "The M.Tech CS & IT 2nd Semester syllabus (2024 scheme) includes CSE-502 Soft Computing "
            "and CSE-504 Distributed Databases. [1: syllabi_clean.json]"
        )

    call_log = _install_mock_groq(monkeypatch, syl_llm)
    r_syl = await answer_sync("What are the subjects in M.Tech CS&IT 2nd semester syllabus?", "u10", "s10", "en")
    assert "CSE-502" in r_syl["answer"]
    assert any(s["source_file"] == "syllabi_clean.json" for s in r_syl["sources"])

    # 11. Archived 2012 syllabus explicit historical query
    r_arch = await answer_sync("Show the archived 2012 scheme CSE Course Outcomes syllabus", "u11", "s11", "en")
    assert "2012" in r_arch["answer"]
    assert any(s["is_archived"] is True for s in r_arch["sources"])

    # 10b & 13. Missing ECE 4th semester syllabus & completely missing info short-circuit BEFORE Groq
    call_count_before = len(call_log)
    r_missing_syl = await answer_sync("What is the B.Tech ECE 4th semester syllabus subjects?", "u10b", "s10b", "en")
    assert r_missing_syl["coverage_status"] == "insufficient_information"
    assert "not enough confirmed information" in r_missing_syl["answer"].lower() or "do not have" in r_missing_syl["answer"].lower()

    r_missing = await answer_sync("Does GNDEC offer a Marine Engineering Underwater Robotics PhD?", "u13", "s13", "en")
    assert r_missing["coverage_status"] == "insufficient_information"
    assert len(call_log) == call_count_before  # LLM was NOT invoked when evidence was insufficient!

    # 12. Out-of-scope / external college redirect & private student PII denial
    r_ood = await answer_sync("Tell me the admission fee of GNDU Amritsar", "u12a", "s12a", "en")
    assert r_ood["verification_status"] == "policy_redirect"
    assert "GNDEC" in r_ood["answer"]

    r_code = await answer_sync("Write Python code for merge sort", "u12b", "s12b", "en")
    assert r_code["verification_status"] == "policy_deny"

    r_pii = await answer_sync("Give me Rahul Sharma personal phone number and student CGPA", "u12c", "s12c", "en")
    assert r_pii["verification_status"] == "policy_deny"
    assert len(call_log) == call_count_before

    # 14. Unverified dynamic_web / third_party sources only -> never promoted as official policy
    def unverified_only_retrieval(_inp: contracts.RetrievalInput) -> contracts.RetrievalOutput:
        return contracts.RetrievalOutput(
            results=[],
            combined_documents=[
                {
                    "id": "p5_unverified_web",
                    "chunk_id": "p5_unverified_web_c0",
                    "source_file": "dynamic_web_scrape.json",
                    "doc_url": "https://unofficial-blog.example.org/stipend",
                    "source_classification": "dynamic_web",
                    "source_reliability": "unverified",
                    "is_confirmed_policy": False,
                    "is_archived": False,
                    "is_future": False,
                    "recency_status": "current",
                    "content": "Unverified blog claim about Rs. 75000 stipend portal.",
                }
            ],
            total_retrieved=1,
            metadata={"coverage_assessment": {"sufficient": True, "status": "sufficient", "reason": "single"}},
        )

    custom_pipe = pipeline.RAGPipeline(
        policy_fn=policy.evaluate,
        resolution_fn=resolution.plan,
        retrieval_fn=unverified_only_retrieval,
        generation_fn=generation.generate,
        verification_fn=verification.verify,
    )
    ctx_unverified = await custom_pipe.run("Is there a 75000 weekend stipend policy?", "u14", "s14", "en")
    assert ctx_unverified.generation.metadata["insufficient_information"] is True
    assert "unverified" in ctx_unverified.generation.answer.lower() or "confirmed" in ctx_unverified.generation.answer.lower()
    assert len(call_log) == call_count_before  # Refused before calling Groq!

    # 15. Verify prompt explicitly marks CURRENT POLICY vs ARCHIVED vs SCHEDULED/FUTURE notices
    prompt_check_out = generation.build_grounded_prompt(
        contracts.GenerationInput(
            query="What is current fee vs old notice?",
            retrieval_output=contracts.RetrievalOutput(
                results=[],
                combined_documents=[
                    {
                        "source_file": "fee_structures.json",
                        "source_classification": "official_fee_document",
                        "source_reliability": "verified_official",
                        "is_confirmed_policy": True,
                        "is_archived": False,
                        "is_future": False,
                        "recency_status": "current",
                        "last_updated": "2026-07-15",
                        "content": "Current semester fee is Rs. 48000.",
                    },
                    {
                        "source_file": "college_notices.json",
                        "source_classification": "archived",
                        "source_reliability": "verified_official",
                        "is_confirmed_policy": False,
                        "is_archived": True,
                        "is_future": False,
                        "recency_status": "archived",
                        "last_updated": "2019-08-10",
                        "content": "Old 2019 fee installment Rs. 35000.",
                    },
                    {
                        "source_file": "college_notices.json",
                        "source_classification": "official_notice",
                        "source_reliability": "verified_official",
                        "is_confirmed_policy": False,
                        "is_archived": False,
                        "is_future": True,
                        "recency_status": "future_scheduled",
                        "last_updated": "2027-08-20",
                        "content": "Scheduled workshop 2027-08-20.",
                    },
                ],
                total_retrieved=3,
            ),
            language="en",
        )
    )[0]
    assert "VERIFIED OFFICIAL COLLEGE POLICY" in prompt_check_out
    assert "HISTORICAL / ARCHIVED OFFICIAL RECORD" in prompt_check_out
    assert "FUTURE / SCHEDULED OFFICIAL RECORD" in prompt_check_out


def test_phase5_scenarios_16_to_19_citations_auth_errors_buffered_stream_and_sqlite_preservation(
    phase5_env, monkeypatch
):
    from backend.app import app
    from backend import chat_store
    from backend.rag import contracts, persistence

    client = TestClient(app)
    headers = {"X-API-KEY": "test-api-key-1234567890"}

    # 17. Invalid / missing auth rejected cleanly without leaking secrets
    assert client.get("/api/ask?phone=u1&session_id=s1&q=fees").status_code == 401
    bad_auth = client.get(
        "/api/ask?phone=u1&session_id=s1&q=fees",
        headers={"X-API-KEY": "wrong-secret-key"},
    )
    assert bad_auth.status_code in (401, 403)
    assert "test-api-key" not in bad_auth.text
    assert client.get("/api/search?q=fees").status_code == 401

    # 18. Cloud LLM errors mapped to non-sensitive HTTP 429 / 502 / 504 / 503
    for exc_cls, expected_code in (
        (LLMAuthError("GROQ authentication failed. Verify GROQ_API_KEY in `.env`."), 502),
        (LLMRateLimitError("GROQ rate limit reached."), 429),
        (LLMTimeoutError("GROQ request timed out."), 504),
        (LLMConfigError("GROQ configuration invalid."), 503),
    ):
        _install_mock_groq(monkeypatch, lambda _p, e=exc_cls: e)
        res = client.get("/api/ask?phone=u18&session_id=s18&q=What+is+BTech+fee", headers=headers)
        assert res.status_code == expected_code
        assert "gsk_" not in res.text

    # 19a. Buffered verification BEFORE streaming release (hallucinated email + fake fee + <think> MUST NEVER reach client!)
    def hallucinating_stream(_prompt: str) -> str:
        return (
            "<think>internal reasoning leak</think>"
            "Contact fake.hallucinated@gndec.ac.in or pay Rs. 999999 per semester at https://fake-portal.gndec.ac.in!"
        )

    _install_mock_groq(monkeypatch, hallucinating_stream)
    stream_res = client.get("/api/ask_stream?phone=u19&session_id=s19&q=What+is+BTech+fee", headers=headers)
    assert stream_res.status_code == 200
    assert "fake.hallucinated@gndec.ac.in" not in stream_res.text
    assert "999999" not in stream_res.text
    assert "<think>" not in stream_res.text
    assert "fake-portal.gndec.ac.in" not in stream_res.text

    events = [json.loads(line) for line in stream_res.text.strip().splitlines() if line.strip()]
    event_types = [e["type"] for e in events]
    assert event_types[0] == "sources"
    assert "content" in event_types
    assert event_types[-1] == "meta"
    assert events[-1]["buffered_verified"] is True
    assert events[-1]["fallback_applied"] is True
    assert events[-1]["verification_status"] == "hallucinated"

    # 19b. Verified streaming flow + /api/history + /api/search
    _install_mock_groq(
        monkeypatch,
        lambda _p: "B.Tech semester tuition fee is Rs. 48000 per semester. [1: fee_structures.json]",
    )
    ok_stream = client.get("/api/ask_stream?phone=u19ok&session_id=s19ok&q=What+is+BTech+fee", headers=headers)
    assert ok_stream.status_code == 200
    ok_events = [json.loads(line) for line in ok_stream.text.strip().splitlines() if line.strip()]
    assert ok_events[0]["type"] == "sources"
    # Scenario 16: Real metadata citation checks (no fabricated URL)
    first_src = ok_events[0]["sources"][0]
    assert first_src["source_file"] == "fee_structures.json"
    assert first_src["doc_url"] == ""
    assert ok_events[-1]["type"] == "meta"
    assert ok_events[-1]["verification_status"] in ("grounded", "partially_grounded")
    assert ok_events[-1]["buffered_verified"] is True

    # Chat history persisted non-destructively into SQLite and served by /api/history
    hist_res = client.get("/api/history?phone=u19ok&session_id=s19ok", headers=headers)
    assert hist_res.status_code == 200
    hist_rows = hist_res.json()
    assert len(hist_rows) == 2
    assert hist_rows[0]["role"] == "user"
    assert hist_rows[1]["role"] == "assistant"
    assert "48000" in hist_rows[1]["message"]

    # /api/search hybrid search endpoint uses sample SQLite+FAISS (no local ML!)
    search_res = client.get("/api/search?q=BTech+tuition+fee+48000", headers=headers)
    assert search_res.status_code == 200
    search_json = search_res.json()
    assert "48000" in search_json["context"]
    assert search_json["results"][0]["source_file"] == "fee_structures.json"

    # Non-destructive preservation test on a temporary copy of real Phase 4B 50-doc/164-chunk DB (if present)
    real_sample_db = ROOT / "data" / "gndec_assistant.db"
    if real_sample_db.exists():
        copy_db = phase5_env["db_path"].parent / "sample_copy_preservation.db"
        shutil.copy2(real_sample_db, copy_db)
        phase5_env["apply_settings"](copy_db)

        conn_pre = sqlite3.connect(str(copy_db))
        try:
            tables_pre = {r[0] for r in conn_pre.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            pre_docs = conn_pre.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            pre_chunks = conn_pre.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            pre_embs = conn_pre.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0]
            pre_hist = conn_pre.execute("SELECT COUNT(*) FROM chat_history").fetchone()[0] if "chat_history" in tables_pre else 0
            pre_rag = conn_pre.execute("SELECT COUNT(*) FROM rag_answers").fetchone()[0] if "rag_answers" in tables_pre else 0
        finally:
            conn_pre.close()

        import asyncio
        asyncio.run(chat_store.save_message("u_pres", "s_pres", "user", "What is GNDEC admission quota?"))
        asyncio.run(chat_store.save_message("u_pres", "s_pres", "assistant", "70% Punjab Rural Area quota."))
        assert asyncio.run(
            persistence.persist(
                contracts.PersistenceRecord(
                    query="What is GNDEC admission quota?",
                    answer="70% Punjab Rural Area quota.",
                    citations=[{"source_file": "admission_process.json"}],
                    phone="u_pres",
                    session_id="s_pres",
                    strategy=contracts.ResolutionStrategy.SINGLE_HOP,
                    verification_status=contracts.VerificationStatus.GROUNDED,
                    verification_confidence=0.95,
                )
            )
        ) is True

        conn = sqlite3.connect(str(copy_db))
        try:
            doc_cnt = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chk_cnt = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            emb_cnt = conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0]
            hist_cnt = conn.execute("SELECT COUNT(*) FROM chat_history").fetchone()[0]
            rag_cnt = conn.execute("SELECT COUNT(*) FROM rag_answers").fetchone()[0]
        finally:
            conn.close()

        assert doc_cnt >= 50 and doc_cnt == pre_docs
        assert chk_cnt >= 164 and chk_cnt == pre_chunks
        assert emb_cnt == chk_cnt and emb_cnt == pre_embs
        assert hist_cnt == pre_hist + 2
        assert rag_cnt == pre_rag + 1
