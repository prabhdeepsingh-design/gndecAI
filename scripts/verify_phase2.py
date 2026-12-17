"""
scripts/verify_phase2.py — Phase 2 Cloud-First Verification Runner
===================================================================
Checks ONLY the Phase 2 verification items:
  1. Python 3.11.8 virtual environment works
  2. Minimal backend dependencies are installed
  3. GEMINI_API_KEY is detected without displaying it
  4. One test document sentence can be embedded using Gemini (RETRIEVAL_DOCUMENT)
  5. Returned vector dimension is exactly 768 (or configured GEMINI_EMBEDDING_DIMENSION)
  6. A second test query (Punjabi + English) can also be embedded (RETRIEVAL_QUERY)
  7. No local AI model or prohibited heavy ML package is loaded/installed
  8. Backend configuration imports cleanly without crashing
  9. Existing frontend files remain intact
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import importlib
import importlib.metadata as md
import math
import platform
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _get_process_rss_mb() -> float:
    """Read current Windows process working set (RAM) in MB without extra deps."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.wintypes.DWORD]
        fn.restype = ctypes.wintypes.BOOL
        if fn(handle, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return -1.0


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def main() -> int:
    print("=== Phase 2 Cloud-First Verification ===")

    # 1. Python 3.11.8 & venv check
    py_ver = platform.python_version()
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    print(f"[1] Python version: {py_ver} | Inside venv: {in_venv} | Executable: {sys.executable}")
    if not py_ver.startswith("3.11."):
        print("FAIL: Expected Python 3.11.x")
        return 1

    # 2. Required cloud packages check
    required_modules = [
        "fastapi",
        "uvicorn",
        "httpx",
        "dotenv",
        "pydantic",
        "groq",
        "openai",
        "google.genai",
        "faiss",
        "rank_bm25",
        "numpy",
    ]
    for mod in required_modules:
        importlib.import_module(mod)
    print(f"[2] Minimal cloud backend packages imported OK ({len(required_modules)} modules).")

    # 7a. Prohibited packages check (installed distributions)
    prohibited_dists = {
        "torch",
        "sentence-transformers",
        "transformers",
        "ollama",
        "langchain-ollama",
        "openai-whisper",
        "faster-whisper",
        "vllm",
        "onnxruntime",
    }
    installed_dists = {dist.metadata["Name"].lower() for dist in md.distributions() if dist.metadata.get("Name")}
    found_prohibited = sorted(prohibited_dists & installed_dists)
    if found_prohibited:
        print(f"FAIL [7]: Prohibited local AI package(s) installed: {found_prohibited}")
        return 1
    print("[7] Verified zero prohibited local AI packages installed.")

    # 8. Backend configuration import check
    from backend.config import get_settings
    from backend.embeddings import get_embedding_provider

    settings = get_settings(reload=True)
    summary = settings.redacted_summary()
    print(f"[8] Backend config loaded OK (non-secret summary): {summary}")

    # 9. Frontend files intact check
    expected_ui_files = [
        ROOT_DIR / "support_ui" / "package.json",
        ROOT_DIR / "support_ui" / "vite.config.js",
        ROOT_DIR / "support_ui" / "src" / "App.jsx",
        ROOT_DIR / "support_ui" / "src" / "api.js",
        ROOT_DIR / "support_ui" / "src" / "pages" / "Chat.jsx",
        ROOT_DIR / "support_ui" / "src" / "components" / "MessageBubble.jsx",
    ]
    missing_ui = [str(p.relative_to(ROOT_DIR)) for p in expected_ui_files if not p.exists()]
    if missing_ui:
        print(f"FAIL [9]: Missing frontend files: {missing_ui}")
        return 1
    print("[9] Existing React + Vite frontend files intact.")

    # 3. GEMINI_API_KEY detection (never display key)
    print(f"[3] GEMINI_API_KEY detected: {settings.gemini_configured}")
    if not settings.gemini_configured:
        print(
            "PENDING [3-6]: GEMINI_API_KEY is not configured in `.env` yet. "
            "Add GEMINI_API_KEY=<your_key> to `.env` and re-run this script."
        )
        return 2

    # 4, 5, 6. Live Gemini embedding test (1 document + 1 query)
    provider = get_embedding_provider(reload_settings=True)
    doc_text = "Guru Nanak Dev Engineering College (GNDEC), Ludhiana offers B.Tech and M.Tech programs."
    query_text = "GNDEC Ludhiana ਵਿੱਚ ਕਿਹੜੇ courses ਹਨ? What courses are offered?"

    doc_vec = provider.embed_document(doc_text)
    query_vec = provider.embed_query(query_text)

    expected_dim = settings.gemini_embedding_dimension
    if len(doc_vec) != expected_dim or len(query_vec) != expected_dim:
        print(
            f"FAIL [5]: Dimension mismatch (doc={len(doc_vec)}, query={len(query_vec)}, expected={expected_dim})"
        )
        return 1

    sim = _cosine_similarity(doc_vec, query_vec)
    print(f"[4] Document sentence embedded successfully (len={len(doc_vec)}).")
    print(f"[5] Returned vector dimension matches expected ({expected_dim}).")
    print(f"[6] Second test query embedded successfully (len={len(query_vec)}, cosine_sim={sim:.4f}).")

    # 7b. Verify no local AI modules were loaded in memory
    loaded_prohibited = [
        m for m in ("torch", "sentence_transformers", "transformers", "ollama", "whisper", "onnxruntime")
        if m in sys.modules
    ]
    if loaded_prohibited:
        print(f"FAIL [7]: Prohibited module loaded in runtime: {loaded_prohibited}")
        return 1

    rss_mb = _get_process_rss_mb()
    print(f"[MEM] Current Python process working set: {rss_mb} MB | Local AI models loaded: None")
    print("ALL PHASE 2 CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
