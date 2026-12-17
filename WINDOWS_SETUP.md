# Windows PowerShell Setup & Startup Guide (Cloud-First Architecture)

This guide explains how to set up and run the **GNDEC Punjabi + English AI College Assistant** on **Windows** using cloud APIs only (no local LLMs, no PyTorch, no Ollama, and no Docker required).

---

## 1. Prerequisites Check

Open **PowerShell** in the project root folder (`gndec_chat_support-development`) and verify your tools:

```powershell
py -3.11 --version
node --version
npm --version
```

Expected:
- Python `3.11.8`
- Node.js `v20+` (verified `v24.21.0`) and npm (`11.19.0`)

---

## 2. Backend Setup (Python 3.11.8 Virtual Environment)

> **Important:** Do **not** run `pip install -r requirements.txt`. That legacy file installs PyTorch and local embedding models (`sentence-transformers`), which consume heavy RAM and disk space on an 8 GB laptop. Use `requirements-cloud.txt` instead.

Create and activate the virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If PowerShell says script execution is disabled, either run:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
> or run commands directly using `.\.venv\Scripts\python.exe` without activating.

Upgrade `pip` and install the cloud-first minimal dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-cloud.txt
```

Verify no prohibited local AI packages were installed:

```powershell
.\.venv\Scripts\python.exe -m pip list | Select-String -Pattern "torch|sentence-transformers|transformers|ollama|whisper|vllm"
```

(Expected output: nothing / empty.)

---

## 3. Environment Variables (`.env`) Setup

1. Create `.env` from `.env.example` (if not already created):

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

2. Open `.env` in Notepad or VS Code:

```powershell
notepad .env
```

3. Add your real API keys inside `.env`:
   - `GEMINI_API_KEY=` *(Required in Phase 2 for Google Gemini cloud embeddings — get from https://aistudio.google.com/apikey)*
   - `GROQ_API_KEY=` *(Used for Groq cloud LLM and Whisper speech-to-text — get from https://console.groq.com/keys)*
   - `API_KEY=` *(Set a local secret string for backend endpoint protection)*

**Security Rules:**
- Never commit `.env` to Git (`.gitignore` excludes `.env`).
- Never paste your real API keys into frontend files (`support_ui/`) or documentation.

---

## 4. Phase 2 Verification Check

Run the Phase 2 verification script to check Python 3.11.8, minimal dependencies, config import, zero local models, and Gemini cloud embeddings (`768` dimensions):

```powershell
.\.venv\Scripts\python.exe scripts\verify_phase2.py
```

---

## 5. Frontend Setup (`support_ui`)

Install React + Vite packages (no AI models are installed in the browser):

```powershell
cd support_ui
npm install
cd ..
```

---

## 6. Windows PowerShell Startup Instructions (Once Backend & Index Are Ready in Phases 3–4)

Use two separate PowerShell terminals in the project root:

### Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`)

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

- Health endpoint: `http://127.0.0.1:8000/health`
- Swagger API docs: `http://127.0.0.1:8000/docs`

### Terminal 2 — React Frontend (`http://localhost:5173`)

```powershell
cd support_ui
npm run dev
```

- Frontend URL: `http://localhost:5173`
- Vite automatically proxies `/api/*` requests to `http://127.0.0.1:8000` (configured in `support_ui/vite.config.js`).

> **Note for Phase 2:** Do not start the full `backend.app:app` server yet until Phase 3/4 removes local model imports from `backend/vectorstore.py` and builds the Gemini-based FAISS index.
