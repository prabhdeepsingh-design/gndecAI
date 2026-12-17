<div align="center">
  <img src="https://gndec.ac.in/sites/default/logo.png" alt="GNDEC Logo" width="140" />

  # GNDEC AI College Assistant

  **Multilingual, Voice-Enabled Hybrid RAG Assistant for Guru Nanak Dev Engineering College (GNDEC), Ludhiana**

  [![React](https://img.shields.io/badge/React-19-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
  [![Vite](https://img.shields.io/badge/Vite-7-B73BFE?style=for-the-badge&logo=vite&logoColor=FFD62E)](https://vite.dev/)
  [![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
  [![SQLite](https://img.shields.io/badge/SQLite-07405E?style=for-the-badge&logo=sqlite&logoColor=white)](https://sqlite.org/)

  > Developed by **Prabhdeep Singh** — a grounded, bilingual AI assistant for GNDEC admissions, fee structures, scholarships, faculty directories, syllabi, notices, and campus facilities across web and ESP32-S3 hardware.
</div>

---

## Key Capabilities

- **Metadata-Aware Hybrid RAG**: Combines **FAISS** dense vector search (`1024`-dim Cloudflare Workers AI `@cf/qwen/qwen3-embedding-0.6b`) with **BM25Okapi** keyword retrieval and Reciprocal Rank Fusion (RRF), backed by SQLite document/chunk provenance.
- **Multilingual & Cross-Script Support**: Handles **English, Punjabi (Gurmukhi & Roman Punjabi), Hindi (Devanagari), and mixed Punjabi-English** queries with domain-specific query normalization and automatic language matching.
- **Strict Grounding & Fact Verification**: Rejects unsupported numbers, blended fee figures across programs, unverified future admission dates, and out-of-domain questions before returning any response.
- **Cloud Voice Pipeline (STT + TTS)**: Supports browser microphone recording and ESP32-S3 wireless hardware via Groq Whisper (`whisper-large-v3`) with Gemini STT fallback, plus Gemini Cloud TTS spoken playback.
- **Verified Source Citations**: Displays clickable official source cards linked to verified GNDEC portals, brochures, notices, and syllabi.

---

## System Architecture

```mermaid
graph TD
    subgraph Client ["Frontend & Hardware"]
        UI["React 19 + Vite 7 Web UI"]
        ESP["ESP32-S3-N16R8 + INMP441 + MAX98357A"]
    end

    subgraph Backend ["FastAPI Backend"]
        API["REST & SSE Streaming Endpoints"]
        NORM["Multilingual Query Normalizer"]
        RET["Hybrid Retriever (FAISS + BM25 + RRF)"]
        GEN["Grounded Prompt Builder & Generator"]
        VER["Factual & Numerical Verifier"]
        STT["Voice STT / TTS Service"]
    end

    subgraph Storage ["Knowledge & Chat Storage"]
        SQLITE[("SQLite Store + Session History")]
        FAISS[("FAISS 1024-dim Vector Index")]
    end

    UI <-->|HTTP / SSE + Bearer Token| API
    ESP <-->|HTTP + X-API-KEY| API
    API --> STT
    API --> NORM --> RET
    RET <--> FAISS
    RET <--> SQLITE
    RET --> GEN --> VER --> API
```

---

## Local Setup & Running

### 1. Environment Configuration
Copy `.env.example` to `.env` in the repository root and configure your own API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `API_KEY`, `SESSION_SECRET`). Never commit `.env` or `secrets.h`.

### 2. Backend Setup (FastAPI)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

### 3. Frontend Setup (React + Vite)

```bash
cd support_ui
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

### 4. ESP32-S3 Voice Hardware (Optional)
1. Copy `hardware/esp32s3_voice_stage2/secrets.h.example` to `hardware/esp32s3_voice_stage2/secrets.h`.
2. Fill in your Wi-Fi SSID/password, laptop LAN IP (`BACKEND_HOST`), and `DEVICE_API_KEY` matching `.env`.
3. Flash `hardware/esp32s3_voice_stage2/esp32s3_voice_stage2.ino` to the ESP32-S3-N16R8 (INMP441 mic + MAX98357A speaker).

---

## Testing

```bash
pytest tests/ -v -m "not integration and not live"
```

---

## Author

**Prabhdeep Singh**  
Guru Nanak Dev Engineering College (GNDEC), Ludhiana
