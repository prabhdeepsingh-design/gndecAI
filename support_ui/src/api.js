const BASE_URL = import.meta.env.VITE_API_URL ?? "";

// Short-lived in-memory browser session token cache + single in-flight request lock
// (never persisted to localStorage or sessionStorage)
let cachedToken = null;
let cachedTokenPhone = null;
let cachedTokenExpiresAt = 0;
let inflightTokenPromise = null;
let inflightTokenPhone = null;

function clearCachedToken() {
  cachedToken = null;
  cachedTokenPhone = null;
  cachedTokenExpiresAt = 0;
}

/**
 * Request a short-lived server-signed session token for `phone`.
 * Deduplicates simultaneous boot/mount requests using an in-flight singleton promise.
 * No API key or signing secret is ever stored in frontend code or web storage.
 */
async function ensureSessionToken(phone, forceRefresh = false) {
  const cleanPhone = String(phone || "").trim();
  if (!cleanPhone) {
    throw new Error("Missing session identity");
  }

  if (forceRefresh) {
    clearCachedToken();
    inflightTokenPromise = null;
    inflightTokenPhone = null;
  }

  const nowSec = Math.floor(Date.now() / 1000);
  if (
    !forceRefresh &&
    cachedToken &&
    cachedTokenPhone === cleanPhone &&
    cachedTokenExpiresAt - 30 > nowSec
  ) {
    return cachedToken;
  }

  if (!forceRefresh && inflightTokenPromise && inflightTokenPhone === cleanPhone) {
    return inflightTokenPromise;
  }

  const requestPromise = (async () => {
    try {
      const res = await fetch(`${BASE_URL}/api/auth/session`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "ngrok-skip-browser-warning": "true",
        },
        body: JSON.stringify({ phone: cleanPhone }),
      });

      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Session auth failed: ${res.status}`);
      }

      const data = await res.json();
      if (!data?.token) {
        throw new Error("Session auth failed: missing token");
      }

      const fetchCompletedSec = Math.floor(Date.now() / 1000);
      cachedToken = data.token;
      cachedTokenPhone = cleanPhone;
      cachedTokenExpiresAt = Number(data.expires_at || fetchCompletedSec + 300);
      return cachedToken;
    } finally {
      if (inflightTokenPromise === requestPromise) {
        inflightTokenPromise = null;
        inflightTokenPhone = null;
      }
    }
  })();

  inflightTokenPhone = cleanPhone;
  inflightTokenPromise = requestPromise;
  return requestPromise;
}

async function authHeaders(phone, extra = {}, forceRefresh = false) {
  const token = await ensureSessionToken(phone, forceRefresh);
  return {
    Authorization: `Bearer ${token}`,
    "ngrok-skip-browser-warning": "true",
    ...extra,
  };
}

async function fetchWithSessionAuth(url, phone, options = {}) {
  let headers = await authHeaders(phone, options.headers || {}, false);
  let res = await fetch(url, { ...options, headers });

  if (res.status === 401) {
    clearCachedToken();
    headers = await authHeaders(phone, options.headers || {}, true);
    res = await fetch(url, { ...options, headers });
  }
  return res;
}

/* -------------------------
   SESSION
-------------------------- */
export async function startSession(phone, sessionId) {
  return fetchWithSessionAuth(
    `${BASE_URL}/api/start_session?phone=${encodeURIComponent(phone)}&session_id=${encodeURIComponent(sessionId)}`,
    phone,
  );
}

/* -------------------------
   ASK (SYNC)
-------------------------- */
export async function askSync(phone, sessionId, q, lang = "auto") {
  const res = await fetchWithSessionAuth(
    `${BASE_URL}/api/ask?phone=${encodeURIComponent(phone)}&session_id=${encodeURIComponent(sessionId)}&q=${encodeURIComponent(q)}&lang=${encodeURIComponent(lang)}`,
    phone,
  );

  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(errBody.detail || `Request failed: ${res.status}`);
  }

  return res.json();
}

/* -------------------------
   SPEECH TO TEXT (GEMINI + GROQ WHISPER)
-------------------------- */
export async function transcribeAudio(
  phone,
  audioBlob,
  language = "auto",
  filename = "recording.webm",
  provider = "auto",
) {
  if (!audioBlob || audioBlob.size === 0) {
    throw new Error("Audio recording is empty. Please record before submitting.");
  }

  const formData = new FormData();
  formData.append("file", audioBlob, filename);
  formData.append("language", language || "auto");
  formData.append("provider", provider || "auto");

  const res = await fetchWithSessionAuth(
    `${BASE_URL}/api/transcribe?phone=${encodeURIComponent(phone)}`,
    phone,
    {
      method: "POST",
      body: formData,
    },
  );

  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(errBody.detail || `Transcription failed: ${res.status}`);
  }

  return res.json();
}

/* -------------------------
   TEXT TO SPEECH (GEMINI CLOUD TTS)
-------------------------- */
export async function synthesizeSpeech(phone, text, language = "auto") {
  const clean = String(text || "").trim();
  if (!clean) {
    throw new Error("Nothing to speak.");
  }

  const res = await fetchWithSessionAuth(
    `${BASE_URL}/api/tts?phone=${encodeURIComponent(phone)}`,
    phone,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: clean,
        language: language || "auto",
      }),
    },
  );

  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(errBody.detail || `Speech synthesis failed: ${res.status}`);
  }

  const blob = await res.blob();
  return {
    blob,
    model: res.headers.get("X-TTS-Model") || "gemini-3.8-flash-tts",
    language: res.headers.get("X-TTS-Language") || language || "auto",
    cache: res.headers.get("X-TTS-Cache") || "miss",
  };
}

/* -------------------------
   ASK (STREAM)
-------------------------- */
export async function askStream(phone, sessionId, q, lang, onChunk) {
  const res = await fetchWithSessionAuth(
    `${BASE_URL}/api/ask_stream?phone=${encodeURIComponent(phone)}&session_id=${encodeURIComponent(sessionId)}&q=${encodeURIComponent(q)}&lang=${encodeURIComponent(lang)}`,
    phone,
  );

  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(errBody.detail || `Stream request failed: ${res.status}`);
  }

  if (!res.body) throw new Error("Stream error: no body");

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");

  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();

    if (done) {
      if (buffer.trim()) {
        try {
          handleChunk(JSON.parse(buffer.trim()), onChunk);
        } catch {
          console.warn("Unparsed leftover:", buffer);
        }
      }
      break;
    }

    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n");
    buffer = parts.pop();

    for (const line of parts) {
      const trimmed = line.trim();
      if (!trimmed) continue;

      try {
        handleChunk(JSON.parse(trimmed), onChunk);
      } catch {
        console.warn("Invalid JSON chunk:", trimmed);
      }
    }
  }
}

/* -------------------------
   HISTORY & SESSIONS
-------------------------- */
export async function fetchSessions(phone) {
  const res = await fetchWithSessionAuth(
    `${BASE_URL}/api/sessions?phone=${encodeURIComponent(phone)}`,
    phone,
  );
  if (!res.ok) {
    throw new Error(`Failed to fetch sessions: ${res.status}`);
  }
  return res.json();
}

export async function getHistory(phone, sessionId) {
  const res = await fetchWithSessionAuth(
    `${BASE_URL}/api/history?phone=${encodeURIComponent(phone)}&session_id=${encodeURIComponent(sessionId)}`,
    phone,
  );
  if (!res.ok) {
    throw new Error(`Failed to fetch history: ${res.status}`);
  }
  return res.json();
}

/* -------------------------
   STREAM HANDLER
-------------------------- */
function handleChunk(obj, onChunk) {
  if (!obj || typeof obj !== "object") return;

  switch (obj.type) {
    case "sources":
      onChunk({ type: "sources", data: obj.sources ?? [] });
      break;
    case "content":
      onChunk({ type: "content", data: obj.delta ?? "" });
      break;
    case "blocked":
      onChunk({
        type: "blocked",
        message: obj.message ?? "Request blocked.",
      });
      break;
    case "error":
      onChunk({
        type: "blocked",
        message: obj.message ?? "Temporary error occurred. Please try again.",
      });
      break;
    case "meta":
      onChunk({ type: "meta", data: obj });
      break;
    default:
      console.warn("Unknown chunk type:", obj);
  }
}

/* -------------------------
   TRANSCRIBE (Legacy Alias)
-------------------------- */
export const transcribe = transcribeAudio;
