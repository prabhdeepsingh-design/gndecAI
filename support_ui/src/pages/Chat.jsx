import { useEffect, useState, useRef } from "react";
import { AlertCircle, Check, LoaderCircle, Mic, Plus, Send, Square, X } from "lucide-react";
import { startSession, askStream, getHistory, fetchSessions, transcribeAudio } from "../api";
import MessageBubble from "../components/MessageBubble";
import { deduplicateSources } from "../utils/sources";

// The Avatar Orb mini version
function OrbAvatar() {
  return (
    <div className="relative w-8 h-8 shrink-0 mr-3 mt-1">
      <div className="absolute inset-0 rounded-full bg-gradient-to-tr from-[#0066b3] via-[#008000] to-[#f00] blur-sm opacity-90 scale-110" />
      <div className="absolute inset-0 rounded-full bg-gradient-to-tr from-[#0066b3] via-[#f9cf00] to-[#f00]" />
      {/* Mini Eyes */}
      <div className="absolute top-[35%] left-1/2 -translate-x-1/2 flex gap-[2px]">
        <svg width="6" height="8" viewBox="0 0 14 20" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M1.38531 16.903C0.0381373 14.1541 3.51347 10.6033 5.48536 8.35821L6.72145 6.95111C7.21855 6.38521 8.13283 6.4673 8.52046 7.11292L13.1362 14.8023C14.7335 17.4633 11.5173 19.8643 8.84714 18.0051L8.52628 17.7817C6.18244 16.149 3.1952 16.0354 1.38531 16.903Z" fill="white"/>
        </svg>
        <svg width="6" height="8" viewBox="0 0 14 20" fill="none" xmlns="http://www.w3.org/2000/svg" style={{transform: 'scaleX(-1)'}}>
          <path d="M1.38531 16.903C0.0381373 14.1541 3.51347 10.6033 5.48536 8.35821L6.72145 6.95111C7.21855 6.38521 8.13283 6.4673 8.52046 7.11292L13.1362 14.8023C14.7335 17.4633 11.5173 19.8643 8.84714 18.0051L8.52628 17.7817C6.18244 16.149 3.1952 16.0354 1.38531 16.903Z" fill="white"/>
        </svg>
      </div>
    </div>
  );
}

function TypingIndicator() {
  return (
    <div className="flex items-start mb-6">
      <OrbAvatar />
      <div className="flex flex-col flex-1">
        <span className="text-[10px] font-bold text-[#666] mb-1">AI-Assistant</span>
        <div className="flex gap-1.5 px-1 py-2">
          <span className="typing-dot block h-1.5 w-1.5 rounded-full bg-[#0066b3]" />
          <span className="typing-dot block h-1.5 w-1.5 rounded-full bg-[#0066b3]" />
          <span className="typing-dot block h-1.5 w-1.5 rounded-full bg-[#0066b3]" />
        </div>
      </div>
    </div>
  );
}

const SUGGESTED_QUESTIONS = [
  "What B.Tech courses are offered?",
  "How can I apply for admission?",
  "What is the fee structure?",
  "Are there hostel facilities available?"
];

const MAX_RECORDING_SECONDS = 120;
const PREFERRED_MIME_TYPES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/ogg;codecs=opus",
  "audio/ogg",
  "audio/mp4",
];

function extensionForMime(mimeType) {
  const base = String(mimeType || "").split(";")[0].trim().toLowerCase();
  if (base === "audio/ogg") return "ogg";
  if (base === "audio/mp4") return "m4a";
  if (base === "audio/wav" || base === "audio/x-wav") return "wav";
  return "webm";
}

function formatDuration(sec) {
  const mins = String(Math.floor(sec / 60)).padStart(2, "0");
  const rem = String(sec % 60).padStart(2, "0");
  return `${mins}:${rem}`;
}

export default function Chat({ phone, sessionId, onBack, onSelectSession }) {
  const [sessions, setSessions] = useState([]);
  const [messages, setMessages] = useState([]);
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [speechLang, setSpeechLang] = useState("auto");
  const [sttProvider, setSttProvider] = useState("auto"); // "auto" | "gemini" | "groq"
  const [recordingState, setRecordingState] = useState("idle"); // "idle" | "recording" | "transcribing"
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [transcription, setTranscription] = useState("");
  const [transcriptionMeta, setTranscriptionMeta] = useState("");
  const [showTranscription, setShowTranscription] = useState(false);
  const [voiceError, setVoiceError] = useState("");

  // Refs for MediaRecorder lifecycle
  const mediaRecorderRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const audioChunksRef = useRef([]);
  const recordTimerRef = useRef(null);
  const cancelledRecordingRef = useRef(false);
  const messagesEndRef = useRef(null);

  const isListening = recordingState === "recording";
  const isTranscribing = recordingState === "transcribing";

  useEffect(() => {
    fetchSessions(phone).then((d) => setSessions(d.sessions || [])).catch(() => {});
    startSession(phone, sessionId).catch(() => {});
    getHistory(phone, sessionId)
      .then((h) =>
        setMessages(
          (h || []).map((m) => ({
            ...m,
            sources: Array.isArray(m.sources) ? deduplicateSources(m.sources) : [],
          }))
        )
      )
      .catch(() => {});
  }, [phone, sessionId]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  useEffect(() => {
    window.speechSynthesis?.cancel();
    window.dispatchEvent(new CustomEvent("gndec-stop-all-audio"));
    return () => {
      cancelledRecordingRef.current = true;
      releaseMediaResources();
    };
  }, [sessionId]);

  async function submitQuery(text, lang = speechLang) {
    const q = text.trim();
    if (!q || loading) return;
    setQuery("");
    setTranscription("");
    setShowTranscription(false);
    setMessages((m) => [...m, { role: "user", message: q }]);
    setLoading(true);

    let firstToken = true;
    let turnSources = [];
    try {
      await askStream(phone, sessionId, q, lang, (chunk) => {
        if (chunk.type === "sources") {
          turnSources = deduplicateSources(chunk.data || []);
          return;
        }
        if (chunk.type === "blocked") {
          setMessages((m) => [...m, { role: "assistant", message: chunk.message, sources: [] }]);
          setLoading(false);
          return;
        }
        if (chunk.type === "content") {
          if (firstToken) {
            firstToken = false;
            setMessages((m) => [...m, { role: "assistant", message: chunk.data || "", sources: turnSources }]);
          } else {
            setMessages((m) => {
              const copy = [...m];
              const prev = copy[copy.length - 1];
              copy[copy.length - 1] = {
                role: "assistant",
                message: (prev.message || "") + (chunk.data || ""),
                sources: prev.sources || turnSources,
              };
              return copy;
            });
          }
        }
      });
    } catch {
      setMessages((m) => [...m, { role: "assistant", message: "Sorry, an error occurred.", sources: [] }]);
    } finally {
      setLoading(false);
      fetchSessions(phone).then((d) => setSessions(d.sessions || [])).catch(() => {});
    }
  }

  function releaseMediaResources() {
    if (recordTimerRef.current) {
      clearInterval(recordTimerRef.current);
      recordTimerRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch {
          // ignore track stop failures
        }
      });
      mediaStreamRef.current = null;
    }
    mediaRecorderRef.current = null;
  }

  useEffect(() => {
    if (recordingState === "recording" && recordingSeconds >= MAX_RECORDING_SECONDS) {
      stopRecording();
    }
  }, [recordingState, recordingSeconds]);

  async function sendMessage() {
    submitQuery(query);
  }

  async function startRecording() {
    if (loading || recordingState !== "idle") return;
    setVoiceError("");
    setShowTranscription(false);
    setTranscription("");
    setTranscriptionMeta("");

    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices?.getUserMedia ||
      typeof window.MediaRecorder === "undefined"
    ) {
      setVoiceError("Microphone recording (MediaRecorder) is not supported in this browser.");
      return;
    }

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      const name = err?.name || "";
      if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
        setVoiceError("Microphone permission was denied. Allow microphone access in your browser and try again.");
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
        setVoiceError("No microphone was found on this device.");
      } else {
        setVoiceError(`Cannot access microphone (${err?.message || "permission denied or unavailable"}).`);
      }
      return;
    }

    mediaStreamRef.current = stream;
    audioChunksRef.current = [];
    cancelledRecordingRef.current = false;

    const chosenMime =
      typeof window.MediaRecorder.isTypeSupported === "function"
        ? PREFERRED_MIME_TYPES.find((m) => window.MediaRecorder.isTypeSupported(m)) || ""
        : "";

    let recorder;
    try {
      recorder = chosenMime
        ? new window.MediaRecorder(stream, { mimeType: chosenMime })
        : new window.MediaRecorder(stream);
    } catch (err) {
      releaseMediaResources();
      setVoiceError(`Failed to initialize audio recorder (${err?.message || "unsupported format"}).`);
      return;
    }

    const activeMime = recorder.mimeType || chosenMime || "audio/webm";
    mediaRecorderRef.current = recorder;

    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        audioChunksRef.current.push(event.data);
      }
    };

    recorder.onerror = (event) => {
      releaseMediaResources();
      audioChunksRef.current = [];
      setRecordingState("idle");
      setRecordingSeconds(0);
      setVoiceError(`Recording error: ${event?.error?.message || "Microphone capture failed."}`);
    };

    recorder.onstop = async () => {
      const wasCancelled = cancelledRecordingRef.current;
      const capturedChunks = [...audioChunksRef.current];
      audioChunksRef.current = [];
      releaseMediaResources();
      setRecordingSeconds(0);

      if (wasCancelled) {
        setRecordingState("idle");
        return;
      }

      const audioBlob = new Blob(capturedChunks, { type: activeMime });
      if (!audioBlob || audioBlob.size === 0) {
        setRecordingState("idle");
        setVoiceError("Recorded audio was empty. Please speak into the microphone and try again.");
        return;
      }

      setRecordingState("transcribing");
      try {
        const ext = extensionForMime(audioBlob.type || activeMime);
        const result = await transcribeAudio(
          phone,
          audioBlob,
          speechLang,
          `recording-${Date.now()}.${ext}`,
          sttProvider,
        );
        const transcript = (result?.text || "").trim();
        if (!transcript) {
          setVoiceError("No clear speech was recognized. Please try again or type your question.");
          return;
        }
        // Always pause in editable preview; NEVER auto-submit before user confirms.
        setTranscription(transcript);
        setTranscriptionMeta(result?.model ? `${result.provider || "cloud"} · ${result.model}` : "");
        setShowTranscription(true);
      } catch (err) {
        setVoiceError(err?.message || "Speech transcription failed. Please try again.");
      } finally {
        setRecordingState("idle");
      }
    };

    try {
      recorder.start(250);
      setRecordingSeconds(0);
      setRecordingState("recording");
      recordTimerRef.current = setInterval(() => {
        setRecordingSeconds((prev) => prev + 1);
      }, 1000);
    } catch (err) {
      releaseMediaResources();
      setRecordingState("idle");
      setVoiceError(`Could not start audio capture (${err?.message || "error"}).`);
    }
  }

  function stopRecording() {
    const recorder = mediaRecorderRef.current;
    if (recorder && recorder.state !== "inactive") {
      try {
        recorder.stop();
      } catch {
        releaseMediaResources();
        setRecordingState("idle");
      }
    } else {
      releaseMediaResources();
      setRecordingState("idle");
    }
  }

  function cancelRecording() {
    cancelledRecordingRef.current = true;
    setVoiceError("");
    stopRecording();
  }

  async function toggleSpeech() {
    if (recordingState === "recording") {
      stopRecording();
    } else if (recordingState === "idle") {
      await startRecording();
    }
  }

  function handleUseTranscription() {
    const confirmed = transcription.trim();
    if (!confirmed || loading) return;
    setQuery("");
    setShowTranscription(false);
    setTranscription("");
    setVoiceError("");
    submitQuery(confirmed);
  }

  function handleDiscardTranscription() {
    setShowTranscription(false);
    setTranscription("");
  }

  return (
    <div className="flex h-[100dvh] font-sans md:p-4 lg:p-6 md:gap-4 lg:gap-6 overflow-hidden text-[#000] relative bg-[#fff8c6] w-full max-w-[1600px] mx-auto">
      {/* Sidebar */}
      <aside className="w-[260px] lg:w-[300px] flex flex-col shrink-0 hidden md:flex pt-2 z-10">
        <div className="px-4 pb-4 flex items-center gap-2 border-b border-[#ccc]">
           <img src="https://erp.gndec.ac.in/files/gnelogo.png" alt="GNE Logo" className="w-10 h-10 ml-1 opacity-90" />
           <div className="pl-1">
             <p className="font-bold text-sm text-[#000]">GNDEC Chat</p>
             <p className="text-[10px] text-[#666]">Guest Mode</p>
           </div>
        </div>
        <div className="flex-1 overflow-y-auto px-4 py-3 space-y-2">
          {sessions.map((s, i) => {
            const sid = s.id || s;
            const title = s.title || `Chat ${i + 1}`;
            return (
              <button key={sid||i} onClick={() => onSelectSession(sid)} className={`w-full text-left px-4 py-3 rounded-2xl text-xs transition-colors truncate ${sid === sessionId ? "bg-[#0066b3] text-[#fff] font-semibold shadow-md" : "text-[#555] hover:bg-[#eaefcb]"}`} title={title}>
                {title}
              </button>
            );
          })}
        </div>
        <div className="p-4 border-t border-[#ccc]">
           <button onClick={() => onSelectSession(Date.now().toString())} className="w-full flex items-center justify-center gap-2 py-3.5 rounded-[1.25rem] bg-[#008000] text-[#fff] text-sm font-bold hover:bg-[#00aa00] hover:shadow-lg transition-all">
             <Plus className="w-4 h-4"/> New Chat
           </button>
        </div>
      </aside>

      {/* Main Chat Area */}
      <div className="flex-1 flex flex-col relative overflow-hidden bg-[#fffff0] md:border md:border-[#ccc] md:rounded-[2.5rem] md:shadow-sm z-10">
        {/* Header */}
        <header className="flex justify-center items-center h-16 shrink-0 bg-[#fffff0] border-b border-[#ccc] z-10 sticky top-0 shadow-sm">
           <h2 className="font-bold text-[#0066b3]">GNDEC Support</h2>
        </header>

        {/* Messages */}
        <main className="flex-1 overflow-y-auto p-4 sm:p-6 pb-4">
          <div className="max-w-2xl mx-auto flex flex-col justify-end min-h-full">
            {messages.length === 0 && !loading && (
              <div className="flex flex-col items-center justify-center py-10 space-y-6 mt-10">
                <img src="https://erp.gndec.ac.in/files/gnelogo.png" alt="GNDEC Logo" className="w-24 h-24 mb-2 opacity-80" />
                <div className="text-center text-[#555] text-sm font-medium">How can I help you today?</div>
                <div className="flex flex-wrap justify-center gap-3 max-w-lg">
                  {SUGGESTED_QUESTIONS.map((q, idx) => (
                    <button
                      key={idx}
                      onClick={() => submitQuery(q)}
                      className="px-4 py-2.5 rounded-xl bg-[#fff] hover:bg-[#ebf3f9] text-[#000] text-xs border border-[#0066b3] transition-colors shadow-sm"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {messages.map((m, i) => (
              <MessageBubble
                key={i}
                phone={phone}
                role={m.role}
                text={m.message}
                sources={m.sources || []}
                lang={speechLang}
              />
            ))}
            {loading && messages[messages.length - 1]?.role !== "assistant" && <TypingIndicator />}
            <div ref={messagesEndRef} />
          </div>
        </main>

        {/* Input Bar */}
        <div className="shrink-0 p-4 sm:p-6 w-full z-20 bg-[#fffff0]">
          <div className="max-w-3xl mx-auto flex flex-col gap-3">
            {voiceError && (
              <div
                role="alert"
                data-testid="voice-error-banner"
                className="flex items-start justify-between gap-2 rounded-2xl border border-[#e11d48]/30 bg-[#fff1f2] px-4 py-2.5 text-xs text-[#9f1239] shadow-xs"
              >
                <div className="flex items-start gap-2">
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-[#e11d48]" />
                  <span>{voiceError}</span>
                </div>
                <button
                  type="button"
                  onClick={() => setVoiceError("")}
                  aria-label="Dismiss voice error"
                  className="text-[#9f1239]/70 hover:text-[#9f1239]"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            {(isListening || isTranscribing) && (
              <div
                data-testid="voice-recording-status"
                className="flex items-center justify-between gap-3 rounded-2xl border border-[#0066b3]/30 bg-[#eef6fc] px-4 py-2 text-xs text-[#0f172a]"
              >
                <div className="flex items-center gap-2 font-medium">
                  {isListening ? (
                    <>
                      <span className="h-2.5 w-2.5 rounded-full bg-[#dc2626] animate-pulse" />
                      <span>Recording voice input ({formatDuration(recordingSeconds)})</span>
                    </>
                  ) : (
                    <>
                      <LoaderCircle className="w-4 h-4 animate-spin text-[#0066b3]" />
                      <span>
                        Transcribing speech ({sttProvider === "gemini" ? "Gemini 3.5" : sttProvider === "groq" ? "Groq Whisper" : "Auto STT"})...
                      </span>
                    </>
                  )}
                </div>
                {isListening && (
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={stopRecording}
                      className="inline-flex items-center gap-1 rounded-full bg-[#0066b3] px-3 py-1 text-[11px] font-semibold text-white hover:bg-[#004f8a]"
                    >
                      <Square className="w-3 h-3" /> Stop
                    </button>
                    <button
                      type="button"
                      onClick={cancelRecording}
                      className="inline-flex items-center gap-1 rounded-full border border-[#ccc] bg-white px-3 py-1 text-[11px] font-semibold text-[#444] hover:bg-[#f5f5f5]"
                    >
                      <X className="w-3 h-3" /> Cancel
                    </button>
                  </div>
                )}
              </div>
            )}

            {/* Editable Transcription Preview */}
            {showTranscription && (
              <div
                data-testid="transcription-preview-box"
                className="flex flex-col gap-2 rounded-2xl border border-[#0066b3] bg-[#f6fafe] p-3.5 shadow-sm"
              >
                <div className="flex items-center justify-between gap-2 text-[11px] font-semibold text-[#0066b3]">
                  <span>Review &amp; edit transcription before sending</span>
                  {transcriptionMeta && (
                    <span className="rounded bg-white px-2 py-0.5 text-[10px] font-medium text-[#4a6278] border border-[#bfd7eb]">
                      {transcriptionMeta}
                    </span>
                  )}
                </div>
                <textarea
                  id="transcription-preview-input"
                  aria-label="Edit voice transcription"
                  rows={2}
                  value={transcription}
                  onChange={(e) => setTranscription(e.target.value)}
                  className="w-full resize-none rounded-xl border border-[#bfd7eb] bg-white px-3 py-2 text-sm text-[#000] outline-none focus:border-[#0066b3]"
                />
                <div className="flex items-center justify-end gap-2">
                  <button
                    type="button"
                    onClick={handleDiscardTranscription}
                    className="inline-flex items-center gap-1 rounded-full border border-[#ccc] bg-white px-3.5 py-1.5 text-xs font-semibold text-[#444] hover:bg-[#f1f5f9]"
                  >
                    <X className="w-3.5 h-3.5" /> Discard
                  </button>
                  <button
                    type="button"
                    onClick={handleUseTranscription}
                    disabled={loading || !transcription.trim()}
                    className="inline-flex items-center gap-1 rounded-full bg-[#008000] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[#009900] disabled:bg-[#ccc] disabled:text-[#777]"
                  >
                    <Check className="w-3.5 h-3.5" /> Use
                  </button>
                </div>
              </div>
            )}

            <div className="flex items-center gap-1.5 sm:gap-2 bg-[#fff] border border-[#ccc] shadow-sm rounded-[2rem] p-1.5 sm:p-2 pl-4 sm:pl-6">
              <input
                id="chat-query-input"
                name="chatQuery"
                aria-label="Message GNDEC Agent"
                className="flex-1 min-w-0 bg-transparent border-none outline-none text-[14px] sm:text-[15px] text-[#000] placeholder:text-[#888]"
                placeholder="Message GNDEC Agent..."
                value={query}
                onChange={e => setQuery(e.target.value)}
                onKeyDown={e => e.key === 'Enter' && sendMessage()}
              />
              <select
                id="chat-language-select"
                name="language"
                aria-label="Select Language"
                value={speechLang}
                onChange={(e) => setSpeechLang(e.target.value)}
                className="bg-transparent border-none outline-none text-[11px] sm:text-[13px] text-[#666] cursor-pointer hover:text-[#000] transition-colors w-[95px] sm:w-auto shrink-0"
                title="Select Language"
              >
                <option value="auto">Automatic</option>
                <option value="pa-IN">Punjabi (Gurmukhi)</option>
                <option value="pa-Latn">Punjabi (Roman)</option>
                <option value="hi-IN">Hindi</option>
                <option value="en-IN">English</option>
              </select>
              <select
                id="chat-stt-provider-select"
                name="sttProvider"
                aria-label="Speech recognition engine"
                value={sttProvider}
                onChange={(e) => setSttProvider(e.target.value)}
                className="hidden sm:block bg-transparent border-none outline-none text-[11px] sm:text-[12px] text-[#666] cursor-pointer hover:text-[#000] transition-colors shrink-0"
                title="Speech Recognition Engine"
              >
                <option value="auto">Auto STT</option>
                <option value="gemini">Gemini STT</option>
                <option value="groq">Whisper</option>
              </select>
              <button
                type="button"
                onClick={toggleSpeech}
                disabled={loading || isTranscribing}
                aria-label={isListening ? "Stop voice recording" : "Start voice recording"}
                className={`p-2 sm:p-3 shrink-0 rounded-full transition-colors ${isListening ? "bg-[#f00] text-[#fff] animate-pulse shadow-md" : "bg-[#ddd] text-[#555] hover:bg-[#ccc] disabled:opacity-50"}`}
                title={isListening ? "Stop recording" : "Start voice input (Punjabi, Hindi, English supported)"}
              >
                {isListening ? <Square className="w-4 h-4 sm:w-4 sm:h-4"/> : isTranscribing ? <LoaderCircle className="w-4 h-4 animate-spin"/> : <Mic className="w-4 h-4 sm:w-4 sm:h-4"/>}
              </button>
              <button
                type="button"
                onClick={sendMessage}
                disabled={loading || !query.trim()}
                aria-label="Send message"
                className={`p-2 sm:p-3 shrink-0 rounded-full transition-colors ${loading || !query.trim() ? "bg-[#ddd] text-[#999] cursor-not-allowed" : "bg-[#0066b3] text-[#fff] shadow-md hover:bg-[#0072b9] hover:scale-105"}`}
              >
                {loading ? <LoaderCircle className="w-4 h-4 animate-spin"/> : <Send className="w-4 h-4 ml-[-1px] sm:ml-[-2px]"/>}
              </button>
            </div>
          </div>
        </div>

      </div>
    </div>
  );
}