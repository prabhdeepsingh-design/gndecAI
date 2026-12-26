import React, { useState, useEffect, useId, useRef } from "react";
import { FileText, LoaderCircle, Pause, Play, RotateCcw, Square, Volume2 } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import SourceCard from "./SourceCard";
import { deduplicateSources } from "../utils/sources";
import { synthesizeSpeech } from "../api";

const STOP_ALL_AUDIO_EVENT = "gndec-stop-all-audio";

function stripMarkdownNode(props) {
  const rest = { ...props };
  delete rest.node;
  return rest;
}

// The Avatar Orb mini version
function OrbAvatar() {
  return (
    <div className="relative w-8 h-8 shrink-0 mr-3 mt-1">
      <div className="absolute inset-0 rounded-full bg-gradient-to-tr from-[#0066b3] via-[#008000] to-[#f00] blur-sm opacity-90 scale-110" />
      <div className="absolute inset-0 rounded-full bg-gradient-to-tr from-[#0066b3] via-[#f9cf00] to-[#f00]" />
      {/* Mini Eyes */}
      <div className="absolute top-[35%] left-1/2 -translate-x-1/2 flex gap-[2px]">
        <svg width="6" height="8" viewBox="0 0 14 20" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M1.38531 16.903C0.0381373 14.1541 3.51347 10.6033 5.48536 8.35821L6.72145 6.95111C7.21855 6.38521 8.13283 6.4673 8.52046 7.11292L13.1362 14.8023C14.7335 17.4633 11.5173 19.8643 8.84714 18.0051L8.52628 17.7817C6.18244 16.149 3.1952 16.0354 1.38531 16.903Z" fill="white" />
        </svg>
        <svg width="6" height="8" viewBox="0 0 14 20" fill="none" xmlns="http://www.w3.org/2000/svg" style={{ transform: 'scaleX(-1)' }}>
          <path d="M1.38531 16.903C0.0381373 14.1541 3.51347 10.6033 5.48536 8.35821L6.72145 6.95111C7.21855 6.38521 8.13283 6.4673 8.52046 7.11292L13.1362 14.8023C14.7335 17.4633 11.5173 19.8643 8.84714 18.0051L8.52628 17.7817C6.18244 16.149 3.1952 16.0354 1.38531 16.903Z" fill="white" />
        </svg>
      </div>
    </div>
  );
}

export default function MessageBubble({ role, text, sources = [], lang = "auto", phone = "" }) {
  const isAssistant = role === "assistant";
  // ttsState: "idle" | "loading" | "playing" | "paused"
  const [ttsState, setTtsState] = useState("idle");
  const [hasCachedAudio, setHasCachedAudio] = useState(false);
  const [ttsError, setTtsError] = useState("");
  const [ttsModelLabel, setTtsModelLabel] = useState("");

  const audioRef = useRef(null);
  const cachedAudioUrlRef = useRef("");
  const usingBrowserSpeechRef = useRef(false);
  const instanceId = useId();
  const instanceIdRef = useRef(instanceId);

  const displaySources = isAssistant ? deduplicateSources(sources) : [];

  // Detect script for language-aware speech synthesis (using explicit Unicode escapes)
  const hasGurmukhi = /[\u0A00-\u0A7F]/.test(text || "");
  const hasDevanagari = /[\u0900-\u097F]/.test(text || "");
  const isPunjabi = hasGurmukhi || lang === "pa-IN" || lang === "pa-Latn";
  const isHindi = hasDevanagari || (!hasGurmukhi && lang === "hi-IN");

  // Strip Markdown formatting for clean browser English fallback speech
  const stripMarkdown = (raw) => {
    if (!raw) return "";
    return raw
      .replace(/<think>[\s\S]*?(?:<\/think>|$)/gi, "")
      .replace(/\[\s*\d+(?:\s*:\s*[^\]\n]+|\s*,\s*\d+)*\s*\]/g, "")
      .replace(/【\s*\d+(?:\s*[†:][^】\n]*)?\s*】/g, "")
      .replace(/```[\s\S]*?```/g, "")
      .replace(/`[^`]*`/g, "")
      .replace(/#{1,6}\s/g, "")
      .replace(/\*\*([^*]+)\*\*/g, "$1")
      .replace(/\*([^*]+)\*/g, "$1")
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/!\[([^\]]*)\]\([^)]*\)/g, "")
      .replace(/_{1,2}([^_]+)_{1,2}/g, "$1")
      .replace(/~{2}([^~]+)~{2}/g, "$1")
      .replace(/\|/g, ", ")
      .replace(/`/g, "")
      .replace(/\n+/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  };

  const stopPlayback = () => {
    if (audioRef.current) {
      try {
        audioRef.current.pause();
        audioRef.current.currentTime = 0;
      } catch {
        // ignore audio reset failures
      }
      audioRef.current = null;
    }
    if (usingBrowserSpeechRef.current) {
      window.speechSynthesis?.cancel();
      usingBrowserSpeechRef.current = false;
    }
    setTtsState("idle");
  };

  useEffect(() => {
    const handleGlobalStop = (event) => {
      if (event?.detail?.sourceId !== instanceIdRef.current) {
        stopPlayback();
      }
    };
    window.addEventListener(STOP_ALL_AUDIO_EVENT, handleGlobalStop);
    return () => {
      window.removeEventListener(STOP_ALL_AUDIO_EVENT, handleGlobalStop);
      stopPlayback();
      if (cachedAudioUrlRef.current) {
        URL.revokeObjectURL(cachedAudioUrlRef.current);
        cachedAudioUrlRef.current = "";
      }
    };
  }, []);

  const playUrl = async (objectUrl) => {
    stopPlayback();
    window.dispatchEvent(
      new CustomEvent(STOP_ALL_AUDIO_EVENT, { detail: { sourceId: instanceIdRef.current } }),
    );
    const audio = new Audio(objectUrl);
    audioRef.current = audio;
    audio.onended = () => {
      setTtsState("idle");
    };
    audio.onerror = () => {
      setTtsState("idle");
      setTtsError("Audio playback failed in browser.");
    };
    await audio.play();
    setTtsState("playing");
  };

  const speakWithBrowserFallback = () => {
    // Never pass Punjabi/Hindi to Windows English SAPI voices
    if (isPunjabi || isHindi || typeof window.speechSynthesis === "undefined") {
      return false;
    }
    const cleanText = stripMarkdown(text);
    if (!cleanText) return false;

    const voices = window.speechSynthesis.getVoices();
    const enVoice =
      voices.find((v) => v.lang === "en-IN") ||
      voices.find((v) => v.lang?.startsWith("en")) ||
      voices[0];
    if (!enVoice) return false;

    window.dispatchEvent(
      new CustomEvent(STOP_ALL_AUDIO_EVENT, { detail: { sourceId: instanceIdRef.current } }),
    );
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.voice = enVoice;
    utterance.lang = enVoice.lang || "en-IN";
    utterance.onend = () => {
      usingBrowserSpeechRef.current = false;
      setTtsState("idle");
    };
    utterance.onerror = () => {
      usingBrowserSpeechRef.current = false;
      setTtsState("idle");
    };
    usingBrowserSpeechRef.current = true;
    setTtsModelLabel("Browser voice");
    setTtsState("playing");
    window.speechSynthesis.speak(utterance);
    return true;
  };

  const handlePlayOrReplay = async () => {
    if (!isAssistant || !text || ttsState === "loading") return;
    setTtsError("");

    if (cachedAudioUrlRef.current) {
      try {
        await playUrl(cachedAudioUrlRef.current);
        return;
      } catch {
        // Re-fetch if cached blob URL became invalid
        URL.revokeObjectURL(cachedAudioUrlRef.current);
        cachedAudioUrlRef.current = "";
        setHasCachedAudio(false);
      }
    }

    if (!phone) {
      if (!speakWithBrowserFallback()) {
        setTtsError("Voice playback requires an active chat session.");
      }
      return;
    }

    window.dispatchEvent(
      new CustomEvent(STOP_ALL_AUDIO_EVENT, { detail: { sourceId: instanceIdRef.current } }),
    );
    setTtsState("loading");
    try {
      const targetLang = hasGurmukhi ? "pa-IN" : hasDevanagari ? "hi-IN" : lang;
      const result = await synthesizeSpeech(phone, text, targetLang);
      const objectUrl = URL.createObjectURL(result.blob);
      if (cachedAudioUrlRef.current) {
        URL.revokeObjectURL(cachedAudioUrlRef.current);
      }
      cachedAudioUrlRef.current = objectUrl;
      setHasCachedAudio(true);
      setTtsModelLabel(result.model || "gemini-3.8-flash-tts");
      await playUrl(objectUrl);
    } catch (err) {
      setTtsState("idle");
      if (!speakWithBrowserFallback()) {
        setTtsError(err?.message || "Voice playback unavailable right now.");
      }
    }
  };

  const handlePause = () => {
    if (audioRef.current && ttsState === "playing") {
      audioRef.current.pause();
      setTtsState("paused");
    } else if (usingBrowserSpeechRef.current && window.speechSynthesis?.speaking) {
      window.speechSynthesis.pause();
      setTtsState("paused");
    }
  };

  const handleResume = async () => {
    if (audioRef.current && ttsState === "paused") {
      await audioRef.current.play();
      setTtsState("playing");
    } else if (usingBrowserSpeechRef.current && window.speechSynthesis?.paused) {
      window.speechSynthesis.resume();
      setTtsState("playing");
    }
  };

  if (isAssistant) {
    return (
      <div className="flex items-start mb-6">
        <OrbAvatar />
        <div className="flex flex-col flex-1 min-w-0 group w-full">
          <div className="flex flex-wrap items-center gap-2 mb-1.5">
            <span className="text-[10px] font-bold text-[#666]">AI - Assistant</span>

            {/* Voice Output Controls */}
            {ttsState === "loading" && (
              <span className="inline-flex items-center gap-1 rounded-full border border-[#0066b3]/30 bg-[#eef6fc] px-2.5 py-0.5 text-[10px] font-semibold text-[#0066b3]">
                <LoaderCircle className="w-3 h-3 animate-spin" /> Generating voice...
              </span>
            )}

            {ttsState === "idle" && (
              <button
                type="button"
                onClick={handlePlayOrReplay}
                data-testid="tts-play-button"
                className="inline-flex items-center gap-1 rounded-full border border-[#0066b3]/30 bg-[#f6fafe] px-2.5 py-0.5 text-[10px] font-semibold text-[#0066b3] hover:bg-[#e3f0fa] transition-colors"
                title={hasCachedAudio ? "Replay voice response" : "Listen to response"}
              >
                {hasCachedAudio ? (
                  <>
                    <RotateCcw className="w-3 h-3" /> Replay
                  </>
                ) : (
                  <>
                    <Volume2 className="w-3 h-3" /> Listen
                  </>
                )}
              </button>
            )}

            {ttsState === "playing" && (
              <div className="inline-flex items-center gap-1">
                <button
                  type="button"
                  onClick={handlePause}
                  data-testid="tts-pause-button"
                  className="inline-flex items-center gap-1 rounded-full border border-[#0066b3] bg-[#0066b3] px-2.5 py-0.5 text-[10px] font-semibold text-white hover:bg-[#004f8a]"
                  title="Pause voice"
                >
                  <Pause className="w-3 h-3" /> Pause
                </button>
                <button
                  type="button"
                  onClick={stopPlayback}
                  data-testid="tts-stop-button"
                  className="inline-flex items-center gap-1 rounded-full border border-[#ccc] bg-white px-2.5 py-0.5 text-[10px] font-semibold text-[#444] hover:bg-[#f5f5f5]"
                  title="Stop voice"
                >
                  <Square className="w-2.5 h-2.5" /> Stop
                </button>
              </div>
            )}

            {ttsState === "paused" && (
              <div className="inline-flex items-center gap-1">
                <button
                  type="button"
                  onClick={handleResume}
                  data-testid="tts-resume-button"
                  className="inline-flex items-center gap-1 rounded-full border border-[#008000] bg-[#008000] px-2.5 py-0.5 text-[10px] font-semibold text-white hover:bg-[#009900]"
                  title="Resume voice"
                >
                  <Play className="w-3 h-3" /> Resume
                </button>
                <button
                  type="button"
                  onClick={handlePlayOrReplay}
                  className="inline-flex items-center gap-1 rounded-full border border-[#0066b3]/30 bg-[#f6fafe] px-2.5 py-0.5 text-[10px] font-semibold text-[#0066b3] hover:bg-[#e3f0fa]"
                  title="Restart from beginning"
                >
                  <RotateCcw className="w-3 h-3" /> Restart
                </button>
                <button
                  type="button"
                  onClick={stopPlayback}
                  className="inline-flex items-center gap-1 rounded-full border border-[#ccc] bg-white px-2.5 py-0.5 text-[10px] font-semibold text-[#444] hover:bg-[#f5f5f5]"
                  title="Stop voice"
                >
                  <Square className="w-2.5 h-2.5" /> Stop
                </button>
              </div>
            )}

            {ttsModelLabel && ttsState !== "idle" && (
              <span className="text-[9px] text-[#777]">{ttsModelLabel}</span>
            )}
            {ttsError && (
              <span className="text-[10px] text-[#b91c1c]" role="status">{ttsError}</span>
            )}
          </div>
          <div className="bg-[#fff] border border-[#0066b3] rounded-2xl rounded-tl-sm px-5 py-3.5 text-[#000] text-sm leading-relaxed bubble-text shadow-sm w-full break-words overflow-hidden">
            {text.split(/(<think>[\s\S]*?<\/think>|<think>[\s\S]*)/gi).map((part, i) => {
              if (!part) return null;
              if (/^<think>/i.test(part)) {
                const inner = part.replace(/^<think>/i, "").replace(/<\/think>$/i, "").trim();
                return (
                  <div key={i} className="text-xs text-[#555] italic bg-[#f1f5f7] p-3 rounded-lg my-2 border-l-2 border-[#ccc] font-serif">
                    💭 Thinking: {inner}
                  </div>
                );
              }
              return (
                <div key={i} className="markdown-content">
                  <ReactMarkdown
                    remarkPlugins={[remarkGfm]}
                    components={{
                      table: (props) => (
                        <div className="overflow-x-auto my-3 rounded-lg border border-gray-300 shadow-xs">
                          <table className="min-w-full text-xs text-left border-collapse" {...stripMarkdownNode(props)} />
                        </div>
                      ),
                      thead: (props) => (
                        <thead className="bg-[#f1f5f7] border-b border-gray-300" {...stripMarkdownNode(props)} />
                      ),
                      th: (props) => (
                        <th className="border-r border-gray-300 px-3 py-2 font-semibold text-gray-800 last:border-r-0 whitespace-nowrap" {...stripMarkdownNode(props)} />
                      ),
                      td: (props) => (
                        <td className="border-b border-r border-gray-200 px-3 py-1.5 text-gray-700 last:border-r-0" {...stripMarkdownNode(props)} />
                      ),
                      tr: (props) => (
                        <tr className="even:bg-gray-50/75 hover:bg-blue-50/50 transition-colors" {...stripMarkdownNode(props)} />
                      ),
                      a: (props) => (
                        <a className="text-[#0066b3] underline font-medium hover:text-[#004f8a]" target="_blank" rel="noopener noreferrer" {...stripMarkdownNode(props)} />
                      ),
                    }}
                  >
                    {part}
                  </ReactMarkdown>
                </div>
              );
            })}
          </div>
          {displaySources.length > 0 && (
            <div className="mt-2 flex flex-col gap-1">
              <span className="text-[10px] font-bold text-[#0066b3] uppercase tracking-wider flex items-center gap-1">
                <FileText className="w-3 h-3" /> Referenced Sources &amp; Files ({displaySources.length}):
              </span>
              <div className="flex gap-2 overflow-x-auto pb-1 scrollbar-hide">
                {displaySources.map((s, idx) => (
                  <SourceCard
                    key={s.group_key || s.parent_doc_id || `${s.file_name || s.source_file || "src"}_${idx}`}
                    s={s}
                    index={s.index || idx + 1}
                  />
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="flex justify-end mb-6 w-full">
      <div className="bg-[#0066b3] rounded-2xl rounded-tr-sm px-5 py-3.5 max-w-[75%] w-fit text-[#fff] text-sm leading-relaxed whitespace-pre-wrap shadow-sm break-words overflow-hidden inline-block">
        {text}
      </div>
    </div>
  );
}