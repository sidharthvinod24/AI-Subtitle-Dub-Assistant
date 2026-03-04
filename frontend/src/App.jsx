import { useState, useEffect, useRef } from "react";
import "./App.css";

const API = "http://localhost:8000";

const STYLES = ["aesthetic", "youtube", "netflix", "anime"];
const ENCODINGS = ["soft", "hard"];
const LANGUAGES = [
  { code: "en", label: "English" },
  { code: "es", label: "Spanish" },
  { code: "fr", label: "French" },
  { code: "de", label: "German" },
  { code: "ja", label: "Japanese" },
  { code: "zh", label: "Chinese" },
  { code: "ko", label: "Korean" },
  { code: "ar", label: "Arabic" },
];

const DUB_LANGUAGES = [
  { label: "Chinese",  voice: "zh-CN-XiaoxiaoNeural" },
  { label: "Spanish",  voice: "es-ES-AlvaroNeural" },
  { label: "French",   voice: "fr-FR-DeniseNeural" },
  { label: "German",   voice: "de-DE-KatjaNeural" },
  { label: "Japanese", voice: "ja-JP-NanamiNeural" },
  { label: "Korean",   voice: "ko-KR-SunHiNeural" },
  { label: "Arabic",   voice: "ar-EG-SalmaNeural" },
  { label: "English",  voice: "en-US-JennyNeural" },
];

// ── Hooks ─────────────────────────────────────────────────────────────────────

function useStatus(active) {
  const [status, setStatus] = useState({
    status: "idle",
    message: "",
    base_name: null,
  });
  useEffect(() => {
    if (!active) return;
    const id = setInterval(async () => {
      try {
        const res = await fetch(`${API}/status`);
        const data = await res.json();
        setStatus(data);
        if (["done", "error"].includes(data.status)) clearInterval(id);
      } catch {
        /* ignore */
      }
    }, 1500);
    return () => clearInterval(id);
  }, [active]);
  return status;
}

// ── Components ────────────────────────────────────────────────────────────────

function StatusPill({ status }) {
  const map = {
    idle: { color: "var(--muted)", label: "Idle", icon: "○" },
    downloading: { color: "#F59E0B", label: "Downloading", icon: "↓" },
    transcribing: { color: "var(--accent)", label: "Transcribing", icon: "◎" },
    burning: { color: "#A78BFA", label: "Burning", icon: "◈" },
    done: { color: "#34D399", label: "Done", icon: "✓" },
    error: { color: "#F87171", label: "Error", icon: "✕" },
  };
  const s = map[status] || map.idle;
  const isActive = ["downloading", "transcribing", "burning"].includes(status);
  return (
    <div
      className="status-pill"
      style={{
        background: s.color + "18",
        border: `1px solid ${s.color}40`,
        color: s.color,
      }}
    >
      <span
        className={
          isActive ? "status-pill__icon--spinning" : "status-pill__icon--static"
        }
      >
        {s.icon}
      </span>
      {s.label}
    </div>
  );
}

function Label({ children }) {
  return <div className="label">{children}</div>;
}

function Toggle({ label, sublabel, checked, onChange }) {
  return (
    <div
      className={`mode-toggle ${checked ? "mode-toggle--local" : "mode-toggle--cloud"}`}
      onClick={() => onChange(!checked)}
    >
      <div>
        <div
          className={`mode-toggle__label ${checked ? "mode-toggle__label--local" : "mode-toggle__label--cloud"}`}
        >
          {label}
        </div>
        {sublabel && <div className="mode-toggle__sublabel">{sublabel}</div>}
      </div>
      <div
        className={`mode-toggle__track ${checked ? "mode-toggle__track--on" : "mode-toggle__track--off"}`}
      >
        <div
          className={`mode-toggle__thumb ${checked ? "mode-toggle__thumb--on" : "mode-toggle__thumb--off"}`}
        />
      </div>
    </div>
  );
}

function Bubble({ role, text }) {
  const isUser = role === "user";
  return (
    <div
      className={`bubble-row ${isUser ? "bubble-row--user" : "bubble-row--assistant"}`}
    >
      {!isUser && <div className="bubble-avatar">AI</div>}
      <div
        className={`bubble ${isUser ? "bubble--user" : "bubble--assistant"}`}
      >
        {text}
      </div>
    </div>
  );
}

// ── App ───────────────────────────────────────────────────────────────────────

export default function App() {
  const [mode, setMode] = useState("youtube");
  const [url, setUrl] = useState("");
  const [file, setFile] = useState(null);
  const [style, setStyle] = useState("aesthetic");
  const [language, setLanguage] = useState("en");
  const [encoding, setEncoding] = useState("soft");
  const [useLocal, setUseLocal] = useState(false);
  const [polling, setPolling] = useState(false);
  const statusData = useStatus(polling);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [transcript, setTranscript] = useState(null);
  const [showTranscript, setShowTranscript] = useState(false);
  const [dubLang, setDubLang] = useState(DUB_LANGUAGES[0]);
  const [dubStatus, setDubStatus] = useState({ status: "idle", message: "" });
  const dubPollRef = useRef(null);
  const chatEndRef = useRef(null);

  async function fetchTranscript() {
    try {
      const res = await fetch(`${API}/transcript`);
      if (res.ok) setTranscript(await res.json());
    } catch {
      /* ignore */
    }
  }

  useEffect(() => {
    fetch(`${API}/restore`)
      .then((r) => r.json())
      .then((data) => {
        if (data.restored) {
          fetch(`${API}/status`)
            .then((r) => r.json())
            .then((s) => {
              if (s.status === "done") fetchTranscript();
            });
        }
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    if (statusData.status === "done" && statusData.base_name) {
      setPolling(false);
      setTranscript(null);
      setShowTranscript(false);
      fetchTranscript();
    }
    if (statusData.status === "error") setPolling(false);
  }, [statusData.status, statusData.base_name]);

  async function handleProcess() {
    setMessages([]);
    setTranscript(null);
    setPolling(true);
    if (mode === "youtube") {
      await fetch(`${API}/process/youtube`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url,
          style,
          desired_language: language,
          subtitle_encoding: encoding,
          use_local: useLocal,
        }),
      });
    } else {
      const form = new FormData();
      form.append("file", file);
      form.append("style", style);
      form.append("desired_language", language);
      form.append("subtitle_encoding", encoding);
      form.append("use_local", useLocal);
      await fetch(`${API}/process/local`, { method: "POST", body: form });
    }
  }

  async function handleAsk() {
    if (!question.trim() || asking) return;
    const q = question.trim();
    setQuestion("");
    setMessages((m) => [...m, { role: "user", text: q }]);
    setAsking(true);
    try {
      const res = await fetch(`${API}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }),
      });
      const data = await res.json();
      setMessages((m) => [
        ...m,
        { role: "assistant", text: data.answer || data.detail },
      ]);
    } catch {
      setMessages((m) => [
        ...m,
        { role: "assistant", text: "Error connecting to server." },
      ]);
    }
    setAsking(false);
  }

  async function handleDub() {
    setDubStatus({ status: "dubbing", message: "Starting..." });
    await fetch(`${API}/dub`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_language: dubLang.label, voice: dubLang.voice }),
    });
    dubPollRef.current = setInterval(async () => {
      try {
        const res = await fetch(`${API}/dub/status`);
        const data = await res.json();
        setDubStatus(data);
        if (data.status === "done" || data.status === "error") {
          clearInterval(dubPollRef.current);
        }
      } catch { /* ignore */ }
    }, 1500);
  }

  const isDone = statusData.status === "done";
  const isProcessing = ["downloading", "transcribing", "burning"].includes(
    statusData.status,
  );
  const isDubbing = dubStatus.status === "dubbing";
  const isDubDone = dubStatus.status === "done";
  const canSend = isDone && !asking && question.trim();

  return (
    <div className="app">
      {/* Background */}
      <div className="noise" />
      <div className="grid-bg" />
      <div className="glow-orb glow-orb--tl" />
      <div className="glow-orb glow-orb--br" />

      {/* Header */}
      <header className="app-header">
        <div style={{ display: "flex", alignItems: "baseline" }}>
          <h1 className="app-header__logo">
            Sub<span>sync</span>
          </h1>
          <span className="app-header__tagline">AI Subtitle Studio</span>
        </div>
        <StatusPill status={statusData.status} />
      </header>

      {/* Main */}
      <main className="app-main">
        {/* ── Sidebar ── */}
        <aside className="sidebar">
          {/* Source */}
          <div>
            <Label>Source</Label>
            <div className="source-toggle">
              {["youtube", "local"].map((m) => (
                <button
                  key={m}
                  className={`source-toggle__btn ${mode === m ? "source-toggle__btn--active" : "source-toggle__btn--inactive"}`}
                  onClick={() => setMode(m)}
                >
                  {m === "youtube" ? "▶ YouTube" : "⬡ Local"}
                </button>
              ))}
            </div>
          </div>

          {/* Input */}
          <div>
            <Label>Input</Label>
            {mode === "youtube" ? (
              <input
                className="input"
                placeholder="https://youtube.com/watch?v=..."
                value={url}
                onChange={(e) => setUrl(e.target.value)}
              />
            ) : (
              <label className={`drop-zone ${file ? "drop-zone--active" : ""}`}>
                <span className="drop-zone__icon">⬡</span>
                <span className="drop-zone__label">
                  {file ? file.name : "DROP FILE OR CLICK"}
                </span>
                <input
                  type="file"
                  accept="video/*"
                  style={{ display: "none" }}
                  onChange={(e) => setFile(e.target.files[0])}
                />
              </label>
            )}
          </div>

          {/* Style + Language */}
          <div className="options-grid">
            <div>
              <Label>Subtitle Style</Label>
              <select
                className="select"
                value={style}
                onChange={(e) => setStyle(e.target.value)}
              >
                {STYLES.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <Label>Subtitle Language</Label>
              <select
                className="select"
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
              >
                {LANGUAGES.map((l) => (
                  <option key={l.code} value={l.code}>
                    {l.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Encoding */}
          <div>
            <Label>Encoding</Label>
            <div className="encoding-group">
              {ENCODINGS.map((e) => (
                <button
                  key={e}
                  className={`encoding-btn ${encoding === e ? "encoding-btn--active" : "encoding-btn--inactive"}`}
                  onClick={() => setEncoding(e)}
                >
                  {e === "soft" ? "◎ Soft" : "◉ Hard"}
                </button>
              ))}
            </div>
            <p className="encoding-hint">
              {encoding === "soft"
                ? "Embedded track — fast, toggleable in player"
                : "Burned in — slower, universal compatibility"}
            </p>
          </div>

          {/* Processing mode */}
          <div>
            <Label>Processing Mode</Label>
            <Toggle
              label={useLocal ? "Local (Offline)" : "Cloud (Groq + Gemini)"}
              sublabel={
                useLocal
                  ? "Whisper + Qwen3 — private, needs GPU"
                  : "Groq Whisper + Gemini — fast, any machine"
              }
              checked={useLocal}
              onChange={setUseLocal}
            />
          </div>

          {/* Process */}
          <button
            className="btn-primary"
            onClick={handleProcess}
            disabled={
              isProcessing || (mode === "youtube" ? !url.trim() : !file)
            }
          >
            {isProcessing ? "◎ Processing..." : "▶ Process Video"}
          </button>

          {/* Status */}
          {(isProcessing || statusData.message) && (
            <div className="status-card">
              <p className="status-card__message">{statusData.message}</p>
              {isProcessing && (
                <div className="status-card__bar">
                  <div className="status-card__bar-fill" />
                </div>
              )}
            </div>
          )}

          {/* Downloads */}
          {isDone && (
            <div className="downloads">
              <Label>Downloads</Label>
              <a
                href={`${API}/download/video`}
                download
                style={{ textDecoration: "none" }}
              >
                <div className="dl-btn dl-btn--video">
                  <span>↓</span> Subtitled Video
                </div>
              </a>
              <a
                href={`${API}/download/srt`}
                download
                style={{ textDecoration: "none" }}
              >
                <div className="dl-btn dl-btn--srt">
                  <span>↓</span> SRT File
                </div>
              </a>
            </div>
          )}

          {/* Dub Section */}
          {isDone && (
            <div className="dub-section">
              <Label>Dub Video</Label>
              <select
                className="select"
                value={dubLang.voice}
                onChange={(e) =>
                  setDubLang(DUB_LANGUAGES.find((l) => l.voice === e.target.value))
                }
                disabled={isDubbing}
              >
                {DUB_LANGUAGES.map((l) => (
                  <option key={l.voice} value={l.voice}>
                    {l.label}
                  </option>
                ))}
              </select>
              <button
                className="btn-primary"
                onClick={handleDub}
                disabled={isDubbing}
                style={{ marginTop: "8px" }}
              >
                {isDubbing ? "◎ Dubbing..." : "▶ Dub Video"}
              </button>
              {(isDubbing || dubStatus.message) && (
                <div className="status-card" style={{ marginTop: "8px" }}>
                  <p className="status-card__message">{dubStatus.message}</p>
                  {isDubbing && (
                    <div className="status-card__bar">
                      <div className="status-card__bar-fill" />
                    </div>
                  )}
                </div>
              )}
              {isDubDone && (
                <a href={`${API}/download/dubbed`} download style={{ textDecoration: "none" }}>
                  <div className="dl-btn dl-btn--video" style={{ marginTop: "8px" }}>
                    <span>↓</span> Dubbed Video (final.mp4)
                  </div>
                </a>
              )}
            </div>
          )}

          {/* Transcript toggle */}
          {isDone && transcript && (
            <button
              className="btn-ghost"
              onClick={() => setShowTranscript((s) => !s)}
            >
              {showTranscript ? "▲ Hide" : "▼ Show"} Transcript ·{" "}
              {transcript.segments?.length} segs
            </button>
          )}

          {showTranscript && transcript && (
            <div className="transcript-panel">
              {transcript.segments?.map((seg, i) => (
                <div key={i} className="transcript-seg">
                  <span className="transcript-seg__time">
                    {String(Math.floor(seg.start / 60)).padStart(2, "0")}:
                    {String(Math.floor(seg.start % 60)).padStart(2, "0")}
                  </span>
                  <p className="transcript-seg__text">{seg.text}</p>
                </div>
              ))}
            </div>
          )}
        </aside>

        {/* ── Chat Panel ── */}
        <section className="chat-panel">
          <div className="chat-header">
            <div>
              <h2 className="chat-header__title">RAG Query Interface</h2>
              <p className="chat-header__sub">
                {isDone
                  ? `// index ready · ${useLocal ? "local embeddings" : "gemini embeddings"}`
                  : "// awaiting transcript"}
              </p>
            </div>
            {isDone && <div className="chat-header__badge">● READY</div>}
          </div>

          <div className="chat-messages">
            {messages.length === 0 && (
              <div className="chat-empty">
                <div className="chat-empty__icon">◎</div>
                <p className="chat-empty__title">No queries yet</p>
                <p className="chat-empty__sub">
                  Process a video first, then ask anything about the content —
                  speakers, topics, timestamps.
                </p>
              </div>
            )}
            {messages.map((m, i) => (
              <Bubble key={i} role={m.role} text={m.text} />
            ))}
            {asking && (
              <div className="typing">
                {[0, 1, 2].map((i) => (
                  <span
                    key={i}
                    className="typing__dot"
                    style={{ animationDelay: `${i * 0.15}s` }}
                  />
                ))}
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          <div className="chat-input-bar">
            <input
              className="input"
              placeholder={
                isDone ? "Query the transcript..." : "Process a video first..."
              }
              value={question}
              disabled={!isDone || asking}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleAsk()}
            />
            <button
              className={`chat-send-btn ${canSend ? "chat-send-btn--active" : "chat-send-btn--inactive"}`}
              onClick={handleAsk}
              disabled={!canSend}
            >
              {asking ? "..." : "→ Send"}
            </button>
          </div>
        </section>
      </main>
    </div>
  );
}
