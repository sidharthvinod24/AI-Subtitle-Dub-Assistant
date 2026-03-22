import { useState, useEffect, useRef } from "react";
import "./App.css";

const API = "http://localhost:8000";

// ── Eval helpers ──────────────────────────────────────────────────────────────

function ScoreBadge({ score }) {
  if (score == null)
    return <span className="score-badge score-badge--na">N/A</span>;
  const cls = score >= 4 ? "high" : score >= 3 ? "mid" : "low";
  return (
    <span className={`score-badge score-badge--${cls}`}>
      {score.toFixed(1)}
    </span>
  );
}

function MetricBar({ label, value }) {
  const pct = value != null ? (value / 5) * 100 : 0;
  const cls = value >= 4 ? "high" : value >= 3 ? "mid" : "low";
  return (
    <div className="metric-bar">
      <div className="metric-bar__header">
        <span className="metric-bar__label">{label}</span>
        <ScoreBadge score={value} />
      </div>
      <div className="metric-bar__track">
        <div
          className={`metric-bar__fill metric-bar__fill--${cls}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

function TypeTag({ type }) {
  const map = { factual: "fact", inferential: "infer", adversarial: "adv" };
  return (
    <span className={`type-tag type-tag--${type}`}>{map[type] || type}</span>
  );
}

function QuestionCard({ item, index }) {
  const [open, setOpen] = useState(false);
  const scores = item.scores || {};
  return (
    <div className="q-card">
      <div className="q-card__header" onClick={() => setOpen((o) => !o)}>
        <div className="q-card__meta">
          <span className="q-card__num">#{index + 1}</span>
          <TypeTag type={item.type} />
        </div>
        <p className="q-card__question">{item.question}</p>
        <div className="q-card__scores">
          {Object.entries(scores).map(([k, v]) => (
            <ScoreBadge key={k} score={v?.score} />
          ))}
        </div>
        <span className="q-card__chevron">{open ? "\u25b2" : "\u25bc"}</span>
      </div>
      {open && (
        <div className="q-card__body">
          <div className="q-card__answer">
            <span className="q-card__answer-label">Answer</span>
            <p>{item.answer}</p>
          </div>
          <div className="q-card__judge">
            {Object.entries(scores).map(([k, v]) => (
              <div key={k} className="q-card__judge-row">
                <div className="q-card__judge-header">
                  <span className="q-card__judge-name">
                    {k.replace(/_/g, " ")}
                  </span>
                  <ScoreBadge score={v?.score} />
                </div>
                {v?.reason && (
                  <p className="q-card__judge-reason">{v.reason}</p>
                )}
              </div>
            ))}
          </div>
          {item.chunks_retrieved?.length > 0 && (
            <div className="q-card__chunks">
              <span className="q-card__answer-label">Retrieved chunks</span>
              {item.chunks_retrieved.map((c, i) => (
                <div key={i} className="q-card__chunk">
                  <span className="q-card__chunk-ts">
                    {String(Math.floor(c.start / 60)).padStart(2, "0")}:
                    {String(Math.floor(c.start % 60)).padStart(2, "0")}
                    {" \u2192 "}
                    {String(Math.floor(c.end / 60)).padStart(2, "0")}:
                    {String(Math.floor(c.end % 60)).padStart(2, "0")}
                  </span>
                  <p className="q-card__chunk-text">{c.text}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ── Subtitle eval component ───────────────────────────────────────────────────

function SubEvalSection({ data }) {
  if (!data) return null;
  const meta = data.metadata || {};
  const notes = data.notes || [];
  const hasMeta = !meta.error;

  const fmtDuration = (sec) => {
    if (sec == null || Number.isNaN(Number(sec))) return "N/A";
    const total = Math.round(Number(sec));
    const m = Math.floor(total / 60);
    const s = total % 60;
    return `${m}:${String(s).padStart(2, "0")}`;
  };

  return (
    <div className="eval-section">
      <div className="label">Subtitle Evaluation</div>
      <div className="eval-metrics-grid">
        {hasMeta ? (
          <>
            <div className="eval-type-card">
              <div className="eval-type-card__header">
                <span className="type-tag type-tag--factual">Language</span>
              </div>
              <p className="eval-note">
                Detected: {meta.detected_language || "N/A"}
              </p>
              <p className="eval-note">
                Desired: {meta.desired_language || "N/A"}
              </p>
              <p className="eval-note">
                Confidence:{" "}
                {meta.language_confidence_pct != null
                  ? `${meta.language_confidence_pct}%`
                  : "N/A"}
              </p>
            </div>
            <div className="eval-type-card">
              <div className="eval-type-card__header">
                <span className="type-tag type-tag--inferential">
                  Transcript
                </span>
              </div>
              <p className="eval-note">
                Segments: {meta.segment_count ?? "N/A"}
              </p>
              <p className="eval-note">
                Duration: {fmtDuration(meta.duration_seconds)}
              </p>
              <p className="eval-note">
                Translation applied: {meta.translation_applied ? "Yes" : "No"}
              </p>
            </div>
          </>
        ) : (
          <div className="eval-skipped">
            {meta.error || "Subtitle metadata unavailable"}
          </div>
        )}
      </div>
      {notes?.length > 0 && (
        <div className="eval-notes">
          {notes.map((n, i) => (
            <p key={i} className="eval-note">
              {n}
            </p>
          ))}
        </div>
      )}
    </div>
  );
}

// ── Dub eval component ────────────────────────────────────────────────────────

function DubEvalSection({ data, dubDone }) {
  if (!dubDone) {
    return (
      <div className="eval-section">
        <div className="label">Dubbing Evaluation</div>
        <div className="chat-empty" style={{ marginTop: "12px", gap: "8px" }}>
          <div
            className="chat-empty__icon"
            style={{ width: "40px", height: "40px", fontSize: "18px" }}
          >
            D
          </div>
          <p className="chat-empty__title" style={{ fontSize: "12px" }}>
            Run dubbing first
          </p>
          <p className="chat-empty__sub" style={{ fontSize: "11px" }}>
            Dub a video to see timing and DNSMOS naturalness metrics.
          </p>
        </div>
      </div>
    );
  }
  if (!data)
    return (
      <div className="eval-section">
        <div className="label">Dubbing Evaluation</div>
        <div className="eval-skipped">Evaluation running...</div>
      </div>
    );

  const { timing, naturalness } = data;
  return (
    <div className="eval-section">
      <div className="label">Dubbing Evaluation</div>
      <div
        className="eval-type-grid"
        style={{ gridTemplateColumns: "1fr 1fr" }}
      >
        {/* Timing card */}
        <div className="eval-type-card">
          <div className="eval-type-card__header">
            <span className="type-tag type-tag--factual">Timing</span>
            {timing?.total_segments && (
              <span className="eval-type-card__count">
                {timing.total_segments} segs
              </span>
            )}
          </div>
          {timing?.error ? (
            <div className="eval-skipped">{timing.error}</div>
          ) : timing ? (
            <>
              <MetricBar
                label="Fitted naturally"
                value={timing.fitted_pct / 20}
              />
              <MetricBar
                label="Light compression"
                value={timing.compressed_pct / 20}
              />
              <MetricBar
                label="Over-compressed"
                value={(100 - timing.over_compressed_pct) / 20}
              />
              <p className="eval-note" style={{ marginTop: "4px" }}>
                {timing.interpretation}
              </p>
            </>
          ) : null}
        </div>
        {/* Naturalness card */}
        <div className="eval-type-card">
          <div className="eval-type-card__header">
            <span className="type-tag type-tag--inferential">DNSMOS</span>
          </div>
          {naturalness?.error ? (
            <div className="eval-skipped">{naturalness.error}</div>
          ) : naturalness?.ovrl_mos != null ? (
            <>
              <MetricBar label="Overall MOS" value={naturalness.ovrl_mos} />
              <MetricBar label="Speech quality" value={naturalness.sig_mos} />
              <MetricBar label="Background noise" value={naturalness.bak_mos} />
              <p className="eval-note" style={{ marginTop: "4px" }}>
                {naturalness.interpretation}
              </p>
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
}

function EvalPanel({ isDone, dubDone, videoName }) {
  const [evalData, setEvalData] = useState(null);
  const [subEvalData, setSubEvalData] = useState(null);
  const [dubEvalData, setDubEvalData] = useState(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);
  const [nFactual, setNFactual] = useState(4);
  const [nInferential, setNInferential] = useState(3);
  const [nAdversarial, setNAdversarial] = useState(3);

  // Restore cached results on mount
  useEffect(() => {
    fetch(`${API}/evaluate/rag`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setEvalData(d);
      })
      .catch(() => {});
    fetch(`${API}/evaluate/subtitle`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setSubEvalData(d);
      })
      .catch(() => {});
    fetch(`${API}/evaluate/dub`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setDubEvalData(d);
      })
      .catch(() => {});
  }, []);

  // Poll for subtitle eval while processing, dub eval while dubbing
  useEffect(() => {
    if (!isDone) return;
    fetch(`${API}/evaluate/subtitle`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setSubEvalData(d);
      })
      .catch(() => {});
  }, [isDone]);

  async function runEval() {
    setRunning(true);
    setError(null);
    try {
      const res = await fetch(`${API}/evaluate/rag`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          n_factual: nFactual,
          n_inferential: nInferential,
          n_adversarial: nAdversarial,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Evaluation failed");
      setEvalData(data);
    } catch (e) {
      setError(e.message);
    }
    setRunning(false);
  }

  const summary = evalData?.summary;
  const overall = summary?.overall;
  const byType = summary?.by_type || {};
  const questions = evalData?.questions || [];
  const prettyVideoName = videoName
    ? videoName.replace(/_/g, " ").replace(/\.[^/.]+$/, "")
    : "No video selected";

  return (
    <section className="eval-panel">
      <div className="eval-header">
        <div>
          <h2 className="chat-header__title">
            Evaluation Dashboard - {prettyVideoName}
          </h2>
        </div>
        {summary && (
          <div className="chat-header__badge">
            {summary.total_questions} questions
          </div>
        )}
      </div>
      <div className="eval-body">
        <div className="eval-controls">
          <div className="eval-controls__counts">
            {[
              { label: "Factual", val: nFactual, set: setNFactual },
              { label: "Inferential", val: nInferential, set: setNInferential },
              { label: "Adversarial", val: nAdversarial, set: setNAdversarial },
            ].map(({ label, val, set }) => (
              <div key={label} className="eval-count">
                <span className="eval-count__label">{label}</span>
                <div className="eval-count__btns">
                  <button onClick={() => set((v) => Math.max(1, v - 1))}>
                    -
                  </button>
                  <span>{val}</span>
                  <button onClick={() => set((v) => Math.min(8, v + 1))}>
                    +
                  </button>
                </div>
              </div>
            ))}
          </div>
          <button
            className="btn-primary"
            onClick={runEval}
            disabled={!isDone || running}
            style={{ width: "auto", padding: "10px 24px" }}
          >
            {running ? "\u25ce Running..." : "\u25b6 Run Evaluation"}
          </button>
        </div>
        {error && <div className="eval-error">{error}</div>}
        {running && (
          <div className="status-card">
            <p className="status-card__message">
              Generating questions and scoring via Groq... ~30\u201360s
            </p>
            <div className="status-card__bar">
              <div className="status-card__bar-fill" />
            </div>
          </div>
        )}
        <SubEvalSection data={subEvalData} />
        <DubEvalSection data={dubEvalData} dubDone={dubDone} />
        {overall && (
          <div className="eval-section">
            <div className="label">Overall scores — RAG</div>
            <div className="eval-metrics-grid">
              <MetricBar
                label="Context Precision"
                value={overall.avg_context_precision}
              />
              <MetricBar
                label="Faithfulness"
                value={overall.avg_faithfulness}
              />
              <MetricBar
                label="Answer Relevance"
                value={overall.avg_answer_relevance}
              />
            </div>
          </div>
        )}
        {Object.keys(byType).length > 0 && (
          <div className="eval-section">
            <div className="label">Scores by question type</div>
            <div className="eval-type-grid">
              {Object.entries(byType).map(([type, stats]) => (
                <div key={type} className="eval-type-card">
                  <div className="eval-type-card__header">
                    <TypeTag type={type} />
                    <span className="eval-type-card__count">
                      {stats.count} questions
                    </span>
                  </div>
                  {stats.avg_context_precision != null && (
                    <MetricBar
                      label="Context Precision"
                      value={stats.avg_context_precision}
                    />
                  )}
                  {stats.avg_faithfulness != null && (
                    <MetricBar
                      label="Faithfulness"
                      value={stats.avg_faithfulness}
                    />
                  )}
                  {stats.avg_answer_relevance != null && (
                    <MetricBar
                      label="Answer Relevance"
                      value={stats.avg_answer_relevance}
                    />
                  )}
                  {stats.avg_adversarial_refusal != null && (
                    <MetricBar
                      label="Adversarial Refusal"
                      value={stats.avg_adversarial_refusal}
                    />
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
        {questions.length > 0 && (
          <div className="eval-section">
            <div className="label">Question detail</div>
            <div className="eval-questions">
              {questions.map((q, i) => (
                <QuestionCard key={i} item={q} index={i} />
              ))}
            </div>
          </div>
        )}
        {!evalData && !running && (
          <div className="chat-empty" style={{ marginTop: "60px" }}>
            <div className="chat-empty__icon">E</div>
            <p className="chat-empty__title">No evaluation yet</p>
            <p className="chat-empty__sub">
              Process a video first, then run an evaluation to score RAG quality
              across faithfulness, precision, and relevance.
            </p>
          </div>
        )}
      </div>
    </section>
  );
}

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

// edge-tts voices (cloud)
const DUB_LANGUAGES = [
  { label: "Chinese", voice: "zh-CN-XiaoxiaoNeural" },
  { label: "Spanish", voice: "es-ES-AlvaroNeural" },
  { label: "French", voice: "fr-FR-DeniseNeural" },
  { label: "German", voice: "de-DE-KatjaNeural" },
  { label: "Japanese", voice: "ja-JP-NanamiNeural" },
  { label: "Korean", voice: "ko-KR-SunHiNeural" },
  { label: "Arabic", voice: "ar-EG-SalmaNeural" },
  { label: "English", voice: "en-US-JennyNeural" },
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
  const [activeTab, setActiveTab] = useState("chat"); // "chat" | "eval"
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
      body: JSON.stringify({
        target_language: dubLang.label,
        voice: dubLang.voice,
      }),
    });
    dubPollRef.current = setInterval(async () => {
      try {
        const res = await fetch(`${API}/dub/status`);
        const data = await res.json();
        setDubStatus(data);
        if (data.status === "done" || data.status === "error")
          clearInterval(dubPollRef.current);
      } catch {
        /* ignore */
      }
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
      <div className="noise" />
      <div className="grid-bg" />
      <div className="glow-orb glow-orb--tl" />
      <div className="glow-orb glow-orb--br" />

      <header className="app-header">
        <div style={{ display: "flex", alignItems: "baseline" }}>
          <h1 className="app-header__logo">
            Sub<span>sync</span>
          </h1>
          <span className="app-header__tagline">AI Subtitle Studio</span>
        </div>
        <div className="tab-nav">
          {["chat", "eval"].map((tab) => (
            <button
              key={tab}
              className={`tab-nav__btn ${activeTab === tab ? "tab-nav__btn--active" : "tab-nav__btn--inactive"}`}
              onClick={() => setActiveTab(tab)}
            >
              {tab === "chat" ? "\u25ce Chat" : "Eval"}
            </button>
          ))}
        </div>
        <StatusPill status={statusData.status} />
      </header>

      <main className="app-main">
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

          {/* Subtitle / RAG mode */}
          <div>
            <Label>Subtitle &amp; RAG Mode</Label>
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

          {/* Process button */}
          <button
            className="btn-primary"
            onClick={handleProcess}
            disabled={
              isProcessing || (mode === "youtube" ? !url.trim() : !file)
            }
          >
            {isProcessing ? "◎ Processing..." : "▶ Process Video"}
          </button>

          {/* Subtitle pipeline status */}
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

          {/* ── Dub Section ── */}
          {isDone && (
            <div className="dub-section">
              <Label>Dub Video</Label>

              {/* Voice selector */}
              <div>
                <Label>Voice</Label>
                <select
                  className="select"
                  value={dubLang.voice}
                  onChange={(e) =>
                    setDubLang(
                      DUB_LANGUAGES.find((l) => l.voice === e.target.value),
                    )
                  }
                  disabled={isDubbing}
                >
                  {DUB_LANGUAGES.map((l) => (
                    <option key={l.voice} value={l.voice}>
                      {l.label}
                    </option>
                  ))}
                </select>
              </div>

              <button
                className="btn-primary"
                onClick={handleDub}
                disabled={isDubbing}
              >
                {isDubbing ? "◎ Dubbing..." : "▶ Dub Video"}
              </button>

              {(isDubbing || dubStatus.message) && (
                <div className="status-card">
                  <p className="status-card__message">{dubStatus.message}</p>
                  {isDubbing && (
                    <div className="status-card__bar">
                      <div className="status-card__bar-fill" />
                    </div>
                  )}
                </div>
              )}

              {isDubDone && (
                <a
                  href={`${API}/download/dubbed`}
                  download
                  style={{ textDecoration: "none" }}
                >
                  <div className="dl-btn dl-btn--video">
                    <span>↓</span> Dubbed Video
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

        {/* ── Right panel — swaps on tab ── */}
        {activeTab === "eval" ? (
          <EvalPanel
            isDone={isDone}
            dubDone={isDubDone}
            videoName={statusData.base_name}
          />
        ) : (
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
                  isDone
                    ? "Query the transcript..."
                    : "Process a video first..."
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
        )}
      </main>
    </div>
  );
}
