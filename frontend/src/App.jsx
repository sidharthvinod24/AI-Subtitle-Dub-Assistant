import { useState, useEffect, useRef } from "react";

const API = "http://localhost:8000";

const STYLES = ["aesthetic", "youtube", "netflix", "anime"];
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

function useStatus(active) {
  const [status, setStatus] = useState({ status: "idle", message: "", base_name: null });
  useEffect(() => {
    if (!active) return;
    const id = setInterval(async () => {
      try {
        const res = await fetch(`${API}/status`);
        const data = await res.json();
        setStatus(data);
        if (["done", "error"].includes(data.status)) clearInterval(id);
      } catch {}
    }, 1500);
    return () => clearInterval(id);
  }, [active]);
  return status;
}

function StatusBadge({ status }) {
  const map = {
    idle:         { color: "#555", label: "Idle" },
    downloading:  { color: "#f0a500", label: "Downloading" },
    transcribing: { color: "#4f9cf9", label: "Transcribing" },
    burning:      { color: "#b97aff", label: "Burning subtitles" },
    done:         { color: "#3ecf8e", label: "Done" },
    error:        { color: "#f56565", label: "Error" },
  };
  const s = map[status] || map.idle;
  return (
    <span style={{
      display: "inline-flex", alignItems: "center", gap: 6,
      padding: "3px 10px", borderRadius: 20,
      background: s.color + "22", color: s.color,
      fontSize: 12, fontWeight: 600, letterSpacing: "0.05em",
      border: `1px solid ${s.color}44`
    }}>
      <span style={{
        width: 7, height: 7, borderRadius: "50%", background: s.color,
        animation: ["downloading","transcribing","burning"].includes(status) ? "pulse 1.2s infinite" : "none"
      }} />
      {s.label}
    </span>
  );
}

function Bubble({ role, text }) {
  const isUser = role === "user";
  return (
    <div style={{
      display: "flex", justifyContent: isUser ? "flex-end" : "flex-start",
      marginBottom: 12
    }}>
      <div style={{
        maxWidth: "78%", padding: "10px 14px",
        borderRadius: isUser ? "18px 18px 4px 18px" : "18px 18px 18px 4px",
        background: isUser ? "#4f9cf9" : "#1e1e2e",
        color: "#e8e8f0", fontSize: 14, lineHeight: 1.6,
        border: isUser ? "none" : "1px solid #2e2e42",
        whiteSpace: "pre-wrap"
      }}>
        {text}
      </div>
    </div>
  );
}

export default function App() {
  const [mode, setMode] = useState("youtube");
  const [url, setUrl] = useState("");
  const [file, setFile] = useState(null);
  const [style, setStyle] = useState("aesthetic");
  const [language, setLanguage] = useState("en");
  const [polling, setPolling] = useState(false);
  const statusData = useStatus(polling);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [transcript, setTranscript] = useState(null);
  const [showTranscript, setShowTranscript] = useState(false);
  const chatEndRef = useRef(null);

  useEffect(() => {
  fetch(`${API}/restore`)
    .then(r => r.json())
    .then(data => {
      if (data.restored) {
        // Trigger a status fetch to update the UI
        fetch(`${API}/status`)
          .then(r => r.json())
          .then(s => {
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
      setTranscript(null);        // clear old transcript
      setShowTranscript(false);   // collapse transcript panel
      fetchTranscript();          // fetch new one
    }
    if (statusData.status === "error") setPolling(false);
  }, [statusData.status, statusData.base_name]);  // depend on both

  async function fetchTranscript() {
    try {
      const res = await fetch(`${API}/transcript`);
      if (res.ok) setTranscript(await res.json());
    } catch {}
  }

  async function handleProcess() {
    setMessages([]);
    setTranscript(null);
    setPolling(true);
    if (mode === "youtube") {
      await fetch(`${API}/process/youtube`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, style, desired_language: language }),
      });
    } else {
      const form = new FormData();
      form.append("file", file);
      form.append("style", style);
      form.append("desired_language", language);
      await fetch(`${API}/process/local`, { method: "POST", body: form });
    }
  }

  async function handleAsk() {
    if (!question.trim() || asking) return;
    const q = question.trim();
    setQuestion("");
    setMessages(m => [...m, { role: "user", text: q }]);
    setAsking(true);
    try {
      const res = await fetch(`${API}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }),
      });
      const data = await res.json();
      setMessages(m => [...m, { role: "assistant", text: data.answer || data.detail }]);
    } catch {
      setMessages(m => [...m, { role: "assistant", text: "Error connecting to server." }]);
    }
    setAsking(false);
  }

  const isDone = statusData.status === "done";
  const isProcessing = ["downloading", "transcribing", "burning"].includes(statusData.status);

  return (
    <div style={{
      height: "100vh",
      overflow: "hidden",
      background: "#0d0d1a",
      fontFamily: "'DM Sans', sans-serif",
      color: "#e8e8f0",
      display: "flex",
      flexDirection: "column"
    }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=Syne:wght@700;800&display=swap');
        * { box-sizing: border-box; margin: 0; padding: 0; }
        html, body, #root { height: 100%; overflow: hidden; }
        @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.3} }
        @keyframes fadeIn { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:translateY(0)} }
        input, select, button, textarea { font-family: inherit; }
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: #0d0d1a; }
        ::-webkit-scrollbar-thumb { background: #2e2e42; border-radius: 3px; }
        .btn { cursor: pointer; border: none; border-radius: 10px; font-weight: 600;
               transition: all 0.2s; padding: 10px 20px; font-size: 14px; }
        .btn:hover:not(:disabled) { transform: translateY(-1px); }
        .btn:disabled { opacity: 0.5; cursor: not-allowed; }
        .input { background: #1a1a2e; border: 1px solid #2e2e42; border-radius: 10px;
                 color: #e8e8f0; padding: 10px 14px; font-size: 14px; width: 100%;
                 outline: none; transition: border 0.2s; }
        .input:focus { border-color: #4f9cf9; }
        .select { background: #1a1a2e; border: 1px solid #2e2e42; border-radius: 10px;
                  color: #e8e8f0; padding: 10px 14px; font-size: 14px;
                  outline: none; cursor: pointer; }
        .card { background: #13131f; border: 1px solid #1e1e2e; border-radius: 16px; padding: 24px; }
        .tag { display: inline-block; padding: 2px 8px; border-radius: 6px;
               font-size: 11px; font-weight: 600; letter-spacing: 0.05em; }
      `}</style>

      {/* Header */}
      <header style={{
        padding: "20px 40px",
        borderBottom: "1px solid #1e1e2e",
        display: "flex", alignItems: "center", justifyContent: "space-between",
        flexShrink: 0
      }}>
        <div>
          <h1 style={{ fontFamily: "'Syne', sans-serif", fontSize: 22, fontWeight: 800, letterSpacing: "-0.02em" }}>
            <span style={{ color: "#4f9cf9" }}>AI</span> Subtitle Assistant
          </h1>
          <p style={{ fontSize: 12, color: "#666", marginTop: 2 }}>Transcribe · Translate · Query</p>
        </div>
        <StatusBadge status={statusData.status} />
      </header>

      {/* Main grid */}
      <main style={{
        flex: 1,
        display: "grid",
        gridTemplateColumns: "380px 1fr",
        overflow: "hidden",
        minHeight: 0
      }}>

        {/* Left panel */}
        <aside style={{
          borderRight: "1px solid #1e1e2e",
          padding: 24,
          overflowY: "auto",
          display: "flex",
          flexDirection: "column",
          gap: 20
        }}>
          <div style={{ display: "flex", background: "#1a1a2e", borderRadius: 10, padding: 4 }}>
            {["youtube", "local"].map(m => (
              <button key={m} className="btn" onClick={() => setMode(m)} style={{
                flex: 1, background: mode === m ? "#4f9cf9" : "transparent",
                color: mode === m ? "#fff" : "#666", borderRadius: 8, padding: "8px 0", fontSize: 13
              }}>
                {m === "youtube" ? "YouTube URL" : "Local File"}
              </button>
            ))}
          </div>

          <div className="card" style={{ padding: 16, display: "flex", flexDirection: "column", gap: 12 }}>
            {mode === "youtube" ? (
              <input className="input" placeholder="https://youtube.com/watch?v=..."
                value={url} onChange={e => setUrl(e.target.value)} />
            ) : (
              <label style={{
                display: "flex", flexDirection: "column", alignItems: "center", gap: 8,
                padding: "20px", border: "2px dashed #2e2e42", borderRadius: 10, cursor: "pointer"
              }}>
                <span style={{ fontSize: 28 }}>📁</span>
                <span style={{ fontSize: 13, color: "#666" }}>
                  {file ? file.name : "Click to select video file"}
                </span>
                <input type="file" accept="video/*" style={{ display: "none" }}
                  onChange={e => setFile(e.target.files[0])} />
              </label>
            )}

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
              <div>
                <label style={{ fontSize: 11, color: "#666", display: "block", marginBottom: 5 }}>STYLE</label>
                <select className="select input" value={style} onChange={e => setStyle(e.target.value)}>
                  {STYLES.map(s => <option key={s} value={s}>{s}</option>)}
                </select>
              </div>
              <div>
                <label style={{ fontSize: 11, color: "#666", display: "block", marginBottom: 5 }}>OUTPUT LANG</label>
                <select className="select input" value={language} onChange={e => setLanguage(e.target.value)}>
                  {LANGUAGES.map(l => <option key={l.code} value={l.code}>{l.label}</option>)}
                </select>
              </div>
            </div>

            <button className="btn" onClick={handleProcess}
              disabled={isProcessing || (mode === "youtube" ? !url : !file)}
              style={{ background: "#4f9cf9", color: "#fff", width: "100%", padding: "12px" }}>
              {isProcessing ? "Processing..." : "Process Video"}
            </button>
          </div>

          {(isProcessing || statusData.message) && (
            <div className="card" style={{ padding: 14, animation: "fadeIn 0.3s ease" }}>
              <p style={{ fontSize: 13, color: "#aaa" }}>{statusData.message}</p>
              {isProcessing && (
                <div style={{ marginTop: 10, height: 3, background: "#1e1e2e", borderRadius: 3, overflow: "hidden" }}>
                  <div style={{ height: "100%", background: "#4f9cf9", borderRadius: 3, width: "40%" }} />
                </div>
              )}
            </div>
          )}

          {isDone && (
            <div className="card" style={{ padding: 16, display: "flex", flexDirection: "column", gap: 10, animation: "fadeIn 0.4s ease" }}>
              <p style={{ fontSize: 12, color: "#666", fontWeight: 600, letterSpacing: "0.05em" }}>DOWNLOADS</p>
              <a href={`${API}/download/video`} download>
                <button className="btn" style={{ background: "#3ecf8e22", color: "#3ecf8e", border: "1px solid #3ecf8e44", width: "100%" }}>
                  Download Subtitled Video
                </button>
              </a>
              <a href={`${API}/download/srt`} download>
                <button className="btn" style={{ background: "#b97aff22", color: "#b97aff", border: "1px solid #b97aff44", width: "100%" }}>
                  Download SRT File
                </button>
              </a>
            </div>
          )}

          {isDone && transcript && (
            <button className="btn" onClick={() => setShowTranscript(s => !s)}
              style={{ background: "#1e1e2e", color: "#aaa", border: "1px solid #2e2e42" }}>
              {showTranscript ? "Hide" : "Show"} Transcript ({transcript.segments?.length} segments)
            </button>
          )}

          {showTranscript && transcript && (
            <div className="card" style={{ padding: 14, maxHeight: 300, overflowY: "auto" }}>
              {transcript.segments?.map((seg, i) => (
                <div key={i} style={{ marginBottom: 10, paddingBottom: 10, borderBottom: "1px solid #1e1e2e" }}>
                  <span className="tag" style={{ background: "#4f9cf922", color: "#4f9cf9", marginBottom: 4, display: "inline-block" }}>
                    {Math.floor(seg.start / 60)}:{String(Math.floor(seg.start % 60)).padStart(2, "0")}
                  </span>
                  <p style={{ fontSize: 13, color: "#ccc", lineHeight: 1.5 }}>{seg.text}</p>
                </div>
              ))}
            </div>
          )}
        </aside>

        {/* Right panel — fully contained, no overflow */}
        <section style={{
          display: "flex",
          flexDirection: "column",
          overflow: "hidden",
          minHeight: 0
        }}>
          <div style={{ padding: "16px 24px", borderBottom: "1px solid #1e1e2e", flexShrink: 0 }}>
            <h2 style={{ fontSize: 14, fontWeight: 600, color: "#aaa" }}>Ask about the video</h2>
            <p style={{ fontSize: 12, color: "#555", marginTop: 2 }}>
              {isDone ? "RAG index ready — ask anything about the content." : "Process a video first to enable Q&A."}
            </p>
          </div>

          {/* Messages — only this div scrolls */}
          <div style={{ flex: 1, overflowY: "auto", padding: "20px 24px", minHeight: 0 }}>
            {messages.length === 0 && (
              <div style={{ textAlign: "center", marginTop: 60, color: "#333" }}>
                <p style={{ fontSize: 48, marginBottom: 16 }}>🎬</p>
                <p style={{ fontSize: 14 }}>No conversation yet.</p>
                <p style={{ fontSize: 12, marginTop: 6 }}>Process a video and start asking questions.</p>
              </div>
            )}
            {messages.map((m, i) => <Bubble key={i} role={m.role} text={m.text} />)}
            {asking && (
              <div style={{ display: "flex", gap: 6, padding: "10px 14px" }}>
                {[0, 1, 2].map(i => (
                  <span key={i} style={{
                    width: 8, height: 8, borderRadius: "50%", background: "#4f9cf9",
                    animation: `pulse 1.2s ${i * 0.2}s infinite`
                  }} />
                ))}
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          {/* Input bar — always at bottom */}
          <div style={{
            padding: "16px 24px",
            borderTop: "1px solid #1e1e2e",
            display: "flex", gap: 10,
            flexShrink: 0
          }}>
            <input className="input"
              placeholder={isDone ? "Ask something about the video..." : "Process a video first..."}
              value={question}
              disabled={!isDone || asking}
              onChange={e => setQuestion(e.target.value)}
              onKeyDown={e => e.key === "Enter" && handleAsk()}
            />
            <button className="btn" onClick={handleAsk}
              disabled={!isDone || asking || !question.trim()}
              style={{ background: "#4f9cf9", color: "#fff", minWidth: 80 }}>
              {asking ? "..." : "Ask"}
            </button>
          </div>
        </section>
      </main>
    </div>
  );
}