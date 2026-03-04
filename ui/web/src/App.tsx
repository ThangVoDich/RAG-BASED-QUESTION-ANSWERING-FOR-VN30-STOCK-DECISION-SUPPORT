import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { postSSE } from "./lib/ssePost";
import type { SSEEvent } from "./lib/ssePost";
import type { Components } from "react-markdown";
import React from "react";

type Mode = "auto" | "news" | "bctc" | "price" | "general";
type Role = "user" | "assistant";

type SourceItem = {
  title?: string;
  url?: string;
  source?: string;
  published_at?: string;
  date?: string;
  symbol?: string;
};
type LineChartPoint = { date: string; close: number };
type LineChartPayload = {
  type?: "line";
  title?: string;
  data: LineChartPoint[];
};

function LineChart({ chart }: { chart: any }) {
  const data = chart?.data ?? [];
  if (!data.length) return null;

  const width = 860;
  const height = 240;
  const padL = 46;
  const padR = 18;
  const padT = 14;
  const padB = 34;

  const closes = data.map((d: any) => Number(d.close)).filter((v: number) => Number.isFinite(v));
  if (!closes.length) return null;

  const minY = Math.min(...closes);
  const maxY = Math.max(...closes);
  const rangeY = maxY - minY || 1;

  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const x = (i: number) => padL + (i * innerW) / Math.max(1, data.length - 1);
  const y = (v: number) => padT + (1 - (v - minY) / rangeY) * innerH;

  const pathD = data
    .map((d: any, i: number) => `${i === 0 ? "M" : "L"} ${x(i).toFixed(2)} ${y(Number(d.close)).toFixed(2)}`)
    .join(" ");

  const start = data[0]?.date ?? "";
  const end = data[data.length - 1]?.date ?? "";

  // ===== Tooltip state =====
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [mousePt, setMousePt] = useState<{ x: number; y: number } | null>(null);
  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const svg = e.currentTarget;
    const rect = svg.getBoundingClientRect();

    // map screen -> viewBox coords
    const sx = ((e.clientX - rect.left) / rect.width) * width;
    const sy = ((e.clientY - rect.top) / rect.height) * height;

    // clamp to plot area
    const cx = Math.min(Math.max(sx, padL), width - padR);

    // nearest index by x
    const t = (cx - padL) / innerW; // 0..1
    const idx = Math.round(t * (data.length - 1));

    setHoverIdx(Math.min(Math.max(idx, 0), data.length - 1));
    setMousePt({ x: sx, y: sy });
  };

  const onLeave = () => {
    setHoverIdx(null);
    setMousePt(null);
  };

  const grid = [0, 1, 2, 3, 4].map((k) => {
    const yy = padT + (k * innerH) / 4;
    return <line key={k} x1={padL} x2={width - padR} y1={yy} y2={yy} stroke="rgba(255,255,255,0.10)" />;
  });

  const hi = hoverIdx !== null ? data[hoverIdx] : null;
  const hiX = hoverIdx !== null ? x(hoverIdx) : null;
  const hiY = hoverIdx !== null ? y(Number(hi?.close)) : null;

  // tooltip position (avoid overflow)
  const tipW = 150;
  const tipH = 52;
  let tipX = hiX ?? 0;
  let tipY = hiY ?? 0;
  if (tipX + tipW > width - padR) tipX = (hiX ?? 0) - tipW - 10;
  else tipX = (hiX ?? 0) + 10;
  tipY = Math.max(padT + 6, (hiY ?? 0) - tipH - 10);

  return (
    <div style={{ marginTop: 10, marginBottom: 12 }}>
      {chart.title ? <div style={{ fontWeight: 700, marginBottom: 8 }}>{chart.title}</div> : null}

      <div
        style={{
          border: "1px solid rgba(255,255,255,0.10)",
          borderRadius: 14,
          padding: 10,
          background: "rgba(255,255,255,0.02)",
        }}
      >
        <svg
          viewBox={`0 0 ${width} ${height}`}
          style={{ width: "100%", height: 260, display: "block" }}
          onMouseMove={onMove}
          onMouseLeave={onLeave}
        >
          {grid}

          {/* y labels */}
          <text x={8} y={padT + 10} fill="rgba(255,255,255,0.65)" fontSize="12">
            {maxY.toFixed(2)}
          </text>
          <text x={8} y={padT + innerH + 10} fill="rgba(255,255,255,0.65)" fontSize="12">
            {minY.toFixed(2)}
          </text>

          {/* axes */}
          <line x1={padL} x2={padL} y1={padT} y2={padT + innerH} stroke="rgba(255,255,255,0.18)" />
          <line
            x1={padL}
            x2={width - padR}
            y1={padT + innerH}
            y2={padT + innerH}
            stroke="rgba(255,255,255,0.18)"
          />

          {/* line */}
          <path d={pathD} fill="none" stroke="rgba(120,140,255,0.95)" strokeWidth="2.5" />

          {/* x labels */}
          <text x={padL} y={height - 10} fill="rgba(255,255,255,0.65)" fontSize="12">
            {start}
          </text>
          <text x={width - padR - 90} y={height - 10} fill="rgba(255,255,255,0.65)" fontSize="12">
            {end}
          </text>

          {/* ===== hover highlight ===== */}
          {hoverIdx !== null && hiX !== null && hiY !== null ? (
            <>
              {/* vertical guide */}
              <line
                x1={hiX}
                x2={hiX}
                y1={padT}
                y2={padT + innerH}
                stroke="rgba(255,255,255,0.14)"
                strokeDasharray="4 4"
              />
              {/* point */}
              <circle cx={hiX} cy={hiY} r={4.5} fill="rgba(120,140,255,1)" />
              <circle cx={hiX} cy={hiY} r={9} fill="rgba(120,140,255,0.18)" />

              {/* tooltip box */}
              <g>
                <rect
                  x={tipX}
                  y={tipY}
                  width={tipW}
                  height={tipH}
                  rx={10}
                  fill="rgba(15,18,30,0.92)"
                  stroke="rgba(255,255,255,0.14)"
                />
                <text x={tipX + 10} y={tipY + 20} fill="rgba(255,255,255,0.90)" fontSize="12">
                  {hi?.date ?? ""}
                </text>
                <text x={tipX + 10} y={tipY + 40} fill="rgba(255,255,255,0.72)" fontSize="12">
                  Close: {Number(hi?.close).toFixed(2)}
                </text>
              </g>
            </>
          ) : null}
        </svg>
      </div>
    </div>
  );
}

type ChatMsg = {
  id: string;
  role: Role;
  text: string;
  sources?: SourceItem[];
  chart?: LineChartPayload | any | null;
  mode_used?: string;
  stage?: string;
  error?: string;
  created_at?: number;
};

type ChatSession = {
  id: string;
  title: string;
  created_at: number;
  updated_at: number;
  messages: ChatMsg[];
};

type Settings = {
  mode: Mode;
  provider: string;
};

const LS_KEY = "vn30_webui_sessions_v4";
const LS_ACTIVE = "vn30_webui_active_session_v4";

function uid() {
  return Math.random().toString(16).slice(2) + Date.now().toString(16);
}
function now() {
  return Date.now();
}
function safeJsonParse<T>(s: string | null, fallback: T): T {
  try {
    if (!s) return fallback;
    return JSON.parse(s) as T;
  } catch {
    return fallback;
  }
}

// ✅ NO welcome message
function defaultWelcomeMessages(): ChatMsg[] {
  return [];
}

// ===== Stage mapping (pro UX)
function normalizeStage(stage?: string): string {
  return (stage ?? "").trim().toLowerCase();
}

function stageToVN(stage?: string): string {
  const s = normalizeStage(stage);

  if (!s) return "Đang xử lý…";

  // routing
  if (s.includes("routing") || s.includes("route") || s.includes("intent")) {
    return "Đang phân loại câu hỏi và nhận diện mã cổ phiếu…";
  }

  // cache
  if (s.includes("cache_hit")) return "Đã có dữ liệu trong cache — đang chuẩn bị trả lời…";
  if (s.includes("cache_miss")) return "Thiếu dữ liệu — đang chuẩn bị tải/crawl…";
  if (s.includes("cache") || s.includes("check_cache") || s.includes("cache_check")) {
    return "Đang kiểm tra cache dữ liệu…";
  }

  // tools / fetching
  if (
    s.includes("tool") ||
    s.includes("fetch") ||
    s.includes("crawl") ||
    s.includes("download") ||
    s.includes("collect") ||
    s.includes("ensure_")
  ) {
    return "Đang tải/crawl dữ liệu cần thiết…";
  }

  // retrieval / rag
  if (s.includes("retriev") || s.includes("rag") || s.includes("search") || s.includes("rank")) {
    return "Đang truy xuất bằng chứng (evidence) liên quan…";
  }

  // generation
  if (s.includes("generat") || s.includes("compose") || s.includes("answer") || s.includes("summar")) {
    return "Đang tổng hợp câu trả lời…";
  }

  // final/done
  if (s.includes("final") || s.includes("done") || s.includes("complete")) {
    return "Hoàn tất.";
  }

  // error
  if (s.includes("error") || s.includes("fail")) {
    return "Có lỗi xảy ra khi xử lý.";
  }

  return `Đang xử lý: ${stage}`;
}

function stageChips(stage?: string) {
  const s = normalizeStage(stage);
  const steps = ["Routing", "Cache", "Retrieve", "Answer"];
  let doneIdx = -1;

  if (s.includes("routing") || s.includes("route") || s.includes("intent")) doneIdx = 0;
  else if (s.includes("cache")) doneIdx = 1;
  else if (s.includes("retriev") || s.includes("rag") || s.includes("search")) doneIdx = 2;
  else if (s.includes("generat") || s.includes("answer") || s.includes("done") || s.includes("final")) doneIdx = 3;

  return steps.map((name, idx) => ({
    name,
    status: idx <= doneIdx ? "done" : idx === doneIdx + 1 && stage ? "active" : "todo",
  }));
}
const mdComponents: Components = {
  table: ({ children, ...props }) => (
    <div style={{ overflowX: "auto", width: "100%", marginTop: 10 }}>
      <table
        {...props}
        style={{
          width: "100%",
          borderCollapse: "collapse",
          whiteSpace: "normal",
          fontSize: 13,
        }}
      >
        {children}
      </table>
    </div>
  ),
  th: ({ children, ...props }) => (
    <th
      style={{
        textAlign: "left",
        padding: "8px 10px",
        borderBottom: "1px solid rgba(255,255,255,0.18)",
        whiteSpace: "nowrap",
        fontWeight: 700,
      }}
      {...props}
    >
      {children}
    </th>
  ),
  td: ({ children, ...props }) => (
    <td
      style={{
        verticalAlign: "top",
        padding: "8px 10px",
        borderBottom: "1px solid rgba(255,255,255,0.10)",
        whiteSpace: "nowrap",
      }}
      {...props}
    >
      {children}
    </td>
  ),
};
export default function App() {
  // ===== Settings
  const [settings, setSettings] = useState<Settings>({
    mode: "auto",
    provider: "gemini",
  });

  // ===== Sessions
  const [sessions, setSessions] = useState<ChatSession[]>(() => {
    const loaded = safeJsonParse<ChatSession[]>(localStorage.getItem(LS_KEY), []);
    if (!loaded.length) {
      const s: ChatSession = {
        id: uid(),
        title: "New chat",
        created_at: now(),
        updated_at: now(),
        messages: defaultWelcomeMessages(),
      };
      return [s];
    }
    return loaded;
  });

  const [activeSessionId, setActiveSessionId] = useState<string>(() => {
    const stored = localStorage.getItem(LS_ACTIVE);
    if (stored) return stored;
    const loaded = safeJsonParse<ChatSession[]>(localStorage.getItem(LS_KEY), []);
    return loaded.length ? loaded[0].id : "";
  });

  useEffect(() => {
    localStorage.setItem(LS_KEY, JSON.stringify(sessions));
  }, [sessions]);

  useEffect(() => {
    if (activeSessionId) localStorage.setItem(LS_ACTIVE, activeSessionId);
  }, [activeSessionId]);

  const activeSession = useMemo(() => {
    return sessions.find((s) => s.id === activeSessionId) ?? sessions[0];
  }, [sessions, activeSessionId]);

  const messages = activeSession?.messages ?? [];

  // ===== Composer
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  // ===== Quick prompts
  const [prompts, setPrompts] = useState<string[]>([]);
  const [promptsLoading, setPromptsLoading] = useState(false);

  const fallbackPrompts = useMemo(() => {
    const p: Record<Mode, string[]> = {
      auto: [
        "FPT có tin tức nổi bật 7 ngày gần đây không? (kèm nguồn)",
        "Tóm tắt BCTC quý gần nhất của VCB (doanh thu, LNST, biên lợi nhuận).",
        "Xu hướng giá HPG 60 phiên gần nhất và dự báo ngắn hạn (LSTM).",
      ],
      news: [
        "Tóm tắt 5 tin mới nhất về FPT trong 7 ngày qua (kèm nguồn, ngày).",
        "VCB có sự kiện quan trọng nào gần đây? Trích 3 nguồn.",
        "Tin về VIC liên quan dự án/đầu tư gần đây là gì?",
      ],
      bctc: [
        "Tóm tắt KQKD quý gần nhất của HPG: doanh thu, LNST, biên lợi nhuận.",
        "VCB: tình hình nợ vay và dòng tiền HĐKD kỳ gần nhất?",
        "VNM: so sánh tăng trưởng YoY 2 quý gần nhất (nêu số liệu).",
      ],
      price: [
        "FPT: xu hướng 60 phiên gần nhất và dự báo ngắn hạn (LSTM).",
        "STB: biến động 1 tháng, volatility và tín hiệu kỹ thuật.",
        "Top 3 mã VN30 biến động mạnh nhất tuần này (dựa OHLCV).",
      ],
      general: [
        "P/E là gì? Khi nào P/E cao là rủi ro?",
        "RSI và MACD dùng thế nào trong phân tích kỹ thuật?",
        "Sự khác nhau giữa lợi nhuận gộp và lợi nhuận ròng?",
      ],
    };
    return p;
  }, []);

  async function refreshPrompts() {
    setPromptsLoading(true);
    try {
      const res = await fetch(
        `/api/suggest_prompts?mode=${encodeURIComponent(settings.mode)}&provider=${encodeURIComponent(settings.provider)}`
      );
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const list = (data?.prompts ?? data ?? []).filter((x: any) => typeof x === "string");
      setPrompts(list.length ? list.slice(0, 5) : fallbackPrompts[settings.mode]);
    } catch {
      setPrompts(fallbackPrompts[settings.mode]);
    } finally {
      setPromptsLoading(false);
    }
  }

  useEffect(() => {
    refreshPrompts();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings.mode, settings.provider]);

  // ===== Helpers update active session
  function setActiveMessages(updater: (prev: ChatMsg[]) => ChatMsg[]) {
    setSessions((prevSessions) =>
      prevSessions.map((s) => {
        if (s.id !== activeSession.id) return s;
        const nextMsgs = updater(s.messages);
        return { ...s, messages: nextMsgs, updated_at: now() };
      })
    );
  }

  function pushMsg(m: ChatMsg) {
    setActiveMessages((prev) => [...prev, m]);
  }

  function patchLastAssistant(patch: Partial<ChatMsg>) {
    setActiveMessages((prev) => {
      const next = [...prev];
      for (let i = next.length - 1; i >= 0; i--) {
        if (next[i].role === "assistant") {
          next[i] = { ...next[i], ...patch };
          break;
        }
      }
      return next;
    });
  }

  function updateSessionTitleFromFirstUserMessage(text: string) {
    setSessions((prevSessions) =>
      prevSessions.map((s) => {
        if (s.id !== activeSession.id) return s;
        if (s.title !== "New chat") return s;
        const short = text.trim().slice(0, 44);
        return { ...s, title: short || "New chat", updated_at: now() };
      })
    );
  }

  // ===== Actions
  function newChat() {
    if (isStreaming) stop();
    const s: ChatSession = {
      id: uid(),
      title: "New chat",
      created_at: now(),
      updated_at: now(),
      messages: defaultWelcomeMessages(),
    };
    setSessions((prev) => [s, ...prev]);
    setActiveSessionId(s.id);
    setInput("");
  }

  function deleteChat(sessionId: string) {
    if (sessionId === activeSessionId && isStreaming) stop();
    const remaining = sessions.filter((s) => s.id !== sessionId);
    setSessions(remaining);
    if (sessionId === activeSessionId && remaining.length) setActiveSessionId(remaining[0].id);
  }

  async function send(text?: string) {
    const question = (text ?? input).trim();
    if (!question || isStreaming) return;

    if (!text) setInput("");

    pushMsg({ id: uid(), role: "user", text: question, created_at: now() });
    updateSessionTitleFromFirstUserMessage(question);

    // ✅ assistant placeholder: no text, only stage
    pushMsg({ id: uid(), role: "assistant", text: "", stage: "routing", created_at: now() });

    setIsStreaming(true);
    abortRef.current = new AbortController();

    const payload: any = {
      message: question,
      query: question,
      text: question,
      mode: settings.mode,
      llm_provider: settings.provider,
      stream: true,
    };

    try {
      await postSSE(
        "/api/chat_stream",
        payload,
        (ev: SSEEvent) => {
          if (ev.event === "stage") {
            const st = ev.data?.stage ?? ev.data ?? "stage";
            patchLastAssistant({ stage: st });
            return;
          }

          if (ev.event === "result") {
            const answer = ev.data?.answer ?? ev.data?.text ?? "";
            const sources = ev.data?.sources ?? ev.data?.evidence ?? [];
            const mode_used = ev.data?.mode_used ?? ev.data?.mode ?? settings.mode;
            const chart = ev.data?.chart ?? ev.data?.trace?.chart;

            patchLastAssistant({
              text: answer || "(không có nội dung trả lời)",
              sources,
              chart,
              mode_used,
              stage: "done",
            });

            refreshPrompts();
            return;
          }

          if (ev.event === "error") {
            patchLastAssistant({
              text: "",
              error: typeof ev.data === "string" ? ev.data : ev.data?.message ?? "Unknown error",
              stage: "error",
            });
            return;
          }

          if (ev.event === "message") {
            // fallback chunk stream
            const chunk = typeof ev.data === "string" ? ev.data : ev.data?.delta ?? "";
            if (chunk) {
              setActiveMessages((prev) => {
                const next = [...prev];
                for (let i = next.length - 1; i >= 0; i--) {
                  if (next[i].role === "assistant") {
                    const cur = next[i].text || "";
                    next[i] = { ...next[i], text: cur + chunk, stage: next[i].stage ?? "generating" };
                    break;
                  }
                }
                return next;
              });
            }
          }
        },
        abortRef.current.signal
      );
    } catch (e: any) {
      patchLastAssistant({ text: "", error: e?.message ?? String(e), stage: "error" });
    } finally {
      setIsStreaming(false);
      abortRef.current = null;
    }
  }

  function stop() {
    abortRef.current?.abort();
    setIsStreaming(false);
  }

  function clearActiveChatMessages() {
    if (isStreaming) stop();
    setActiveMessages(() => []);
  }

  // ===== Topbar mode segments
  const modeSegments = useMemo(() => {
    const items: { key: Mode; label: string }[] = [
      { key: "auto", label: "Auto" },
      { key: "news", label: "News" },
      { key: "bctc", label: "BCTC" },
      { key: "price", label: "Price" },
      { key: "general", label: "General" },
    ];
    return items;
  }, []);

  return (
    <div className="container">
      {/* Sidebar */}
      <div className="card sidebar">
        <div className="sidebarHeader">
          <div className="brandRow">
            <div className="logoDot" />
            <div>
              <div className="brandTitle">VN30 Web UI</div>
              <div className="brandSub">Chat + Evidence • Cache-aware • Multi-source</div>
            </div>
          </div>
        </div>

        <div className="sidebarBody">
          {/* History */}
          <div>
            <div className="fieldLabel">Chat history</div>

            <button className="btn btnPrimary" onClick={newChat} style={{ width: "100%", marginBottom: 10 }}>
              + New chat
            </button>

            <div className="historyList">
              {sessions.slice(0, 30).map((s) => {
                const active = s.id === activeSessionId;
                return (
                  <div
                    key={s.id}
                    className={`historyItem ${active ? "historyItemActive" : ""}`}
                    onClick={() => setActiveSessionId(s.id)}
                    title={s.title}
                  >
                    <div className="historyLeft">
                      <div className="historyTitle">{s.title}</div>
                      <div className="historyTime">{new Date(s.updated_at).toLocaleString()}</div>
                    </div>

                    <button
                      className="iconBtn"
                      onClick={(e) => {
                        e.stopPropagation();
                        deleteChat(s.id);
                      }}
                      title="Delete"
                    >
                      ✕
                    </button>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Quick prompts */}
          <div>
            <div className="fieldLabel" style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span>Quick prompts</span>
              <button className="iconBtn" onClick={refreshPrompts} disabled={promptsLoading || isStreaming}>
                {promptsLoading ? "…" : "↻"}
              </button>
            </div>

            <div style={{ display: "grid", gap: 8 }}>
              {(prompts.length ? prompts : fallbackPrompts[settings.mode]).slice(0, 5).map((q, idx) => (
                <button key={idx} className="btn" style={{ textAlign: "left" }} onClick={() => send(q)} disabled={isStreaming}>
                  {q}
                </button>
              ))}
            </div>

            <div className="small" style={{ marginTop: 8 }}>
              Prompt tự gợi ý theo mode + provider.
            </div>
          </div>

          <div className="small">
            Endpoint: <b>/api/chat_stream</b>
          </div>
        </div>

        <div className="sidebarFooter">
          <button className="btn btnDanger" onClick={clearActiveChatMessages}>
            Clear
          </button>
          {isStreaming ? (
            <button className="btn btnPrimary" onClick={stop}>
              Stop
            </button>
          ) : (
            <button className="btn" onClick={() => setInput("FPT có tin tức nổi bật 7 ngày gần đây không?")}>
              Example
            </button>
          )}
        </div>
      </div>

      {/* Main */}
      <div className="card main">
        <div className="topbar">
          <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
            <div className="badge">Chat: {activeSession?.title ?? "—"}</div>
          </div>

          <div className="topControls">
            <div className="segmented" title="Mode">
              {modeSegments.map((m) => (
                <div
                  key={m.key}
                  className={`segBtn ${settings.mode === m.key ? "segActive" : ""}`}
                  onClick={() => setSettings((s) => ({ ...s, mode: m.key }))}
                >
                  {m.label}
                </div>
              ))}
            </div>

            <select
              className="compactSelect"
              value={settings.provider}
              onChange={(e) => setSettings((s) => ({ ...s, provider: e.target.value }))}
              title="LLM Provider"
            >
              <option value="gemini">gemini</option>
              <option value="openai">openai</option>
              <option value="groq">groq</option>
              <option value="claude">claude</option>
              <option value="cohere">cohere</option>
              <option value="mistral">mistral</option>
              <option value="cerebras">cerebras</option>
            </select>

            <div className="badge">{isStreaming ? "Streaming…" : "Ready"}</div>
          </div>
        </div>

        <div className="chat">
          {messages.length === 0 && (
            <div className="small" style={{ opacity: 0.9 }}>
              Nhập câu hỏi bên dưới để bắt đầu.
            </div>
          )}

          {messages.map((m) => {
            const chips = m.role === "assistant" ? stageChips(m.stage) : [];
            const showWorking = m.role === "assistant" && isStreaming && !m.text?.trim() && !!m.stage && !m.error;

            return (
              <div key={m.id} className="msgRow" style={{ justifyContent: m.role === "user" ? "flex-end" : "flex-start" }}>
                {m.role === "assistant" && <div className="avatar">AI</div>}

                <div className={`bubble ${m.role === "user" ? "bubbleUser" : ""}`}>
                  {/* ✅ content or "working" status */}
                  <div style={{ whiteSpace: m.role === "user" ? "pre-wrap" : "normal" }}>
                    {m.text?.trim() ? (
                      <ReactMarkdown remarkPlugins={[remarkGfm]} components={mdComponents}>
                        {m.text}
                      </ReactMarkdown>
                    ) : showWorking ? (
                      <div className="workingRow">
                        <span className="spinner" />
                        <span className="workingText">{stageToVN(m.stage)}</span>
                      </div>
                    ) : (
                      ""
                    )}
                  </div>

                  {/* Chart should be shown ABOVE routing chips for readability */}
                  {m.role === "assistant" && m.chart && m.chart.data?.length ? (
                    <div style={{ marginTop: 12 }}>
                      <LineChart chart={m.chart} />
                    </div>
                  ) : null}

                  {m.role === "assistant" && (m.stage || m.mode_used) && (
                    <div className="small" style={{ marginTop: 10, display: "flex", gap: 8, flexWrap: "wrap" }}>
                      {chips.map((c) => (
                        <span
                          key={c.name}
                          className="badge"
                          style={{
                            color: c.status === "done" ? "rgba(255,255,255,0.92)" : "rgba(255,255,255,0.65)",
                            borderColor:
                              c.status === "done"
                                ? "rgba(34,197,94,0.45)"
                                : c.status === "active"
                                ? "rgba(124,58,237,0.55)"
                                : "rgba(255,255,255,0.14)",
                            background:
                              c.status === "done"
                                ? "rgba(34,197,94,0.12)"
                                : c.status === "active"
                                ? "rgba(124,58,237,0.18)"
                                : "rgba(255,255,255,0.06)",
                          }}
                        >
                          {c.name}
                        </span>
                      ))}
                      {m.mode_used && <span className="badge">mode_used: {m.mode_used}</span>}
                    </div>
                  )}

                  {m.error && (
                    <div style={{ marginTop: 10, color: "var(--danger)", whiteSpace: "pre-wrap" }}>{m.error}</div>
                  )}

                  {m.sources && m.sources.length > 0 && (
                    <div className="meta">
                      {m.sources.slice(0, 8).map((s, idx) => (
                        <div className="sourceCard" key={idx}>
                          <div className="sourceTitle">
                            {s.url ? (
                              <a href={s.url} target="_blank" rel="noreferrer">
                                {s.title ?? "Source"}
                              </a>
                            ) : (
                              s.title ?? "Source"
                            )}
                          </div>
                          <div className="sourceSub">
                            {s.source && <span>Source: {s.source}</span>}
                            {(s.published_at || s.date) && <span>Date: {s.published_at ?? s.date}</span>}
                            {s.symbol && <span>Symbol: {s.symbol}</span>}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {m.role === "user" && <div className="avatar">U</div>}
              </div>
            );
          })}
        </div>

        <div className="composer">
          <textarea
            className="textarea"
            placeholder="Nhập câu hỏi… (Enter để gửi, Shift+Enter xuống dòng)"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send();
              }
            }}
          />
          <button className={`btn ${isStreaming ? "" : "btnPrimary"}`} onClick={() => send()} disabled={isStreaming || !input.trim()}>
            Send
          </button>
        </div>
      </div>
    </div>
  );
}