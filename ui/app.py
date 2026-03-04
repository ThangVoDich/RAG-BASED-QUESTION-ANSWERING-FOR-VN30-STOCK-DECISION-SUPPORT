# ui/app.py
from __future__ import annotations

import json
import re
from datetime import date
from typing import Any, Dict, Iterator, Optional, Tuple

import requests
import streamlit as st


# =======================
# Page config
# =======================
st.set_page_config(page_title="VN30 Chatbot", page_icon="💬", layout="wide")
st.title("💬Demo VN30 Chatbot")


# =======================
# Helpers
# =======================
def clean_url(u: str) -> str:
    u = (u or "").strip()
    if not u:
        return ""
    u = re.sub(r"[?&]utm_[^&]+", "", u).rstrip("?&")
    return u


def health_check(health_url: str) -> tuple[bool, str]:
    try:
        r = requests.get(health_url, timeout=2)
        if r.status_code == 200:
            return True, "API online ✅"
        return False, f"API trả status={r.status_code}"
    except Exception:
        return False, "API offline ❌"


def sse_stream_post(url: str, payload: dict, timeout: int = 900) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """
    POST SSE (text/event-stream).
    Yields tuples: (event_name:str, data:dict)
    """
    with requests.post(url, json=payload, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        buf_event = None
        buf_data = None

        for raw in resp.iter_lines(decode_unicode=True):
            if raw is None:
                continue
            line = raw.strip()

            # end of one SSE message
            if line == "":
                if buf_event and buf_data is not None:
                    try:
                        data = json.loads(buf_data)
                    except Exception:
                        data = {"raw": buf_data}
                    yield buf_event, data
                buf_event = None
                buf_data = None
                continue

            if line.startswith("event:"):
                buf_event = line.split(":", 1)[1].strip()
                continue

            if line.startswith("data:"):
                buf_data = line.split(":", 1)[1].strip()
                continue


def sanitize_answer(text: str) -> str:
    """
    Remove debug tails accidentally appended to answer:
      - REPORT: ...
      - TRACE: {...}
    """
    if not text:
        return ""
    lines = text.splitlines()

    cut_idx = None
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("REPORT:") or s.startswith("TRACE:"):
            cut_idx = i
            break

    if cut_idx is not None:
        lines = lines[:cut_idx]

    while lines and not lines[-1].strip():
        lines.pop()

    return "\n".join(lines).strip()


def stage_to_label(stage: str) -> str:
    s = (stage or "").strip().lower()

    if s == "connected":
        return "🔌 Đã kết nối realtime"
    if s == "routing":
        return "🧭 Đang chọn chế độ phù hợp…"
    if s == "calling_api":
        return "🌐 Đang gửi yêu cầu & chờ xử lý…"
    if s == "done":
        return "✅ Xong rồi"

    # NEWS
    if s == "news_cache_hit":
        return "📰 Đang lấy tin đã lưu…"
    if s == "news_cache_miss":
        return "📰 Đang crawl tin mới…"
    if s == "news_crawl":
        return "📰 Đang thu thập tin…"
    if s == "news_fullschema":
        return "📰 Đang đọc nội dung & rút ý…"
    if s == "news_summarize":
        return "📰 Đang tổng hợp…"

    # BCTC
    if s == "bctc_cache_hit":
        return "📄 Đang mở BCTC đã lưu…"
    if s == "bctc_cache_miss":
        return "📄 Đang tải BCTC…"
    if s == "bctc_crawl":
        return "📄 Đang truy xuất BCTC…"
    if s == "bctc_export":
        return "📄 Đang chuẩn hoá bảng…"
    if s == "bctc_report":
        return "📄 Đang viết tóm tắt…"

    # PRICE
    if s == "price_cache_hit":
        return "📈 Đang mở báo cáo giá…"
    if s == "price_cache_miss":
        return "📈 Đang chạy phân tích giá…"
    if s == "price_ohlcv":
        return "📈 Đang cập nhật OHLCV…"
    if s == "price_build_dataset":
        return "📈 Đang chuẩn bị dữ liệu…"
    if s == "price_train":
        return "📈 Đang huấn luyện…"
    if s == "price_infer":
        return "📈 Đang suy luận…"
    if s == "price_report":
        return "📈 Đang tạo báo cáo…"

    return "🛠 Hệ thống đang xử lý…"


def infer_stage_from_log(line: str) -> str | None:
    if not line:
        return None
    L = line.strip()

    if L.startswith("[SSE]"):
        return None

    # PRICE
    if "[PRICE]" in L:
        low = L.lower()
        if "cache hit" in low:
            return "price_cache_hit"
        if "cache miss" in low:
            return "price_cache_miss"
        return "price_ohlcv"
    if "Update OHLCV" in L or "=== (1) Update OHLCV" in L:
        return "price_ohlcv"
    if "Build dataset" in L or "build_dataset" in L.lower():
        return "price_build_dataset"
    if "Train LSTM" in L or "train lstm" in L.lower():
        return "price_train"
    if "Infer" in L or "infer latest" in L.lower():
        return "price_infer"
    if "Generate report" in L or "generate_ohlcv_report" in L.lower():
        return "price_report"

    # BCTC
    if "[BCTC]" in L:
        low = L.lower()
        if "cache hit" in low:
            return "bctc_cache_hit"
        if "cache miss" in low:
            return "bctc_cache_miss"
        return "bctc_crawl"
    if "[NAV]" in L and "vietstock" in L.lower():
        return "bctc_crawl"
    if "[SET]" in L:
        return "bctc_export"
    if "report.md" in L.lower() or "summary.json" in L.lower():
        return "bctc_report"

    # NEWS
    if "[NEWS]" in L:
        low = L.lower()
        if "cache hit" in low:
            return "news_cache_hit"
        if "cache miss" in low:
            return "news_cache_miss"
        if "fullschema" in low or "sentiment" in low:
            return "news_fullschema"
        return "news_crawl"

    return None


def date_to_iso(d: Optional[date]) -> Optional[str]:
    if d is None:
        return None
    return d.isoformat()


def render_sources(sources: list[dict]):
    if not sources:
        return
    with st.expander("🔗 Sources", expanded=False):
        for i, s in enumerate(sources, start=1):
            title = (s.get("title") or "").strip() or "(no title)"
            url = clean_url(s.get("url") or "")
            src = (s.get("source") or "").strip()
            pub = (s.get("published_at") or "").strip()
            sent = (s.get("sentiment") or "").strip()

            if url:
                st.markdown(f"**{i}. [{title}]({url})**")
            else:
                st.markdown(f"**{i}. {title}**")

            cap = " | ".join([x for x in [src, pub, sent] if x])
            if cap:
                st.caption(cap)


# =======================
# Session state
# =======================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_request" not in st.session_state:
    st.session_state.pending_request = False

if "pending_payload" not in st.session_state:
    st.session_state.pending_payload = None


# =======================
# Sidebar
# =======================
st.sidebar.header("⚙️ Settings")

api_base = st.sidebar.text_input(
    "API Base URL",
    value="http://127.0.0.1:8000",
    key="api_base",
).rstrip("/")

chat_stream_url = f"{api_base}/chat_stream"
health_url = f"{api_base}/health"

ok, msg = health_check(health_url)
(st.sidebar.success if ok else st.sidebar.error)(msg)

mode = st.sidebar.selectbox(
    "Mode",
    ["auto", "news", "bctc", "price", "stock_overview", "finance_qa"],
    index=0,
    key="mode_select",
)

show_trace = st.sidebar.checkbox("Show trace/debug", value=False, key="show_trace")
show_live_logs = st.sidebar.checkbox("Show live logs", value=False, key="show_live_logs")
# =======================
# LLM options (user-select)
# =======================
st.sidebar.markdown("---")
st.sidebar.subheader("🧠 LLM options")

llm_provider_ui = st.sidebar.selectbox(
    "Provider",
    ["default (env)", "gemini", "openai", "claude", "cohere", "mistral", "groq", "cerebras"],
    index=0,
    key="llm_provider_ui",
)

llm_model_ui = st.sidebar.text_input(
    "Model override (optional)",
    value="",
    placeholder="for example: gpt-4.1-mini | claude-3-5-haiku-latest | gemini-2.5-flash ...",
    key="llm_model_ui",
).strip()

llm_provider = None if llm_provider_ui.startswith("default") else llm_provider_ui
llm_model = llm_model_ui or None

st.sidebar.caption(
    "Tip: chọn 'default (env)' để backend dùng LLM_PROVIDER trong .env. "
    "Nếu provider/model không hợp lệ hoặc thiếu API key thì backend sẽ báo lỗi."
)
# Defaults
news_symbol = ""
news_start_iso = None
news_end_iso = None
fetch_content = True
force_crawl = False
top_k = 8

bctc_symbol = ""
bctc_year = 2025
bctc_period = ""
force_refresh = False
headless = True
report_mode = "auto"

# NEWS options (only when relevant)
if mode in ["auto", "news"]:
    st.sidebar.markdown("---")
    st.sidebar.subheader("📰 NEWS options")
    news_symbol = st.sidebar.text_input(
        "Symbol override (optional)",
        value="",
        key="news_symbol_override",
    ).strip()

    d_from = st.sidebar.date_input("Start date", value=None, format="YYYY-MM-DD", key="news_start")
    d_to = st.sidebar.date_input("End date", value=None, format="YYYY-MM-DD", key="news_end")

    fetch_content = st.sidebar.checkbox("Fetch article content", value=True, key="news_fetch_content")
    force_crawl = st.sidebar.checkbox("Force crawl", value=False, key="news_force_crawl")
    top_k = st.sidebar.slider("Top-K", 3, 15, 8, 1, key="news_topk")

    news_start_iso = date_to_iso(d_from)
    news_end_iso = date_to_iso(d_to)

# BCTC options (only when relevant)
if mode in ["auto", "bctc"]:
    st.sidebar.markdown("---")
    st.sidebar.subheader("📄 BCTC options")
    bctc_symbol = st.sidebar.text_input(
        "Symbol override (optional)",
        value="",
        key="bctc_symbol_override",
    ).strip()

    bctc_year = st.sidebar.number_input(
        "Year",
        min_value=2000,
        max_value=2100,
        value=2025,
        step=1,
        key="bctc_year",
    )
    bctc_period = st.sidebar.selectbox(
        "Period",
        ["", "Q1", "Q2", "Q3", "Q4", "H1", "9M", "FY"],
        index=0,
        key="bctc_period",
    )
    report_mode = st.sidebar.selectbox(
        "Report mode",
        ["auto", "bank", "corp"],
        index=0,
        key="bctc_report_mode",
    )
    force_refresh = st.sidebar.checkbox("Force refresh", value=False, key="bctc_force_refresh")
    headless = st.sidebar.checkbox("Headless", value=True, key="bctc_headless")

st.sidebar.markdown("---")
colA, colB = st.sidebar.columns(2)
if colA.button("🧹 Clear chat", use_container_width=True, key="clear_chat"):
    st.session_state.messages = []
    st.session_state.pending_request = False
    st.session_state.pending_payload = None
    st.rerun()
if colB.button("⟳ Reload", use_container_width=True, key="reload_app"):
    st.rerun()


# =======================
# Render chat history
# =======================
for m in st.session_state.messages:
    role = m.get("role", "assistant")
    content = m.get("content", "")
    meta = m.get("meta") or {}

    with st.chat_message(role):
        st.markdown(content)

        if role == "assistant":
            if meta.get("mode_used") == "news":
                render_sources(meta.get("sources") or [])

            if show_trace and meta.get("trace") is not None:
                with st.expander("🧪 Trace / Debug", expanded=False):
                    st.json(meta.get("trace"))


# =======================
# Chat input
# =======================
user_text = st.chat_input("Nhập câu hỏi… (Enter để gửi)")

if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text.strip()})

    payload = {
        "message": user_text.strip(),
        "mode": mode,

        # LLM (user-selected)
        "llm_provider": llm_provider,
        "llm_model": llm_model,

        # NEWS
        "symbol": news_symbol or None,
        "start_date": news_start_iso or None,
        "end_date": news_end_iso or None,
        "fetch_content": bool(fetch_content),
        "force_crawl": bool(force_crawl),
        "top_k": int(top_k),

        # BCTC
        "bctc_symbol": bctc_symbol or None,
        "bctc_year": int(bctc_year) if (bctc_symbol or mode == "bctc") else None,
        "bctc_period": bctc_period or None,
        "force_refresh": bool(force_refresh),
        "headless": bool(headless),
        "report_mode": report_mode,

        # PRICE (giữ field để backend khỏi lỗi nếu đang expect)
        "force_price": False,
    }

    st.session_state.pending_request = True
    st.session_state.pending_payload = payload
    st.rerun()


# =======================
# Pending SSE run
# =======================
if st.session_state.pending_request and st.session_state.pending_payload:
    payload = st.session_state.pending_payload

    with st.chat_message("assistant"):
        status = st.status(stage_to_label("routing"), expanded=False)

        live_log_box = st.empty() if show_live_logs else None
        live_log_text = ""

        final_answer = None
        final_meta = {"mode_used": None, "trace": {}, "sources": []}
        last_inferred_stage = None

        try:
            for event, data in sse_stream_post(chat_stream_url, payload, timeout=900):
                if event == "ping":
                    continue

                if event == "stage":
                    stg = data.get("stage", "")
                    if stg:
                        status.update(label=stage_to_label(stg), state="running")
                    continue

                if event == "log":
                    line = (data.get("line") or "").strip()
                    if not line:
                        continue
                    if line.startswith("[SSE]"):
                        continue

                    if live_log_box is not None:
                        live_log_text += line + "\n"
                        live_log_text = "\n".join(live_log_text.splitlines()[-120:])
                        live_log_box.code(live_log_text, language="text")

                    inferred = infer_stage_from_log(line)
                    if inferred and inferred != last_inferred_stage:
                        last_inferred_stage = inferred
                        status.update(label=stage_to_label(inferred), state="running")
                    continue

                if event == "result":
                    ans = data.get("answer") or "(empty)"
                    final_answer = sanitize_answer(ans)
                    final_meta["mode_used"] = data.get("mode_used")
                    final_meta["trace"] = data.get("trace", {}) or {}
                    if isinstance(data.get("sources"), list):
                        final_meta["sources"] = data.get("sources")
                    status.update(label=stage_to_label("done"), state="complete")
                    break

                if event == "error":
                    err = data.get("error", "unknown error")
                    status.update(label=f"❌ Lỗi: {err}", state="error")
                    final_answer = f"❌ Lỗi: {err}"
                    final_meta["mode_used"] = "error"
                    final_meta["trace"] = {"error": err, "stage": data.get("stage")}
                    break

            if final_answer is None:
                status.update(label="❌ Stream kết thúc nhưng không có result", state="error")
                final_answer = "❌ Stream kết thúc nhưng không nhận được kết quả."
                final_meta["mode_used"] = "error"
                final_meta["trace"] = {"error": "stream ended without result"}

            st.markdown(final_answer)

            if final_meta.get("mode_used") == "news":
                render_sources(final_meta.get("sources") or [])

            if show_trace:
                with st.expander("🧪 Trace / Debug", expanded=False):
                    st.json(final_meta.get("trace", {}))

        except requests.exceptions.RequestException as e:
            status.update(label=f"❌ Lỗi gọi SSE: {e}", state="error")
            final_answer = f"❌ Lỗi gọi SSE: {e}"
            final_meta = {"mode_used": "error", "trace": {"error": str(e)}, "sources": []}
            st.error(final_answer)

    st.session_state.messages.append({"role": "assistant", "content": final_answer, "meta": final_meta})
    st.session_state.pending_request = False
    st.session_state.pending_payload = None
    st.rerun()
