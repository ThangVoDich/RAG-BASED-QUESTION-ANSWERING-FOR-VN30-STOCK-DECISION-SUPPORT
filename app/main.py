# app/main.py
from __future__ import annotations
import sys
import queue
import threading
from contextlib import contextmanager
from fastapi import Request
from fastapi.responses import StreamingResponse

import os
import re
import json
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

# NEWS pipeline
from app.services.answer_service import answer_news_chat

# BCTC pipeline
from app.services.bctc_answer_service import answer_bctc_chat

# FINANCE QA pipeline
from app.services.finance_qa_service import answer_finance_qa

# PRICE pipeline
from app.services.price_answer_service import answer_price_chat

# STOCK OVERVIEW pipeline (NEW)
from app.services.stock_overview_service import answer_stock_overview

# ✅ Router always uses Gemini (fixed)
from app.services.llm_gemini import gemini_text

Mode = Literal["auto", "news", "bctc", "finance_qa", "price", "stock_overview"]


# -----------------------------
# Pydantic Schemas
# -----------------------------
class ChatRequest(BaseModel):
    message: str = Field(..., description="User message/question")
    mode: Mode = Field("auto", description="auto | news | bctc | finance_qa | price | stock_overview")

    # ✅ User-selected LLM for ANSWER (router is fixed Gemini)
    llm_provider: Optional[str] = Field(None, description="User-selected LLM: gemini|openai|claude|cohere|mistral|groq|cerebras")
    llm_model: Optional[str] = Field(None, description="Optional model override for the selected provider")

    # Optional overrides (NEWS)
    symbol: Optional[str] = Field(None, description="Optional ticker override, for example VIC")
    start_date: Optional[str] = Field(None, description="Optional date override YYYY-MM-DD")
    end_date: Optional[str] = Field(None, description="Optional date override YYYY-MM-DD")

    # Optional overrides (BCTC)
    bctc_symbol: Optional[str] = Field(None, description="Optional ticker override for BCTC, for example FPT")
    bctc_year: Optional[int] = Field(None, description="Optional year override for BCTC, for example 2025")
    bctc_period: Optional[str] = Field(None, description="Optional period override: Q1/Q2/Q3/Q4/FY/H1/9M")

    # NEWS runtime options
    fetch_content: bool = Field(True, description="If True, crawler will fetch article content (slower)")
    force_crawl: bool = Field(False, description="If True, ignore news cache and crawl again")
    top_k: int = Field(8, description="Max articles used to build LLM prompt")

    # BCTC runtime options
    force_refresh: bool = Field(False, description="If True, ignore BCTC cache and crawl again")
    headless: bool = Field(True, description="Playwright headless for BCTC crawl")
    report_mode: str = Field("auto", description="auto|bank|corp (depends on your report.py)")

    # PRICE runtime options
    force_price: bool = Field(False, description="If True, ignore price cache and rebuild report again")


class SourceItem(BaseModel):
    title: str
    url: str
    source: str
    published_at: str
    sentiment: Optional[str] = None


class ChatResponse(BaseModel):
    mode_used: str
    answer: str

    # NEWS fields
    symbol: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    sources: List[SourceItem] = []

    # BCTC fields
    bctc_symbol: Optional[str] = None
    bctc_year: Optional[int] = None
    bctc_period: Optional[str] = None

    # PRICE fields
    price_symbol: Optional[str] = None
    price_start_date: Optional[str] = None
    price_end_date: Optional[str] = None
    price_report_path: Optional[str] = None

    trace: Dict[str, Any] = {}


# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI(
    title="VN30 Chatbot API",
    version="0.3.6",
)


@app.get("/health")
def health():
    return {"status": "ok"}


# -----------------------------
# Router (heuristics) - fallback only
# -----------------------------
_BCTC_HINTS = [
    "bctc", "báo cáo tài chính", "bao cao tai chinh",
    "bảng cân đối", "bang can doi", "cân đối kế toán", "can doi ke toan",
    "kqkd", "kết quả kinh doanh", "ket qua kinh doanh",
    "lctt", "lưu chuyển tiền tệ", "luu chuyen tien te",
    "dòng tiền", "dong tien",
    "balance sheet", "income statement", "cash flow", "cashflow",
]

_GENERAL_HINTS = [
    "bạn là ai", "mày là ai", "ai vậy", "ai thế", "giới thiệu",
    "bạn làm được gì", "bạn làm dc gì", "bạn làm gì được", "help",
    "hướng dẫn", "cách dùng", "how to use", "usage",
    "hello", "hi", "chào", "chào bạn", "good morning", "good evening",
]

_OVERVIEW_HINTS = [
    "tình hình", "overview", "tổng quan", "toàn cảnh", "đánh giá", "nhận định",
    "phân tích tổng hợp", "có gì đáng chú ý", "dạo này", "gần đây",
    "giá + bctc", "bctc + tin", "giá bctc tin", "giá và tin", "giá và bctc",
]

_NEWS_HINTS = [
    "tin", "tin tức", "tintuc", "news", "bài báo", "bai bao",
    "thông tin", "thong tin", "sự kiện", "su kien",
    "cập nhật", "cap nhat", "điểm tin", "diem tin",
    "liên quan", "lien quan",
    "báo chí", "bao chi",
]

_PRICE_HINTS = [
    "giá", "giá cổ phiếu", "gia", "price", "chart", "biểu đồ", "bieu do",
    "xu hướng giá", "xu huong gia",
    "phân tích giá", "phan tich gia",
    "kỹ thuật", "ky thuat", "technical", "rsi", "macd", "ma", "ema",
    "hỗ trợ", "ho tro", "kháng cự", "khang cu",
    "tín hiệu", "tin hieu", "signal", "lstm",
    "volatility", "biến động", "bien dong", "drawdown",
    "ohlcv", "khối lượng", "khoi luong", "thanh khoản", "thanh khoan",
]

_FIN_QA_HINTS = [
    "p/e", "pe", "p/b", "pb", "eps", "roe", "roa", "debt", "d/e", "đòn bẩy",
    "biên lợi nhuận", "margin", "gross margin", "net margin",
    "ev/ebitda", "ebitda", "fcf", "free cash flow", "dòng tiền tự do",
    "ato", "atc", "mp", "lo", "lệnh", "khớp lệnh", "bước giá", "biên độ",
    "t+2", "t2", "t+3", "t3",
    "cắt lỗ", "stoploss", "stop loss", "chốt lời", "risk", "quản trị rủi ro",
    "phân bổ vốn", "position size", "drawdown", "volatility", "biến động",
    "thanh khoản", "khối lượng", "vốn hóa", "market cap", "bluechip", "vn30 là gì",
    "bctc", "báo cáo tài chính", "bảng cân đối kế toán", "kqkd", "lctt",
    "cfo", "cfi", "cff", "capex", "working capital", "vốn lưu động",
]

_FIN_QA_REALTIME_HINTS = [
    "hiện tại", "hôm nay", "mới nhất", "bao nhiêu",
    "giá bao nhiêu", "p/e bao nhiêu", "p/b bao nhiêu", "eps bao nhiêu",
]

_CONCEPT_HINTS = [
    "là gì", "nghĩa là gì", "khái niệm", "định nghĩa", "giải thích", "phân biệt",
    "hoạt động như thế nào", "dùng để làm gì", "là như thế nào",
    "chỉ số nào", "chi so nao", "quan trọng", "quan trong", "gồm những", "gom nhung",
    "cách đọc", "cach doc", "cách phân tích", "cach phan tich",
]

# ✅ NEW: market query hints (for "thị trường" questions)
_MARKET_HINTS = [
 
]


# -----------------------------
# VN30 ticker whitelist
# -----------------------------
_VN30_TICKERS = {
    "ACB","BCM","BID","BVH","CTG","FPT","GAS","GVR","HDB","HPG",
    "MBB","MSN","MWG","PLX","POW","SAB","SHB","SSB","SSI","STB",
    "TCB","TPB","VCB","VHM","VIC","VJC","VNM","VPB","VRE","VIB",
    "VN30","MARKET"
}


def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())


def _extract_vn30_ticker(text: str) -> Optional[str]:
    t = (text or "").upper()
    candidates = re.findall(r"\b[A-Z]{3,5}\b", t)
    for c in candidates:
        if c in _VN30_TICKERS:
            return c
    return None


def _has_vn30_ticker(text: str) -> bool:
    return _extract_vn30_ticker(text) is not None


def _extract_real_ticker(text: str) -> Optional[str]:
    """
    Return a VN30 ticker but EXCLUDING MARKET/VN30 (used to detect "real company ticker" in market questions).
    """
    t = (text or "").upper()
    candidates = re.findall(r"\b[A-Z]{3,5}\b", t)
    for c in candidates:
        if c in _VN30_TICKERS and c not in {"MARKET", "VN30"}:
            return c
    return None


def _is_market_query(text: str) -> bool:
    """
    True if user is asking about overall market (news-like),
    NOT asking for definitions (concept).
    """
    raw = (text or "").strip()
    t = raw.lower()

    # ✅ NEW: if it's a concept/definition question, do NOT treat as market news query
    # Examples: "chứng khoán là gì", "VN-Index là gì", "HOSE là gì"
    if any(h in t for h in _CONCEPT_HINTS):
        return False

    # must contain some market hint
    if not any(h in t for h in _MARKET_HINTS):
        return False

    # if user mentions a real ticker, it's not a pure market question
    if _extract_real_ticker(raw) is not None:
        return False

    return True


# -----------------------------
# ✅ NEW: Quick prompt suggestions (LLM-generated)
# -----------------------------
from fastapi import Query

_ALLOWED_UI_MODES = {"auto", "news", "bctc", "price", "general"}

def _fallback_prompts_for_mode(mode: str) -> List[str]:
    mode = (mode or "auto").strip().lower()
    if mode == "news":
        return [
            "Tóm tắt 5 tin mới nhất về FPT trong 7 ngày qua (kèm nguồn, ngày).",
            "VCB có sự kiện quan trọng nào gần đây? Trích 3 nguồn.",
            "Tin về VIC liên quan dự án/đầu tư gần đây là gì?",
            "MWG: có tin nào ảnh hưởng đến kết quả kinh doanh gần đây không?",
            "HPG: điểm tin nổi bật trong 14 ngày gần đây (kèm nguồn).",
        ]
    if mode == "bctc":
        return [
            "Tóm tắt KQKD quý gần nhất của HPG: doanh thu, LNST, biên lợi nhuận.",
            "VCB: tình hình nợ vay và dòng tiền HĐKD kỳ gần nhất?",
            "VNM: so sánh tăng trưởng YoY 2 quý gần nhất (nêu số liệu).",
            "TCB: cơ cấu thu nhập (lãi/phi lãi) kỳ gần nhất như thế nào?",
            "SSI: dòng tiền và biến động chi phí tài chính kỳ gần nhất?",
        ]
    if mode == "price":
        return [
            "FPT: xu hướng 60 phiên gần nhất và dự báo ngắn hạn (LSTM).",
            "STB: biến động 1 tháng, volatility và tín hiệu kỹ thuật.",
            "HPG: hỗ trợ/kháng cự gần đây và dự báo ngắn hạn.",
            "Top 3 mã VN30 biến động mạnh nhất tuần này (dựa OHLCV).",
            "VCB: so sánh biến động 20 phiên vs 60 phiên gần nhất.",
        ]
    if mode == "general":
        return [
            "P/E là gì? Khi nào P/E cao là rủi ro?",
            "RSI và MACD dùng thế nào trong phân tích kỹ thuật?",
            "Biên lợi nhuận gộp và lợi nhuận ròng khác nhau gì?",
            "EV/EBITDA là gì và dùng khi nào?",
            "Quản trị rủi ro: position sizing là gì?",
        ]
    # auto
    return [
       
    ]


@app.get("/suggest_prompts")
def suggest_prompts(
    mode: str = Query("auto", description="auto|news|bctc|price|general"),
    provider: Optional[str] = Query(None, description="llm provider hint (optional)"),
):
    """
    Return LLM-generated quick prompts for UI.
    NOTE: For stability, we use Gemini router LLM (gemini_text) here as well.
    """
    m = (mode or "auto").strip().lower()
    if m not in _ALLOWED_UI_MODES:
        m = "auto"

    # Build prompt for LLM
    prompt = f"""
Bạn là trợ lý UX cho một VN30 stock chatbot.
Hãy gợi ý 5 câu hỏi ngắn, rõ ràng, đúng chức năng hệ thống cho mode = "{m}".

Yêu cầu:
- Viết tiếng Việt.
- Ưu tiên câu hỏi có ticker VN30 (for example FPT, VCB, VIC, HPG, MWG, STB...).
- Nếu mode=news: tập trung tin tức + yêu cầu "kèm nguồn".
- Nếu mode=bctc: tập trung số liệu BCTC (KQKD/BCĐKT/LCTT) theo kỳ gần nhất.
- Nếu mode=price: tập trung OHLCV + xu hướng + dự báo ngắn hạn (LSTM).
- Nếu mode=general: tập trung khái niệm tài chính/chứng khoán.
- Nếu mode=auto: trộn 5 câu hỏi đa dạng (news/bctc/price/general).

Output: CHỈ trả về JSON array (mảng) gồm 5 string.
Không giải thích thêm.
""".strip()

    try:
        raw = gemini_text(prompt)  # dùng Gemini cho ổn định (đỡ fail provider)
        arr = None
        try:
            arr = json.loads(raw.strip())
        except Exception:
            # try extract JSON array
            mm = re.search(r"\[.*\]", raw, flags=re.DOTALL)
            if mm:
                arr = json.loads(mm.group(0))

        if isinstance(arr, list):
            prompts = [str(x).strip() for x in arr if str(x).strip()]
            prompts = prompts[:5]
            if len(prompts) >= 3:
                return {"mode": m, "provider": provider, "prompts": prompts}
    except Exception:
        pass

    # fallback if LLM fails
    return {"mode": m, "provider": provider, "prompts": _fallback_prompts_for_mode(m)}
# -----------------------------
# Heuristic Mode decision (fallback)
# -----------------------------
def decide_mode(user_text: str, requested: Mode) -> str:
    if requested != "auto":
        return requested

    raw = (user_text or "").strip()
    t = raw.lower()

    # ✅ NEW: market term + concept question -> finance_qa (definition), not news
    if any(h in t for h in _MARKET_HINTS) and any(h in t for h in _CONCEPT_HINTS) and (not _has_vn30_ticker(raw)):
        return "finance_qa"

    # ✅ NEW: market questions -> news
    if _is_market_query(raw):
        return "news"

    if _has_vn30_ticker(raw) and any(h in t for h in _NEWS_HINTS):
        return "news"

    if _has_vn30_ticker(raw) and any(h in t for h in _OVERVIEW_HINTS):
        return "stock_overview"

    has_bctc_kw = any(h in t for h in _BCTC_HINTS) or ("bctc" in t)
    if has_bctc_kw and any(h in t for h in _CONCEPT_HINTS):
        return "finance_qa"

    has_year = re.search(r"\b20\d{2}\b", t) is not None
    has_period = re.search(r"\b(q[1-4]|fy|h1|9m|6 tháng|6 thang|9 tháng|9 thang|cả năm|ca nam)\b", t) is not None
    has_vn30_ticker = _has_vn30_ticker(raw)
    has_year_period_compact = (re.search(r"\b20\d{2}\s*(q[1-4]|fy|h1|9m)\b", t) is not None)

    if has_bctc_kw and (has_vn30_ticker or has_year or has_period or has_year_period_compact):
        return "bctc"
    if has_year_period_compact:
        return "bctc"

    if (_has_vn30_ticker(raw) and any(h in t for h in _PRICE_HINTS)) or any(h in t for h in _PRICE_HINTS):
        return "price"

    if any(h in t for h in _FIN_QA_HINTS) or any(h in t for h in _FIN_QA_REALTIME_HINTS) or any(h in t for h in _CONCEPT_HINTS):
        return "finance_qa"

    return "finance_qa"


# -----------------------------
# ✅ LLM Router (auto mode) - FIXED GEMINI
# -----------------------------
_ALLOWED_MODES = {"news", "price", "bctc", "stock_overview", "finance_qa"}
_ALLOWED_PERIODS = {"Q1", "Q2", "Q3", "Q4", "H1", "9M", "FY"}


def _safe_json_extract(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    s = text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


def _clamp_date_str(d: Optional[str]) -> Optional[str]:
    if not d:
        return None
    d = _norm(d)
    try:
        dt = datetime.strptime(d, "%Y-%m-%d").date()
        today = date.today()
        if dt > today:
            dt = today
        return dt.isoformat()
    except Exception:
        return None


def _llm_route_auto(user_text: str) -> Dict[str, Any]:
    symbols_str = ", ".join(sorted(_VN30_TICKERS))

    prompt = f"""
You are a routing controller for a VN30 stock chatbot. Decide the best mode for the user's query.

Return ONLY a JSON object with keys:
- mode: one of ["news","price","bctc","stock_overview","finance_qa"]
- symbol: one of [{symbols_str}] or null
- start_date: "YYYY-MM-DD" or null (do NOT invent dates)
- end_date: "YYYY-MM-DD" or null (do NOT invent dates)
- year: integer or null
- period: one of ["Q1","Q2","Q3","Q4","H1","9M","FY"] or null
- confidence: number 0..1
- reason: short Vietnamese reason

Routing rules:
- If user asks definitions / meaning / explanation of a term or indicator -> finance_qa
- If user asks for news headlines, events, updates, "tin tức" -> news
- If user asks price, chart, technical analysis, signals, prediction -> price
- If user asks for financial statements by period/year (BCTC/KQKD/LCTT/BCDKT) or wants statement numbers -> bctc
- If user asks overall situation / "tình hình dạo này", "có ổn không", "đánh giá tổng quan" for a specific ticker -> stock_overview
- If user asks about the overall stock market (thi truong / chung khoan / VN-Index) without a specific ticker -> news and symbol should be "MARKET"

Important:
- If user does not specify dates, set start_date/end_date to null.
- If user does not specify year/period, set year/period to null.
- Prefer selecting a symbol if it appears in the query; otherwise null.

User query:
{user_text}
""".strip()

    # ✅ Router ALWAYS uses Gemini
    raw = gemini_text(prompt)
    obj = _safe_json_extract(raw) or {}

    mode = str(obj.get("mode") or "").strip()
    symbol = obj.get("symbol")
    start_date = obj.get("start_date")
    end_date = obj.get("end_date")
    year = obj.get("year")
    period = obj.get("period")
    confidence = obj.get("confidence")
    reason = obj.get("reason")

    if mode not in _ALLOWED_MODES:
        mode = ""
    if isinstance(symbol, str):
        symbol = symbol.strip().upper()
        if symbol not in _VN30_TICKERS:
            symbol = None
    else:
        symbol = None

    start_date = _clamp_date_str(start_date if isinstance(start_date, str) else None)
    end_date = _clamp_date_str(end_date if isinstance(end_date, str) else None)

    if isinstance(year, str) and year.isdigit():
        year = int(year)
    if not isinstance(year, int):
        year = None
    if isinstance(period, str):
        period = period.strip().upper()
        if period not in _ALLOWED_PERIODS:
            period = None
    else:
        period = None

    try:
        confidence = float(confidence)
    except Exception:
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    if not isinstance(reason, str):
        reason = ""

    return {
        "mode": mode,
        "symbol": symbol,
        "start_date": start_date,
        "end_date": end_date,
        "year": year,
        "period": period,
        "confidence": confidence,
        "reason": reason,
        "raw_llm": raw,
    }


# -----------------------------
# Unified /chat endpoint
# -----------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    msg = _norm(req.message)

    # ✅ Decide mode
    trace_router: Dict[str, Any] = {}
    mode_used = req.mode

    if req.mode == "auto":
        llm_pick = {}
        try:
            llm_pick = _llm_route_auto(msg)  # ✅ router fixed Gemini
        except Exception as e:
            llm_pick = {"mode": "", "confidence": 0.0, "error": str(e)}

        llm_mode = (llm_pick.get("mode") or "").strip()
        llm_conf = float(llm_pick.get("confidence") or 0.0)

        if llm_mode in _ALLOWED_MODES and llm_conf >= 0.60:
            mode_used = llm_mode
        else:
            mode_used = decide_mode(msg, "auto")

        trace_router = {
            "router": "gemini_router_then_fallback",
            "llm_pick": {k: llm_pick.get(k) for k in ["mode", "symbol", "start_date", "end_date", "year", "period", "confidence", "reason"]},
            "llm_raw": llm_pick.get("raw_llm", ""),
            "mode_used": mode_used,
            "fallback_used": not (llm_mode in _ALLOWED_MODES and llm_conf >= 0.60),
        }
    else:
        mode_used = decide_mode(msg, req.mode)
        trace_router = {"router": "manual_or_heuristic", "mode_used": mode_used}

    # ✅ NEW: Market override (force market questions to NEWS)
    if _is_market_query(msg):
        prev_mode = mode_used
        mode_used = "news"
        trace_router = {**trace_router, "market_override": True, "mode_before_override": prev_mode, "mode_after_override": mode_used}

    # paths/env
    news_data_dir = os.getenv("NEWS_DATA_DIR", "data/news")
    bctc_data_dir = os.getenv("BCTC_DATA_DIR", "data/bctc")
    model_dir = os.getenv("PHOBERT_MODEL_DIR", "models/phobert_sentiment_v1")
    vietstock_state_path = os.getenv("VIETSTOCK_STATE_PATH", "vietstock_state.json")

    # PRICE env
    price_project_root = os.getenv("PRICE_PROJECT_ROOT", ".")
    price_pipeline_path = os.getenv("PRICE_PIPELINE_PATH", "app/sources/price/run_daily_price_pipeline.py")
    price_reports_dir = os.getenv("PRICE_REPORTS_DIR", "data/price/reports/price_json")
    price_preds_csv = os.getenv("PRICE_PREDS_CSV", "data/price/preds/lstm_bin_signal_latest.csv")
    price_ohlcv_dir = os.getenv("PRICE_OHLCV_DIR", "data/price/ohlcv/raw")
    price_ds_dir = os.getenv("PRICE_DS_DIR", "data/price/dataset_lstm_bin")
    price_model_dir = os.getenv("PRICE_MODEL_DIR", "data/price/dataset_lstm_bin/models")

    # If LLM picked overrides (only in auto), use them as soft overrides
    llm_symbol = None
    llm_start = None
    llm_end = None
    llm_year = None
    llm_period = None
    if req.mode == "auto" and isinstance(trace_router.get("llm_pick"), dict):
        llm_symbol = trace_router["llm_pick"].get("symbol")
        llm_start = trace_router["llm_pick"].get("start_date")
        llm_end = trace_router["llm_pick"].get("end_date")
        llm_year = trace_router["llm_pick"].get("year")
        llm_period = trace_router["llm_pick"].get("period")

    # -------- STOCK OVERVIEW --------
    if mode_used == "stock_overview":
        user_query = msg
        sym = (req.symbol or llm_symbol or "").strip().upper()
        if sym:
            user_query = f"{sym} - {user_query}"

        try:
            try:
                r = answer_stock_overview(
                    user_query=user_query,
                    news_model_dir=model_dir,
                    news_data_dir=news_data_dir,
                    news_fetch_content=req.fetch_content,
                    news_force_crawl=req.force_crawl,
                    news_top_k=req.top_k,
                    news_max_pages=10,
                    bctc_data_dir=bctc_data_dir,
                    vietstock_state_path=vietstock_state_path,
                    bctc_headless=req.headless,
                    bctc_force_refresh=req.force_refresh,
                    bctc_report_mode=req.report_mode,
                    price_project_root=price_project_root,
                    price_pipeline_path=price_pipeline_path,
                    price_reports_dir=price_reports_dir,
                    price_preds_csv=price_preds_csv,
                    price_ohlcv_dir=price_ohlcv_dir,
                    price_ds_dir=price_ds_dir,
                    price_model_dir=price_model_dir,
                    price_force=req.force_price,
                    # ✅ user-selected LLM for ANSWER
                    llm_provider=req.llm_provider,
                    llm_model=req.llm_model,
                )
            except TypeError:
                r = answer_stock_overview(
                    user_query=user_query,
                    news_model_dir=model_dir,
                    news_data_dir=news_data_dir,
                    news_fetch_content=req.fetch_content,
                    news_force_crawl=req.force_crawl,
                    news_top_k=req.top_k,
                    news_max_pages=10,
                    bctc_data_dir=bctc_data_dir,
                    vietstock_state_path=vietstock_state_path,
                    bctc_headless=req.headless,
                    bctc_force_refresh=req.force_refresh,
                    bctc_report_mode=req.report_mode,
                    price_project_root=price_project_root,
                    price_pipeline_path=price_pipeline_path,
                    price_reports_dir=price_reports_dir,
                    price_preds_csv=price_preds_csv,
                    price_ohlcv_dir=price_ohlcv_dir,
                    price_ds_dir=price_ds_dir,
                    price_model_dir=price_model_dir,
                    price_force=req.force_price,
                )
            r.trace = {**(r.trace or {}), "router_trace": trace_router}
            return ChatResponse(
                mode_used="stock_overview",
                answer=r.answer,
                symbol=r.symbol,
                sources=[],
                trace=r.trace,
            )
        except Exception as e:
            return ChatResponse(
                mode_used="stock_overview",
                answer=f"STOCK_OVERVIEW mode lỗi: {e}",
                sources=[],
                trace={"error": str(e), "router_trace": trace_router},
            )

    # -------- PRICE --------
    if mode_used == "price":
        user_query = msg
        sym = (req.symbol or llm_symbol or "").strip().upper()
        if sym:
            user_query = f"{sym} - {user_query}"

        sd = req.start_date or llm_start
        ed = req.end_date or llm_end
        if sd and ed:
            user_query = f"{user_query} ({sd} to {ed})"

        try:
            try:
                r = answer_price_chat(
                    question=user_query,
                    project_root=price_project_root,
                    pipeline_path=price_pipeline_path,
                    reports_dir=price_reports_dir,
                    preds_csv=price_preds_csv,
                    ohlcv_dir=price_ohlcv_dir,
                    ds_dir=price_ds_dir,
                    model_dir=price_model_dir,
                    force_crawl=req.force_price,
                    log_fn=print,
                    # ✅ user-selected LLM for ANSWER
                    llm_provider=req.llm_provider,
                    llm_model=req.llm_model,
                )
            except TypeError:
                r = answer_price_chat(
                    question=user_query,
                    project_root=price_project_root,
                    pipeline_path=price_pipeline_path,
                    reports_dir=price_reports_dir,  # ✅ fixed typo
                    preds_csv=price_preds_csv,
                    ohlcv_dir=price_ohlcv_dir,
                    ds_dir=price_ds_dir,
                    model_dir=price_model_dir,
                    force_crawl=req.force_price,
                    log_fn=print,
                )
            r.trace = {**(r.trace or {}), "router_trace": trace_router}
            return ChatResponse(
                mode_used="price",
                answer=r.answer,
                price_symbol=r.symbol,
                price_start_date=r.start_date,
                price_end_date=r.end_date,
                price_report_path=r.report_path,
                sources=[],
                trace=r.trace,
            )
        except Exception as e:
            return ChatResponse(
                mode_used="price",
                answer=f"PRICE mode lỗi: {e}",
                sources=[],
                trace={"error": str(e), "router_trace": trace_router},
            )

    # -------- NEWS --------
    if mode_used == "news":
        user_query = msg

        # ✅ For market queries, force symbol MARKET unless user explicitly set a ticker
        if _is_market_query(msg):
            sym = (req.symbol or "MARKET").strip().upper()
        else:
            sym = (req.symbol or llm_symbol or "").strip().upper()

        if sym:
            user_query = f"{sym} - {user_query}"

        sd = req.start_date or llm_start
        ed = req.end_date or llm_end
        if sd and ed:
            user_query = f"{user_query} ({sd} to {ed})"

        try:
            try:
                result = answer_news_chat(
                    user_query=user_query,
                    model_dir=model_dir,
                    data_dir=news_data_dir,
                    fetch_content=req.fetch_content,
                    force_crawl=req.force_crawl,
                    top_k=req.top_k,
                    # ✅ user-selected LLM for ANSWER
                    llm_provider=req.llm_provider,
                    llm_model=req.llm_model,
                )
            except TypeError:
                result = answer_news_chat(
                    user_query=user_query,
                    model_dir=model_dir,
                    data_dir=news_data_dir,
                    fetch_content=req.fetch_content,
                    force_crawl=req.force_crawl,
                    top_k=req.top_k,
                )
            result.trace = {**(result.trace or {}), "router_trace": trace_router}
            return ChatResponse(
                mode_used="news",
                answer=result.answer,
                symbol=result.symbol,
                start_date=result.start_date,
                end_date=result.end_date,
                sources=[
                    SourceItem(
                        title=s.title,
                        url=s.url,
                        source=s.source,
                        published_at=s.published_at,
                        sentiment=s.sentiment,
                    )
                    for s in result.sources
                ],
                trace=result.trace,
            )
        except Exception as e:
            return ChatResponse(
                mode_used="news",
                answer=f"NEWS mode lỗi: {e}",
                sources=[],
                trace={"error": str(e), "router_trace": trace_router},
            )

    # -------- BCTC --------
    if mode_used == "bctc":
        b_sym = (req.bctc_symbol or req.symbol or llm_symbol or _extract_vn30_ticker(msg) or "").strip().upper()
        b_year = req.bctc_year if req.bctc_year is not None else llm_year
        b_per = (req.bctc_period or (llm_period or "")).strip().upper()

        m = msg
        if b_sym:
            m = f"{b_sym} - {m}"
        if b_year and b_per:
            m = f"{m} ({b_year} {b_per})"
        elif b_year and not b_per:
            m = f"{m} ({b_year})"
        elif b_per and not b_year:
            m = f"{m} ({b_per})"

        try:
            try:
                r = answer_bctc_chat(
                    user_query=m,
                    data_dir=bctc_data_dir,
                    state_path=vietstock_state_path,
                    headless=req.headless,
                    force_refresh=req.force_refresh,
                    report_mode=req.report_mode,
                    # ✅ user-selected LLM for ANSWER
                    llm_provider=req.llm_provider,
                    llm_model=req.llm_model,
                )
            except TypeError:
                r = answer_bctc_chat(
                    user_query=m,
                    data_dir=bctc_data_dir,
                    state_path=vietstock_state_path,
                    headless=req.headless,
                    force_refresh=req.force_refresh,
                    report_mode=req.report_mode,
                )
            r.trace = {**(r.trace or {}), "router_trace": trace_router}
            return ChatResponse(
                mode_used="bctc",
                answer=r.answer,
                bctc_symbol=r.symbol,
                bctc_year=r.year,
                bctc_period=r.period,
                sources=[],
                trace=r.trace,
            )
        except Exception as e:
            err = str(e)
            return ChatResponse(
                mode_used="bctc",
                answer=(
                    "BCTC tool đang lỗi khi crawl/generate report.\n"
                    f"- Lỗi: {err}\n\n"
                    "Gợi ý:\n"
                    "- Kiểm tra VIETSTOCK_STATE_PATH (cookie/state) còn hiệu lực.\n"
                    "- Nếu cookie hết hạn: đăng nhập Vietstock lại và export lại vietstock_state.json.\n"
                ),
                bctc_symbol=b_sym or None,
                bctc_year=b_year,
                bctc_period=b_per or None,
                sources=[],
                trace={"error": err, "VIETSTOCK_STATE_PATH": vietstock_state_path, "router_trace": trace_router},
            )

    # -------- FINANCE QA --------
    try:
        r = answer_finance_qa(msg, llm_provider=req.llm_provider, llm_model=req.llm_model)
    except TypeError:
        r = answer_finance_qa(msg)
    r.trace = {**(r.trace or {}), "router_trace": trace_router}
    return ChatResponse(
        mode_used="finance_qa",
        answer=r.answer,
        sources=[],
        trace=r.trace,
    )


# --- ADD: SSE streaming endpoint /chat_stream ---
class _StdoutTee:
    """
    Tee stdout/stderr into a queue while still printing to terminal.
    Must behave like a file-like object (isatty/encoding/etc.) because
    some libs (rich/logging) call these methods on sys.stdout.
    """
    def __init__(self, q: "queue.Queue[str]", original):
        self.q = q
        self.original = original

    def write(self, s: str):
        try:
            self.original.write(s)
            self.original.flush()
        except Exception:
            pass

        # push only meaningful lines
        if s and s.strip():
            self.q.put(s.rstrip("\n"))

    def flush(self):
        try:
            self.original.flush()
        except Exception:
            pass

    # ---- pass-through methods/properties (critical) ----
    def isatty(self) -> bool:
        try:
            return bool(self.original.isatty())
        except Exception:
            return False

    @property
    def encoding(self):
        return getattr(self.original, "encoding", "utf-8")

    def fileno(self):
        try:
            return self.original.fileno()
        except Exception:
            raise OSError("fileno not supported")

    def readable(self) -> bool:
        try:
            return bool(self.original.readable())
        except Exception:
            return False

    def writable(self) -> bool:
        try:
            return bool(self.original.writable())
        except Exception:
            return True

    def seekable(self) -> bool:
        try:
            return bool(self.original.seekable())
        except Exception:
            return False

    def __getattr__(self, name: str):
        # fallback: delegate anything else to original
        return getattr(self.original, name)



@contextmanager
def capture_stdout_to_queue(q: "queue.Queue[str]"):
    old_out = sys.stdout
    old_err = sys.stderr
    sys.stdout = _StdoutTee(q, old_out)
    sys.stderr = _StdoutTee(q, old_err)
    try:
        yield
    finally:
        sys.stdout = old_out
        sys.stderr = old_err


def _sse(event: str, data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@app.post("/chat_stream")
def chat_stream(req: ChatRequest, request: Request):
    q: "queue.Queue[str]" = queue.Queue()
    done_flag = {"done": False}
    result_holder: Dict[str, Any] = {}

    def worker():
        try:
            q.put("[SSE] Worker started")
            q.put("__STAGE__:routing")

            with capture_stdout_to_queue(q):
                res: ChatResponse = chat(req)

            result_holder["ok"] = True
            result_holder["data"] = res.model_dump() if hasattr(res, "model_dump") else dict(res)
            q.put("__STAGE__:done")
        except Exception as e:
            result_holder["ok"] = False
            result_holder["error"] = str(e)
            q.put(f"__ERROR__:{e}")
        finally:
            done_flag["done"] = True
            q.put("[SSE] Worker finished")

    th = threading.Thread(target=worker, daemon=True)
    th.start()

    def gen():
        yield _sse("stage", {"stage": "connected"})

        last_stage = "connected"
        while True:
            if request.client is None:
                break

            try:
                line = q.get(timeout=0.25)
            except queue.Empty:
                if done_flag["done"]:
                    break
                yield _sse("ping", {"ts": datetime.utcnow().isoformat()})
                continue

            if line.startswith("__STAGE__:"):
                last_stage = line.split(":", 1)[1].strip()
                yield _sse("stage", {"stage": last_stage})
                continue

            if line.startswith("__ERROR__:"):
                err = line.split(":", 1)[1].strip()
                yield _sse("error", {"stage": last_stage, "error": err})
                continue

            yield _sse("log", {"line": line})

            if done_flag["done"] and q.empty():
                break

        if result_holder.get("ok"):
            yield _sse("result", result_holder["data"])
        else:
            yield _sse("error", {"stage": last_stage, "error": result_holder.get("error", "unknown error")})

    return StreamingResponse(gen(), media_type="text/event-stream")