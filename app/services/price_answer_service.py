# app/services/price_answer_service.py
from __future__ import annotations

import json
import re
import os
import glob
import math
import pandas as pd
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from app.tools.price_tool import ensure_price_report, read_price_report
from app.services.llm_gemini import llm_text


# -----------------------------
# Types
# -----------------------------
@dataclass
class PriceSource:
    title: str
    value: str


@dataclass
class PriceChatResult:
    answer: str
    symbol: str
    start_date: str
    end_date: str
    report_path: Optional[str]
    trace: Dict[str, Any]


# -----------------------------
# Helpers
# -----------------------------
def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())


def _parse_symbol_from_text(text: str) -> str:
    t = _norm(text).upper()
    m = re.findall(r"\b[A-Z]{3,5}\b", t)
    return m[0] if m else "MARKET"


def _try_parse_date_yyyy_mm_dd(s: str) -> Optional[date]:
    s = _norm(s)
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except Exception:
        return None


def _try_parse_date_dd_mm_yyyy(s: str) -> Optional[date]:
    s = _norm(s)
    try:
        return datetime.strptime(s, "%d/%m/%Y").date()
    except Exception:
        return None


def _shift_year_safe(d: date, years_delta: int) -> date:
    y = d.year + years_delta
    m = d.month
    day = d.day
    try:
        return date(y, m, day)
    except Exception:
        if m == 2 and day == 29:
            return date(y, 2, 28)
        if m == 12:
            first_next = date(y + 1, 1, 1)
        else:
            first_next = date(y, m + 1, 1)
        return first_next - timedelta(days=1)


def _parse_date_range_from_text(text: str) -> Tuple[date, date]:
    t = _norm(text).lower()
    today = date.today()

    dates: List[date] = []
    for token in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text):
        d = _try_parse_date_yyyy_mm_dd(token)
        if d:
            dates.append(d)
    for token in re.findall(r"\b\d{2}/\d{2}/\d{4}\b", text):
        d = _try_parse_date_dd_mm_yyyy(token)
        if d:
            dates.append(d)

    if len(dates) >= 2:
        d1, d2 = sorted(dates[:2])
        return d1, d2
    if len(dates) == 1:
        return dates[0], dates[0]

    # quarter
    m = re.search(r"\b(20\d{2})\s*q([1-4])\b", t) or re.search(r"\bq([1-4])\s*(20\d{2})\b", t)
    if m:
        if len(m.groups()) == 2:
            g1, g2 = m.group(1), m.group(2)
            if g1.startswith("20"):
                year = int(g1)
                q = int(g2)
            else:
                q = int(g1)
                year = int(g2)
            if q == 1:
                return date(year, 1, 1), date(year, 3, 31)
            if q == 2:
                return date(year, 4, 1), date(year, 6, 30)
            if q == 3:
                return date(year, 7, 1), date(year, 9, 30)
            if q == 4:
                return date(year, 10, 1), date(year, 12, 31)

    m2 = re.search(r"\bquý\s*([1-4])\s*(20\d{2})\b", t) or re.search(r"\bquy\s*([1-4])\s*(20\d{2})\b", t)
    if m2:
        q = int(m2.group(1))
        year = int(m2.group(2))
        if q == 1:
            return date(year, 1, 1), date(year, 3, 31)
        if q == 2:
            return date(year, 4, 1), date(year, 6, 30)
        if q == 3:
            return date(year, 7, 1), date(year, 9, 30)
        if q == 4:
            return date(year, 10, 1), date(year, 12, 31)

    # year
    my = (
        re.search(r"\bnăm\s*(20\d{2})\b", t)
        or re.search(r"\bnam\s*(20\d{2})\b", t)
        or re.search(r"\byear\s*(20\d{2})\b", t)
        or re.search(r"\bfy\s*(20\d{2})\b", t)
        or re.search(r"\bfiscal\s*year\s*(20\d{2})\b", t)
    )
    if my:
        y = int(my.group(1))
        return date(y, 1, 1), date(y, 12, 31)

    my2 = re.search(r"\b(20\d{2})\b", t)
    if my2 and any(k in t for k in ["trong năm", "của năm", "nam", "năm", "year", "fy"]):
        y = int(my2.group(1))
        return date(y, 1, 1), date(y, 12, 31)

    # relative
    if "hôm nay" in t:
        return today, today

    if "tuần này" in t or "7 ngày" in t or "7 ngay" in t:
        return today - timedelta(days=7), today

    if ("tháng này" in t) or re.search(r"\b(1\s*tháng|30\s*ngày)\b", t):
        return today - timedelta(days=30), today

    if ("quý này" in t) or ("quy nay" in t) or re.search(r"\b(1\s*quý|1\s*quy|90\s*ngày|3\s*tháng)\b", t):
        return today - timedelta(days=90), today

    m_years = (
        re.search(r"\b(\d{1,2})\s*(năm|nam)\s*(qua|gần đây|gan day|trở lại|tro lai)\b", t)
        or re.search(r"\blast\s*(\d{1,2})\s*years?\b", t)
        or re.search(r"\b(\d{1,2})\s*years?\s*(ago|back)\b", t)
    )
    if m_years:
        n = int(m_years.group(1))
        start = _shift_year_safe(today, -n)
        return start, today

    m_y = re.search(r"\b(\d{1,2})\s*(y|yr|yrs|year)\b", t)
    if m_y and any(k in t for k in ["qua", "gần", "last", "past", "trong"]):
        n = int(m_y.group(1))
        start = _shift_year_safe(today, -n)
        return start, today

    return today - timedelta(days=30), today


# -----------------------------
# Horizon parsing + mapping (NEW)
# -----------------------------
def _parse_horizon_from_text(q: str) -> Optional[int]:
    """
    N phiên => N
    N tuần => N*5
    N tháng => N*21
    N quý => N*63
    N năm => N*252
    """
    t = _norm(q).lower()

    m = re.search(r"\b(\d{1,3})\s*(phiên|phien)\b", t)
    if m:
        return int(m.group(1))

    m = re.search(r"\b(\d{1,2})\s*(tuần|tuan)\b", t)
    if m:
        return int(m.group(1)) * 5

    m = re.search(r"\b(\d{1,2})\s*(tháng|thang)\b", t)
    if m:
        return int(m.group(1)) * 21

    # ✅ quý
    m = re.search(r"\b(\d{1,2})\s*(quý|quy)\b", t)
    if m:
        return int(m.group(1)) * 63

    m = re.search(r"\b(\d{1,2})\s*(năm|nam)\b", t)
    if m:
        return int(m.group(1)) * 252

    if "1 phiên" in t or "một phiên" in t:
        return 1
    if "1 tuần" in t or "một tuần" in t or "1 tuan" in t:
        return 5
    if "1 tháng" in t or "một tháng" in t or "1 thang" in t:
        return 21
    if "1 quý" in t or "một quý" in t or "1 quy" in t or "mot quy" in t:
        return 63
    if "1 năm" in t or "một năm" in t or "1 nam" in t:
        return 252

    return None


def _list_available_H(project_root: str, patchtst_models_dir: str, symbol: str, L: int = 60) -> List[int]:
    base = os.path.join(project_root, patchtst_models_dir, symbol.upper())
    if not os.path.isdir(base):
        return []
    hs: List[int] = []
    for p in glob.glob(os.path.join(base, f"patchtst_reg_L{L}_H*_v2.pt")):
        m = re.search(r"_H(\d+)_v2\.pt$", os.path.basename(p))
        if m:
            hs.append(int(m.group(1)))
    return sorted(set(hs))


def _pick_best_H(desired_h: int, available: List[int]) -> Optional[int]:
    if not available:
        return None
    if desired_h in available:
        return desired_h
    return min(available, key=lambda h: (abs(h - desired_h), h))


# -----------------------------
# Cache file helpers
# -----------------------------
def _resolve_ohlcv_csv_path(project_root: str, ohlcv_dir: str, symbol: str) -> Optional[str]:
    root = project_root or "."
    sym = (symbol or "").upper().strip()

    cand = [
        os.path.join(root, ohlcv_dir, f"{sym}.csv"),
        os.path.join(root, ohlcv_dir, f"{sym.lower()}.csv"),
        os.path.join(root, ohlcv_dir, f"{sym.title()}.csv"),
    ]
    for p in cand:
        if p and os.path.exists(p):
            return p

    pattern = os.path.join(root, ohlcv_dir, f"*{sym}*.csv")
    hits = sorted(glob.glob(pattern))
    if hits:
        return hits[0]

    pattern2 = os.path.join(root, ohlcv_dir, "*.csv")
    for p in sorted(glob.glob(pattern2)):
        base = os.path.splitext(os.path.basename(p))[0].upper()
        if base == sym:
            return p
    return None


def _build_price_line_chart_payload(
    symbol: str,
    df_daily: pd.DataFrame,
    start_d: date,
    end_d: date,
    *,
    max_points: int = 120,
) -> Dict[str, Any]:
    if df_daily is None or df_daily.empty:
        return {
            "type": "line",
            "title": f"{symbol} close price",
            "x": "date",
            "y": "close",
            "start": start_d.isoformat(),
            "end": end_d.isoformat(),
            "freq": None,
            "data": [],
        }

    dff = df_daily.copy()
    dff = dff[(dff["date"].dt.date >= start_d) & (dff["date"].dt.date <= end_d)]
    dff = dff.dropna(subset=["date", "close"]).sort_values("date")

    if dff.empty:
        return {
            "type": "line",
            "title": f"{symbol} close price",
            "x": "date",
            "y": "close",
            "start": start_d.isoformat(),
            "end": end_d.isoformat(),
            "freq": None,
            "data": [],
        }

    freq_used = "D"
    if len(dff) > max_points:
        dff = dff.set_index("date")[["close"]].resample("W").last().dropna().reset_index()
        freq_used = "W"
    if len(dff) > max_points:
        dff = dff.set_index("date")[["close"]].resample("M").last().dropna().reset_index()
        freq_used = "M"

    data = [{"date": dt.strftime("%Y-%m-%d"), "close": float(px)} for dt, px in zip(dff["date"], dff["close"])]

    return {
        "type": "line",
        "title": f"Dao động giá đóng cửa {symbol} ({start_d.isoformat()} → {end_d.isoformat()})",
        "x": "date",
        "y": "close",
        "start": start_d.isoformat(),
        "end": end_d.isoformat(),
        "freq": freq_used,
        "data": data,
    }


# --- Table intent ---
_PRICE_TABLE_HINTS = [
    "bảng dao động",
    "bang dao dong",
    "bảng biến động",
    "bang bien dong",
    "bảng giá",
    "bang gia",
    "dao động giá",
    "dao dong gia",
    "biến động giá",
    "bien dong gia",
    "giá đang như nào",
    "gia dang nhu nao",
    "giá đang như thế nào",
    "gia dang nhu the nao",
    "giá hiện tại như nào",
    "gia hien tai nhu nao",
    "giá hiện tại như thế nào",
    "gia hien tai nhu the nao",
    "bảng tổng hợp",
    "bang tong hop",
    "tổng hợp giá",
    "tong hop gia",
    "bảng tổng hợp giá",
    "bang tong hop gia",
]


def _wants_price_table(q: str) -> bool:
    ql = _norm(q).lower()
    if any(k in ql for k in _PRICE_TABLE_HINTS):
        return True
    if ("bảng" in ql or "bang" in ql) and ("giá" in ql or "gia" in ql):
        return True
    if "giá" in ql or "gia" in ql:
        if any(kw in ql for kw in ["như nào", "nhu nao", "thế nào", "the nao", "ra sao", "hiện tại", "hien tai", "đang", "dang"]):
            return True
    return False


def _pick_table_freq(q: str, start_d: date, end_d: date) -> str:
    ql = _norm(q).lower()
    if "theo ngày" in ql or "daily" in ql:
        return "D"
    if "theo tuần" in ql or "weekly" in ql:
        return "W"
    if "theo tháng" in ql or "monthly" in ql:
        return "M"
    span = (end_d - start_d).days
    if span <= 45:
        return "D"
    if span <= 180:
        return "W"
    return "M"


def _resample_ohlcv(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    d = df.set_index("date")
    out = d.resample(freq).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    out = out.reset_index()
    out["pct_change"] = out["close"].pct_change() * 100.0
    return out


def _df_to_markdown_simple(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "(no data)"
    cols = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(str(c) for c in cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            vals.append("" if (pd.isna(v)) else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _format_table(df: pd.DataFrame, max_rows: int = 60) -> str:
    show = df.tail(max_rows).copy()
    show["date"] = pd.to_datetime(show["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    for c in ["open", "high", "low", "close"]:
        if c in show.columns:
            show[c] = pd.to_numeric(show[c], errors="coerce").map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    if "pct_change" in show.columns:
        show["pct_change"] = pd.to_numeric(show["pct_change"], errors="coerce").map(lambda x: "" if pd.isna(x) else f"{x:.2f}%")
    if "volume" in show.columns:
        show["volume"] = pd.to_numeric(show["volume"], errors="coerce").map(lambda x: "" if pd.isna(x) else f"{int(x):,}")
    return _df_to_markdown_simple(show)


def _compute_summary(df_daily: pd.DataFrame) -> Dict[str, Any]:
    close = df_daily["close"]
    start_close = float(close.iloc[0])
    end_close = float(close.iloc[-1])
    ret_pct = (end_close / start_close - 1.0) * 100.0 if start_close != 0 else 0.0
    hi = float(df_daily["high"].max())
    lo = float(df_daily["low"].min())
    range_pct = (hi / lo - 1.0) * 100.0 if lo != 0 else 0.0
    return {
        "start": df_daily["date"].iloc[0].date().isoformat(),
        "end": df_daily["date"].iloc[-1].date().isoformat(),
        "start_close": start_close,
        "end_close": end_close,
        "ret_pct": ret_pct,
        "high": hi,
        "low": lo,
        "range_pct": range_pct,
    }


def _build_price_table_answer(symbol: str, df_daily: pd.DataFrame, start_d: date, end_d: date, freq: str) -> str:
    summary = _compute_summary(df_daily)
    table_df = _resample_ohlcv(df_daily, freq=freq)
    freq_label = {"D": "theo ngày", "W": "theo tuần", "M": "theo tháng"}.get(freq, freq)

    header = (
        f"Bảng dao động giá **{symbol}** ({summary['start']} → {summary['end']}) — {freq_label}\n\n"
        f"- Giá đầu kỳ (close): **{summary['start_close']:.2f}**\n"
        f"- Giá gần nhất (close): **{summary['end_close']:.2f}**\n"
        f"- Lợi suất trong kỳ: **{summary['ret_pct']:+.2f}%**\n"
        f"- Cao nhất/Thấp nhất: **{summary['high']:.2f} / {summary['low']:.2f}** (biên độ **{summary['range_pct']:.2f}%**)\n\n"
    )
    table = _format_table(table_df, max_rows=60)
    footer = f"\n\nNguồn: OHLCV CSV cache (data/price/ohlcv/raw/{symbol}.csv).\nLưu ý: Đây là tổng hợp dữ liệu và không phải khuyến nghị đầu tư."
    return header + table + footer


def _pick(obj: Dict[str, Any], path: str, default=None):
    cur: Any = obj
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def _fmt_num(x: Any, nd: int = 2) -> str:
    if x is None or x == "":
        return "N/A"
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def _pct_from_pctvalue(x: Any, nd: int = 2) -> str:
    if x is None or x == "":
        return "N/A"
    try:
        return f"{float(x):.{nd}f}%"
    except Exception:
        return str(x)


def _prob_to_pct(x: Any, nd: int = 1) -> str:
    if x is None or x == "":
        return "N/A"
    try:
        return f"{float(x) * 100:.{nd}f}%"
    except Exception:
        return str(x)


def _safe_float(x: Any) -> Optional[float]:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except Exception:
        return None


def _pred_close_from_logret(close_t: Optional[float], logret: Optional[float]) -> Optional[float]:
    if close_t is None or logret is None:
        return None
    try:
        return float(close_t) * float(math.exp(float(logret)))
    except Exception:
        return None


def _pred_close_from_ratio(close_t: Optional[float], pred_return_ratio: Optional[float]) -> Optional[float]:
    if close_t is None or pred_return_ratio is None:
        return None
    try:
        return float(close_t) * (1.0 + float(pred_return_ratio))
    except Exception:
        return None


def _fmt_price(x: Optional[float]) -> str:
    return "N/A" if x is None else f"{x:,.2f}"


def _read_latest_close_from_csv(project_root: str, ohlcv_dir: str, symbol: str) -> Optional[Dict[str, Any]]:
    sym = (symbol or "").upper().strip()
    base = os.path.join(project_root, ohlcv_dir)
    cand = os.path.join(base, f"{sym}.csv")
    if not os.path.exists(cand):
        hits = sorted(glob.glob(os.path.join(base, f"{sym}*.csv")))
        cand = hits[0] if hits else ""
    if not cand or not os.path.exists(cand):
        return None

    try:
        df = pd.read_csv(cand)
    except Exception:
        return None
    if df.empty:
        return None

    cols = {c.lower(): c for c in df.columns}
    date_col = cols.get("date") or cols.get("datetime") or cols.get("time")
    close_col = cols.get("close") or cols.get("adj_close") or cols.get("adjclose")
    open_col = cols.get("open")
    high_col = cols.get("high")
    low_col = cols.get("low")
    vol_col = cols.get("volume") or cols.get("vol")

    if not date_col or not close_col:
        return None

    try:
        dser = pd.to_datetime(df[date_col], errors="coerce")
        df = df.assign(_dt=dser)
        df = df.dropna(subset=["_dt"]).sort_values("_dt")
    except Exception:
        return None
    if df.empty:
        return None

    last = df.iloc[-1]

    def _get(col):
        if not col:
            return None
        try:
            v = last[col]
            if pd.isna(v):
                return None
            return float(v)
        except Exception:
            return None

    return {
        "date": last["_dt"].date().isoformat(),
        "close": _get(close_col),
        "open": _get(open_col),
        "high": _get(high_col),
        "low": _get(low_col),
        "volume": _get(vol_col),
    }


def _route_question_type(q: str) -> str:
    t = _norm(q).lower()
    if any(k in t for k in ["tín hiệu", "tin hieu", "signal", "lstm", "dự báo", "du bao", "forecast", "xác suất", "xac suat", "prob", "patchtst"]):
        return "signal"
    if any(k in t for k in ["rủi ro", "rui ro", "drawdown", "biến động", "bien dong", "volatility", "sharpe", "risk", "atr"]):
        return "risk"
    if any(k in t for k in ["rsi", "macd", "ma", "ema", "bollinger", "kỹ thuật", "ky thuat", "technical"]):
        return "technical"
    if any(k in t for k in ["thanh khoản", "thanh khoan", "khối lượng", "khoi luong", "volume", "value"]):
        return "liquidity"
    return "overview_all"


def _wants_forecast_price(q: str) -> bool:
    t = _norm(q).lower()
    keys = [
        "dự đoán",
        "du doan",
        "dự báo",
        "du bao",
        "forecast",
        "tương lai",
        "tuong lai",
        "mục tiêu",
        "muc tieu",
        "next",
        "tiếp theo",
        "tiep theo",
        "phiên",
        "phien",
        "tuần",
        "tuan",
        "tháng",
        "thang",
        "quý",
        "quy",
        "năm",
        "nam",
    ]
    return any(k in t for k in keys)


def _facts_to_context(facts: List[PriceSource]) -> str:
    return "\n".join([f"- {f.title}: {f.value}" for f in facts])


def _build_facts(report: Dict[str, Any]) -> List[PriceSource]:
    facts: List[PriceSource] = []

    sym = _norm(report.get("symbol", ""))
    period_tag = _norm(_pick(report, "period.tag", ""))
    start = _norm(_pick(report, "period.start", ""))
    end = _norm(_pick(report, "period.end", ""))

    facts.append(PriceSource("Mã", sym))
    facts.append(PriceSource("Giai đoạn", f"{period_tag} ({start} → {end})"))

    trend_rule = _pick(report, "summary.trend_rule", None)
    if trend_rule is not None:
        facts.append(PriceSource("Xu hướng", _norm(trend_rule)))

    pt = _pick(report, "patchtst_forecast", None)
    if isinstance(pt, dict) and pt:
        if pt.get("horizon") is not None:
            facts.append(PriceSource("PatchTST horizon (H phiên)", _norm(pt.get("horizon"))))
        if pt.get("pred_return_pct") is not None:
            facts.append(PriceSource("PatchTST dự báo lợi suất (H phiên)", _pct_from_pctvalue(pt.get("pred_return_pct"))))
        if pt.get("signal") is not None:
            facts.append(PriceSource("PatchTST tín hiệu", _norm(pt.get("signal"))))
        if pt.get("asof_date") is not None:
            facts.append(PriceSource("PatchTST asof_date", _norm(pt.get("asof_date"))))
        pred_close = _safe_float(pt.get("pred_close"))
        if pred_close is not None:
            facts.append(PriceSource("PatchTST giá close dự đoán (H phiên)", _fmt_price(pred_close)))

    return facts


def _wants_detailed_form(q: str) -> bool:
    t = _norm(q).lower()
    keywords = [
        "chi tiết",
        "chi tiet",
        "đầy đủ",
        "day du",
        "đưa hết",
        "dua het",
        "tất cả",
        "tat ca",
        "form",
        "report",
        "phân tích chi tiết",
        "phan tich chi tiet",
    ]
    return any(k in t for k in keywords)


def _strip_unwanted_form(text: str) -> str:
    t = text.strip()
    t = re.sub(r"\n\(B\)[\s\S]*$", "", t).strip()
    t = re.sub(r"^\(A\)\s*", "", t).strip()
    return t


def _build_prompt_v3(user_question: str, report: Dict[str, Any], facts: List[PriceSource]) -> str:
    """Build an LLM prompt for PRICE mode.

    Goal: make the model answer in a natural, conversational Vietnamese tone while staying
    strictly grounded in provided FACTS.
    """
    sym = _norm(report.get("symbol", ""))
    tag = _norm(_pick(report, "period.tag", ""))
    qtype = _route_question_type(user_question)
    want_detail = _wants_detailed_form(user_question)

    detail_rule = (
        "Chỉ khi (và chỉ khi) người dùng yêu cầu 'chi tiết/đầy đủ/form/tất cả' (hoặc khi thật sự cần để làm rõ), "
        "mới thêm phần **Chi tiết** dạng bullet (không dùng bảng markdown). "
        "Nếu không, trả lời gọn, tự nhiên như đang nói chuyện."
        if not want_detail
        else "Người dùng có yêu cầu chi tiết: hãy thêm phần **Chi tiết** dạng bullet (không dùng bảng markdown)."
    )

    return f"""
Bạn là trợ lý phân tích **giá/kỹ thuật** cho chứng khoán VN30 (MODE = PRICE).

QUY TẮC BẮT BUỘC (không được vi phạm):
- Chỉ được dùng thông tin trong FACTS bên dưới. Không bịa số liệu, không suy đoán nếu không có dữ liệu.
- Không đưa khuyến nghị mua/bán chắc chắn. Tránh lời lẽ kích động.
- Không nhắc report path/trace/cache hay cấu trúc nội bộ hệ thống.

PHONG CÁCH TRẢ LỜI (để câu chữ tự nhiên hơn):
- Viết tiếng Việt như đang trả lời trong chat: ngắn gọn, mạch lạc, thân thiện.
- Ưu tiên 1–2 đoạn văn ngắn; hạn chế gạch đầu dòng nếu user không yêu cầu chi tiết.
- Giải thích theo ngôn ngữ đời thường trước, thuật ngữ (nếu có) để sau.
- Nếu thiếu dữ liệu trong FACTS để trả lời đúng ý user: nói thẳng là chưa có dữ liệu/không thấy trong report.

NGỮ CẢNH:
- Người dùng hỏi: {user_question}
- Mã: {sym}
- Giai đoạn report: {tag}
- Loại câu hỏi suy ra: {qtype}

FACTS (trích từ hệ thống):
{_facts_to_context(facts)}

YÊU CẦU NỘI DUNG:
- Trả lời trực tiếp đúng trọng tâm câu hỏi (khoảng 1–6 câu).
- Nếu có dự báo PatchTST/LSTM: luôn nêu rõ **dự báo H phiên**, và nêu **giá close dự đoán (H phiên)** nếu có trong FACTS.
- {detail_rule}
- Nếu có nhắc đến dự báo mô hình, thêm một câu nhắc rủi ro theo cách tự nhiên (for example: "Dự báo chỉ để tham khảo, không nên dùng một mình để ra quyết định.").

KẾT THÚC:
- Kết bằng một câu nhắc ngắn rằng đây là phân tích từ dữ liệu {tag} và không phải khuyến nghị đầu tư (có thể diễn đạt tự nhiên, không cần đúng y hệt từng chữ).
""".strip()


# -----------------------------
# Snapshot OHLCV helpers (NEW)
# -----------------------------
def _extract_ohlcv_fields_from_text(q: str) -> List[str]:
    """
    Rule-based extractor for requested fields (backup if LLM doesn't provide).
    """
    t = _norm(q).lower()
    fields: List[str] = []
    # keywords -> field
    if any(k in t for k in ["mở cửa", "mo cua", "open"]):
        fields.append("open")
    if any(k in t for k in ["cao nhất", "cao nhat", "high"]):
        fields.append("high")
    if any(k in t for k in ["thấp nhất", "thap nhat", "low"]):
        fields.append("low")
    if any(k in t for k in ["đóng cửa", "dong cua", "close"]):
        fields.append("close")
    if any(k in t for k in ["khối lượng", "khoi luong", "volume", "vol"]):
        fields.append("volume")

    # if question implies "giá hôm nay" but doesn't specify, default to close
    if not fields and any(k in t for k in ["hôm nay", "hom nay", "hiện tại", "hien tai", "mới nhất", "moi nhat", "đang", "dang"]):
        fields = ["close"]
    return list(dict.fromkeys(fields))  # unique preserve order


def _read_ohlcv_snapshot_from_csv(project_root: str, ohlcv_dir: str, symbol: str) -> Optional[Dict[str, Any]]:
    """
    Read the last available trading row from OHLCV CSV cache.
    Returns: {"date": "...", "open":..., "high":..., "low":..., "close":..., "volume":..., "csv_path": "..."}
    """
    px_path = _resolve_ohlcv_csv_path(project_root, ohlcv_dir, symbol)
    if not px_path or not os.path.exists(px_path):
        return None

    try:
        df = pd.read_csv(px_path)
    except Exception:
        return None
    if df is None or df.empty:
        return None

    cols = {c.lower(): c for c in df.columns}
    date_col = cols.get("date") or cols.get("datetime") or cols.get("time")
    if not date_col:
        return None

    # allow both cases: Open/High/Low/Close/Volume OR open/high/low/close/volume
    open_col = cols.get("open")
    high_col = cols.get("high")
    low_col = cols.get("low")
    close_col = cols.get("close") or cols.get("adj_close") or cols.get("adjclose")
    vol_col = cols.get("volume") or cols.get("vol")

    if not close_col:
        return None

    try:
        df["_dt"] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=["_dt"]).sort_values("_dt")
    except Exception:
        return None
    if df.empty:
        return None

    last = df.iloc[-1]

    def _get(col: Optional[str]) -> Optional[float]:
        if not col:
            return None
        try:
            v = last[col]
            if pd.isna(v):
                return None
            return float(v)
        except Exception:
            return None

    return {
        "date": last["_dt"].date().isoformat(),
        "open": _get(open_col),
        "high": _get(high_col),
        "low": _get(low_col),
        "close": _get(close_col),
        "volume": _get(vol_col),
        "csv_path": px_path,
    }


def _build_snapshot_answer(symbol: str, snap: Dict[str, Any], fields: List[str], asked_today: bool) -> str:
    label = {
        "open": "Mở cửa",
        "high": "Cao nhất",
        "low": "Thấp nhất",
        "close": "Đóng cửa",
        "volume": "Khối lượng",
    }
    d = _norm(snap.get("date", ""))

    # default fields
    if not fields:
        fields = ["open", "high", "low", "close", "volume"]

    lines: List[str] = []
    lines.append(f"OHLCV **{symbol}** (phiên mới nhất: **{d}**)")

    for f in fields:
        if f == "volume":
            v = snap.get("volume", None)
            if v is None:
                lines.append(f"- {label[f]}: **N/A**")
            else:
                try:
                    lines.append(f"- {label[f]}: **{int(float(v)):,}**")
                except Exception:
                    lines.append(f"- {label[f]}: **{v}**")
        else:
            v = snap.get(f, None)
            if v is None:
                lines.append(f"- {label.get(f, f)}: **N/A**")
            else:
                try:
                    lines.append(f"- {label.get(f, f)}: **{float(v):.2f}**")
                except Exception:
                    lines.append(f"- {label.get(f, f)}: **{v}**")

    if asked_today:
        try:
            today_iso = date.today().isoformat()
            if d and d < today_iso:
                lines.append(
                    f"\n*Ghi chú: hệ thống đã refresh nhưng dữ liệu mới nhất đang tới **{d}** "
                    f"(có thể hôm nay chưa có phiên hoặc phiên chưa đóng cửa).*"
                )
        except Exception:
            pass

    lines.append("\nLưu ý: Đây là tổng hợp dữ liệu và không phải khuyến nghị đầu tư.")
    return "\n".join(lines)


# -----------------------------
# LLM router (UPDATED - keep old behavior + add snapshot_ohlcv)
# -----------------------------
def _llm_route_mode(
    q: str,
    *,
    llm_provider: Optional[str],
    llm_model: Optional[str],
) -> Dict[str, Any]:
    """
    Ask LLM to decide:
      - mode: one of ["snapshot_ohlcv","table","forecast","analysis","report"]
      - refresh: bool (if snapshot/table, whether to refresh OHLCV cache first)
      - freq: optional one of ["D","W","M"] for table
      - fields: optional list of ohlcv fields for snapshot ["open","high","low","close","volume"]
      - asked_today: optional bool (user explicitly asks "today/current/latest")
    Return {} if cannot decide / parse.
    """
    if not llm_provider and not llm_model:
        return {}

    prompt = f"""
Bạn là bộ định tuyến (router) cho chatbot chứng khoán VN30. Chỉ trả lời đúng 1 dòng JSON.

Nhiệm vụ: dựa trên câu hỏi người dùng, chọn MODE phù hợp nhất:
- "snapshot_ohlcv": trả về đúng OHLCV của phiên mới nhất (1 ngày) theo các trường user hỏi (open/high/low/close/volume)
- "table": trả về bảng dao động giá OHLCV (nhiều ngày; có thể theo ngày/tuần/tháng)
- "forecast": trả về dự báo mô hình (for example PatchTST) nếu user hỏi tương lai/next N phiên/tuần/tháng/quý/năm
- "analysis": trả lời phân tích/giải thích dựa trên report facts (tự nhiên, ngắn gọn)
- "report": trả lời dạng chi tiết/đầy đủ (giống chế độ báo cáo, nhiều bullet hơn)

Quy tắc:
- Nếu user hỏi "hôm nay/hiện tại/mới nhất" kèm yêu cầu OHLCV (mở cửa/cao nhất/thấp nhất/đóng cửa/khối lượng) => ưu tiên "snapshot_ohlcv".
- refresh=true nếu cần cập nhật OHLCV cache trước khi trả lời "snapshot_ohlcv" hoặc "table".
- freq: chỉ set khi mode="table" và user nói rõ "theo ngày/theo tuần/theo tháng"; nếu không chắc để null.
- fields: chỉ set khi mode="snapshot_ohlcv"; mapping:
  "mở cửa"->open, "cao nhất"->high, "thấp nhất"->low, "đóng cửa"->close, "khối lượng/volume"->volume.
  Nếu user không chỉ rõ fields nhưng muốn giá hiện tại => dùng ["close"].

Câu hỏi: {q}

Schema JSON:
{{
  "mode": "snapshot_ohlcv|table|forecast|analysis|report",
  "refresh": true|false,
  "freq": "D|W|M|null",
  "fields": ["open","high","low","close","volume"] | null,
  "asked_today": true|false
}}
""".strip()

    try:
        out = llm_text(prompt, provider=llm_provider, model=llm_model).strip()
        m = re.search(r"\{.*\}", out, flags=re.S)
        if not m:
            return {}
        obj = json.loads(m.group(0))

        mode = str(obj.get("mode", "")).strip().lower()
        refresh = bool(obj.get("refresh", False))

        freq = obj.get("freq", None)
        if isinstance(freq, str):
            freq = freq.strip().upper()
        if freq not in ("D", "W", "M"):
            freq = None

        fields = obj.get("fields", None)
        if isinstance(fields, list):
            fields2: List[str] = []
            for x in fields:
                if isinstance(x, str):
                    xx = x.strip().lower()
                    if xx in ("open", "high", "low", "close", "volume"):
                        fields2.append(xx)
            fields = list(dict.fromkeys(fields2))
        else:
            fields = None

        asked_today = bool(obj.get("asked_today", False))

        if mode not in ("snapshot_ohlcv", "table", "forecast", "analysis", "report"):
            return {}

        return {"mode": mode, "refresh": refresh, "freq": freq, "fields": fields, "asked_today": asked_today}
    except Exception:
        return {}


# -----------------------------
# Main entry
# -----------------------------
def answer_price_chat(
    question: str,
    *,
    project_root: str = ".",
    pipeline_path: Optional[str] = None,
    preds_csv: Optional[str] = None,
    ds_dir: Optional[str] = None,
    model_dir: Optional[str] = None,
    reports_dir: str = "data/price/reports/price_json",
    ohlcv_dir: str = "data/price/ohlcv/raw",
    patchtst_models_dir: str = "models/PatchTST_V2",
    dataset_reg_v2_dir: str = "data/price/ohlcv/dataset_reg_v2",
    report_script_path: str = "app/sources/price/generate_ohlcv_report.py",
    force_crawl: bool = False,
    log_fn=print,
    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,
    **kwargs,
) -> PriceChatResult:
    _ = (pipeline_path, preds_csv, ds_dir, model_dir, kwargs)

    q = _norm(question)
    symbol = _parse_symbol_from_text(q)
    start_d, end_d = _parse_date_range_from_text(q)

    # LLM decides mode (extended)
    decision = _llm_route_mode(q, llm_provider=llm_provider, llm_model=llm_model)
    mode = decision.get("mode")  # snapshot_ohlcv|table|forecast|analysis|report|None

    want_snapshot = (mode == "snapshot_ohlcv")
    want_table = (mode == "table") or (mode is None and _wants_price_table(q))
    want_forecast = (mode == "forecast") or (mode is None and _wants_forecast_price(q))
    force_report_detail = (mode == "report")

    latest_px = _read_latest_close_from_csv(project_root, ohlcv_dir, symbol)

    # --- snapshot_ohlcv mode (NEW, does NOT remove old features) ---
    if want_snapshot:
        try:
            # refresh if LLM requests it (or if asked_today and no explicit refresh)
            do_refresh = bool(decision.get("refresh", False)) or bool(decision.get("asked_today", False))
            if do_refresh:
                try:
                    _ = ensure_price_report(
                        symbol=symbol,
                        start_date=(date.today() - timedelta(days=365)).isoformat(),
                        end_date=date.today().isoformat(),
                        reports_dir=reports_dir,
                        ohlcv_dir=ohlcv_dir,
                        patchtst_models_dir=patchtst_models_dir,
                        dataset_reg_v2_dir=dataset_reg_v2_dir,
                        force=True,
                        project_root=project_root,
                        report_script_path=report_script_path,
                        log_fn=log_fn,
                        H=5,
                    )
                except Exception:
                    pass

            snap = _read_ohlcv_snapshot_from_csv(project_root, ohlcv_dir, symbol)
            if not snap:
                return PriceChatResult(
                    answer=f"Mình chưa lấy được OHLCV cho **{symbol}** (không thấy file CSV hoặc thiếu cột).",
                    symbol=symbol,
                    start_date=start_d.isoformat(),
                    end_date=end_d.isoformat(),
                    report_path=None,
                    trace={"mode": "snapshot_ohlcv", "llm_decision": decision or None},
                )

            fields = decision.get("fields") or _extract_ohlcv_fields_from_text(q)
            asked_today = bool(decision.get("asked_today", False)) or any(
                k in q.lower() for k in ["hôm nay", "hom nay", "hiện tại", "hien tai", "mới nhất", "moi nhat", "now", "latest"]
            )

            ans = _build_snapshot_answer(symbol, snap, fields, asked_today=asked_today)
            return PriceChatResult(
                answer=ans,
                symbol=symbol,
                start_date=_norm(snap.get("date", start_d.isoformat())),
                end_date=_norm(snap.get("date", end_d.isoformat())),
                report_path=None,
                trace={
                    "mode": "snapshot_ohlcv",
                    "ohlcv_csv": snap.get("csv_path"),
                    "llm_decision": decision or None,
                },
            )
        except Exception:
            # if anything goes wrong, fall back to other behaviors
            pass

    # --- price table mode (LLM-controlled, existing) ---
    if want_table:
        try:
            # If LLM says refresh=true -> refresh cache before reading CSV table
            if decision.get("refresh", False):
                try:
                    _ = ensure_price_report(
                        symbol=symbol,
                        start_date=(date.today() - timedelta(days=365)).isoformat(),
                        end_date=date.today().isoformat(),
                        reports_dir=reports_dir,
                        ohlcv_dir=ohlcv_dir,
                        patchtst_models_dir=patchtst_models_dir,
                        dataset_reg_v2_dir=dataset_reg_v2_dir,
                        force=True,  # IMPORTANT: force refresh
                        project_root=project_root,
                        report_script_path=report_script_path,
                        log_fn=log_fn,
                        H=5,
                    )
                except Exception:
                    pass

            px_path = _resolve_ohlcv_csv_path(project_root, ohlcv_dir, symbol)
            if px_path and os.path.exists(px_path):
                df = pd.read_csv(px_path)

                cols = {c.lower(): c for c in df.columns}
                date_col = cols.get("date") or cols.get("datetime") or cols.get("time")
                open_col = cols.get("open")
                high_col = cols.get("high")
                low_col = cols.get("low")
                close_col = cols.get("close") or cols.get("adj_close") or cols.get("adjclose")
                vol_col = cols.get("volume") or cols.get("vol")

                if date_col and close_col:
                    out = pd.DataFrame()
                    out["date"] = pd.to_datetime(df[date_col], errors="coerce")
                    if open_col:
                        out["open"] = pd.to_numeric(df[open_col], errors="coerce")
                    if high_col:
                        out["high"] = pd.to_numeric(df[high_col], errors="coerce")
                    if low_col:
                        out["low"] = pd.to_numeric(df[low_col], errors="coerce")
                    out["close"] = pd.to_numeric(df[close_col], errors="coerce")
                    if vol_col:
                        out["volume"] = pd.to_numeric(df[vol_col], errors="coerce")

                    df2 = out.dropna(subset=["date"]).sort_values("date").drop_duplicates("date")
                    df2 = df2.dropna(subset=["close"])
                    if not df2.empty:
                        latest_trade_date = df2["date"].iloc[-1].date()
                        t_end = latest_trade_date
                        t_start = latest_trade_date - timedelta(days=90)
                        mask = (df2["date"].dt.date >= t_start) & (df2["date"].dt.date <= t_end)
                        df_r = df2.loc[mask].copy()
                        if df_r.empty:
                            df_r = df2.copy()
                            t_start = df_r["date"].iloc[0].date()
                            t_end = df_r["date"].iloc[-1].date()

                        # freq: LLM can override if specified; else heuristic
                        freq = decision.get("freq") or _pick_table_freq(q, t_start, t_end)

                        note = ""
                        if decision.get("refresh", False) and latest_trade_date < date.today():
                            note = (
                                f"\n\n*Ghi chú: hệ thống đã refresh nhưng dữ liệu mới nhất hiện tới "
                                f"**{latest_trade_date.isoformat()}** (có thể hôm nay chưa có phiên hoặc phiên chưa đóng cửa).*"
                            )

                        answer = _build_price_table_answer(symbol, df_r, t_start, t_end, freq=freq) + note
                        chart = _build_price_line_chart_payload(symbol, df2, t_start, t_end)
                        answer = answer + "\n\n(Đã đính kèm line chart 3 tháng trong trace['chart'] để UI hiển thị.)"
                        return PriceChatResult(
                            answer=answer,
                            symbol=symbol,
                            start_date=t_start.isoformat(),
                            end_date=t_end.isoformat(),
                            report_path=None,
                            trace={
                                "mode": "price_table",
                                "ohlcv_csv": px_path,
                                "chart": chart,
                                "llm_decision": decision or None,
                            },
                        )
        except Exception:
            pass

    # --- horizon mapping (existing) ---
    desired_h = _parse_horizon_from_text(q)  # e.g. 1 quý => 63
    available_H = _list_available_H(project_root, patchtst_models_dir, symbol, L=60)

    if desired_h is None:
        H_use = 5
        h_note = ""
    else:
        best = _pick_best_H(desired_h, available_H)
        if best is None:
            H_use = 5
            h_note = f"Không tìm thấy model PatchTST cho {symbol}. Dùng mặc định H=5."
        else:
            H_use = int(best)
            h_note = f"Bạn hỏi ~{desired_h} phiên, hệ thống dùng H={H_use} phiên gần nhất (model đã train)." if H_use != desired_h else ""

    # respects external flag (existing)
    force_used = bool(force_crawl)

    # --- ensure report with chosen H (existing) ---
    res = ensure_price_report(
        symbol=symbol,
        start_date=start_d.isoformat(),
        end_date=end_d.isoformat(),
        reports_dir=reports_dir,
        ohlcv_dir=ohlcv_dir,
        patchtst_models_dir=patchtst_models_dir,
        dataset_reg_v2_dir=dataset_reg_v2_dir,
        force=force_used,
        project_root=project_root,
        report_script_path=report_script_path,
        log_fn=log_fn,
        H=H_use,
    )

    report = read_price_report(res.report_path) if res.report_path else {}
    if not report:
        answer = (
            f"Mình chưa tạo được báo cáo giá cho **{symbol}** trong giai đoạn "
            f"{start_d.isoformat()} → {end_d.isoformat()}. "
            "Bạn thử đổi khoảng thời gian hoặc kiểm tra dữ liệu OHLCV/model PatchTST nhé."
        )
        return PriceChatResult(
            answer=answer,
            symbol=symbol,
            start_date=start_d.isoformat(),
            end_date=end_d.isoformat(),
            report_path=res.report_path,
            trace={"mode": "price", "H_use": H_use, "desired_h": desired_h, "available_H": available_H, "llm_decision": decision or None, **res.trace},
        )

    facts = _build_facts(report)

    # Add latest close (existing)
    latest_close = None
    latest_date = None
    if latest_px and latest_px.get("close") is not None:
        latest_close = float(latest_px["close"])
        latest_date = latest_px.get("date") or ""
        facts.insert(0, PriceSource("Giá đóng cửa gần nhất", f"{latest_close:.2f} (ngày {latest_date})"))

    # Month compare (RESTORED - existing)
    month_ago_close = None
    month_ago_date = None
    wants_month_compare = any(k in q.lower() for k in ["tháng trước", "thang truoc", "1 tháng", "1 thang", "30 ngày", "30 ngay"])
    if wants_month_compare:
        try:
            px_path = _resolve_ohlcv_csv_path(project_root, ohlcv_dir, symbol)
            if px_path and os.path.exists(px_path):
                df = pd.read_csv(px_path)
                if "date" in df.columns and "close" in df.columns:
                    df["date"] = pd.to_datetime(df["date"], errors="coerce")
                    df = df.dropna(subset=["date"]).sort_values("date")
                    df["close"] = pd.to_numeric(df["close"], errors="coerce")
                    df = df.dropna(subset=["close"])
                    if not df.empty:
                        target = pd.to_datetime(end_d - timedelta(days=30))
                        df2 = df[df["date"] <= target]
                        if not df2.empty:
                            row = df2.iloc[-1]
                            month_ago_close = float(row["close"])
                            month_ago_date = row["date"].date().isoformat()
                            facts.insert(1, PriceSource("Giá đóng cửa ~1 tháng trước", f"{month_ago_close:.2f} (ngày {month_ago_date})"))
        except Exception:
            pass

    if wants_month_compare and (latest_close is not None) and (month_ago_close is not None) and (not _wants_detailed_form(q)) and (not force_report_detail):
        diff = latest_close - month_ago_close
        pct = (diff / month_ago_close * 100.0) if month_ago_close != 0 else 0.0
        direction = "thấp hơn" if diff < 0 else ("cao hơn" if diff > 0 else "bằng")
        ans = (
            f"Giá đóng cửa gần nhất của **{symbol}** là **{latest_close:.2f}** (ngày {latest_date}).\n"
            f"Giá đóng cửa khoảng **1 tháng trước** là **{month_ago_close:.2f}** (ngày {month_ago_date}).\n"
            f"→ Hiện tại **{direction}** so với tháng trước: **{diff:+.2f}** ({pct:+.2f}%).\n\n"
            f"Nguồn: OHLCV CSV cache của hệ thống (data/price/ohlcv/raw/{symbol}.csv).\n"
            "Lưu ý: Đây là tổng hợp dữ liệu và không phải khuyến nghị đầu tư."
        )
        return PriceChatResult(
            answer=ans,
            symbol=res.symbol,
            start_date=res.start_date,
            end_date=res.end_date,
            report_path=res.report_path,
            trace={"mode": "price", "H_use": H_use, "desired_h": desired_h, "available_H": available_H, "llm_decision": decision or None, **res.trace},
        )

    # Forecast quick answer (LLM can force forecast) (existing)
    if want_forecast and (not _wants_detailed_form(q)) and (not force_report_detail):
        pt = _pick(report, "patchtst_forecast", None)
        if isinstance(pt, dict) and pt and pt.get("found", True):
            tag = _norm(_pick(report, "period.tag", "RANGE"))

            rep_h = None
            try:
                rep_h = int(pt.get("horizon")) if pt.get("horizon") is not None else None
            except Exception:
                rep_h = None

            pred_close = _safe_float(pt.get("pred_close"))
            close_t = _safe_float(pt.get("close_t"))
            pred_return_pct = _safe_float(pt.get("pred_return_pct"))
            pred_return_ratio = _safe_float(pt.get("pred_return"))
            pred_log_return = _safe_float(pt.get("pred_log_return"))
            asof = _norm(pt.get("asof_date", ""))

            if pred_close is None and close_t is not None and pred_return_ratio is not None:
                pred_close = _pred_close_from_ratio(close_t, pred_return_ratio)
                if pred_return_pct is None:
                    pred_return_pct = pred_return_ratio * 100.0

            if pred_close is None:
                pred_close = _pred_close_from_logret(close_t, pred_log_return)

            if pred_close is not None:
                lines = []
                lines.append(f"Dựa trên **PatchTST (dự báo {rep_h or 'H'} phiên)** cho **{symbol}**:")
                if h_note:
                    lines.append(f"- Ghi chú horizon: {h_note}")
                if asof:
                    lines.append(f"- Ngày gốc (asof): **{asof}**")
                if close_t is not None:
                    lines.append(f"- Close tại asof: **{_fmt_price(close_t)}**")
                lines.append(f"- ✅ **Giá close dự đoán ({rep_h or 'H'} phiên)**: **{_fmt_price(pred_close)}**")
                if pred_return_pct is not None:
                    lines.append(f"- Lợi suất dự đoán ({rep_h or 'H'} phiên): **{pred_return_pct:+.2f}%**")
                sig = _norm(pt.get("signal", ""))
                if sig:
                    lines.append(f"- Tín hiệu: **{sig}**")
                lines.append("")
                lines.append("Chỉ dùng tham khảo, không nên dùng một mình để quyết định đầu tư.")
                lines.append(f"Đây là phân tích từ dữ liệu {tag}, không phải khuyến nghị đầu tư.")
                return PriceChatResult(
                    answer="\n".join(lines),
                    symbol=res.symbol,
                    start_date=res.start_date,
                    end_date=res.end_date,
                    report_path=res.report_path,
                    trace={
                        "mode": "price",
                        "fast_path": "forecast_price",
                        "H_use": H_use,
                        "desired_h": desired_h,
                        "available_H": available_H,
                        "llm_decision": decision or None,
                        **res.trace,
                    },
                )

    # Default: LLM answer (analysis/report) (existing)
    prompt = _build_prompt_v3(q, report, facts)
    ans = llm_text(prompt, provider=llm_provider, model=llm_model).strip()

    # If report mode -> keep full; else keep old behavior (strip if not detailed)
    if (not force_report_detail) and (not _wants_detailed_form(q)):
        ans = _strip_unwanted_form(ans)

    return PriceChatResult(
        answer=ans,
        symbol=res.symbol,
        start_date=res.start_date,
        end_date=res.end_date,
        report_path=res.report_path,
        trace={"mode": "price", "H_use": H_use, "desired_h": desired_h, "available_H": available_H, "llm_decision": decision or None, **res.trace},
    )