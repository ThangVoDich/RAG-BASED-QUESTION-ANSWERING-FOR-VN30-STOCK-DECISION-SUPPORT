# -*- coding: utf-8 -*-
# app/services/bctc_answer_service.py
from __future__ import annotations

import json
import os
import re
import csv
import glob
import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Dict, Optional, Tuple, List

from app.tools.bctc_tool import ensure_bctc
from app.services.llm_gemini import llm_text

# -----------------------------
# Types
# -----------------------------
@dataclass
class BCTCChatResult:
    answer: str
    symbol: str
    year: int
    period: str
    report_md_path: Optional[str]
    summary_json_path: Optional[str]
    trace: Dict[str, Any]


# -----------------------------
# Config
# -----------------------------
ALLOWED_PERIODS: List[str] = ["FY", "9M", "H1"]          # ONLY these
PREFERRED_PERIOD_ORDER: List[str] = ["FY", "9M", "H1"]   # search newest priority
LATEST_HINTS = [
    "mới nhất", "moi nhat", "gần nhất", "gan nhat", "hiện tại", "hien tai", "latest", "most recent"
]

# VN30 whitelist
VN30 = {
    "ACB","BCM","BID","BVH","CTG","FPT","GAS","GVR","HDB","HPG",
    "MBB","MSN","MWG","PLX","POW","SAB","SHB","SSB","SSI","STB",
    "TCB","TPB","VCB","VHM","VIC","VJC","VNM","VPB","VRE","VIB",
}

# tokens that are NOT tickers
STOP_TOKENS = {
    "BCTC","BCDKT","KQKD","LCTT","BCTT",
    "VN30","MARKET",
}


# -----------------------------
# Utils
# -----------------------------
def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())




def _fmt_vi_number(x: float, decimals: int = 2) -> str:
    """Vietnam-style formatting: thousands '.' and decimal ','"""
    s = f"{x:,.{decimals}f}"
    s = s.replace(",", "X").replace(".", ",").replace("X", ".")
    return s

def _fmt_vi_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")

def _try_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        try:
            return float(val)
        except Exception:
            return None
    s = _norm(val)
    if not s:
        return None
    s2 = s.replace(",", "").replace(" ", "")
    try:
        return float(s2)
    except Exception:
        return None

def _format_vnd_amount(val: Any, name_hint: str = "") -> str:
    """Format VND numeric into human-friendly Vietnamese units."""
    num = _try_float(val)
    if num is None:
        return _norm(val)

    if math.isnan(num) or math.isinf(num):
        return _norm(val)

    low = (name_hint or "").lower()
    if "eps" in low or "cổ phiếu" in low or "co phieu" in low:
        return f"{_fmt_vi_int(int(round(num)))} đồng/cp"

    sign = "-" if num < 0 else ""
    a = abs(num)

    if a >= 1e12:
        return f"{sign}{_fmt_vi_number(a/1e12, 2)} nghìn tỷ đồng"
    if a >= 1e9:
        return f"{sign}{_fmt_vi_number(a/1e9, 2)} tỷ đồng"
    if a >= 1e6:
        return f"{sign}{_fmt_vi_number(a/1e6, 2)} triệu đồng"

    return f"{sign}{_fmt_vi_int(int(round(a)))} đồng"

def _clean_name_and_code(name: str) -> Tuple[str, Optional[str]]:
    """Remove trailing 'MS' and split code like 'V.01' into (name, code)."""
    s = _norm(name)
    if not s:
        return "", None
    s = re.sub(r"(MS)\s*$", "", s).strip()
    m = re.search(r"^(.*?)([A-Z]{1,3}\.\d+(?:\.\d+)*)\s*$", s)
    if m and _norm(m.group(1)):
        return _norm(m.group(1)), _norm(m.group(2))
    return s, None

def _bctc_root(data_dir: str) -> str:
    """Return root folder containing per-symbol BCTC folders.

    Supports:
      - data_dir = ".../data"       -> root ".../data/bctc"
      - data_dir = ".../data/bctc"  -> root ".../data/bctc"
    """
    d = os.path.normpath(data_dir or "")
    if os.path.basename(d).lower() == "bctc":
        return d
    return os.path.join(d, "bctc")

def _find_bctc_folder(data_dir: str, symbol: str, year: int, period: str) -> str:
    """Locate the period folder for a symbol.

    Preferred (your structure): data/bctc/<SYMBOL>/<SYMBOL>_<YEAR>_<PERIOD>
    Legacy fallback:            data/bctc/<SYMBOL>/<YEAR>_<PERIOD>

    Also supports data_dir being either ".../data" or ".../data/bctc".
    """
    symbol = (symbol or "").upper().strip()
    period = (period or "").upper().strip()

    root = _bctc_root(data_dir)
    base = os.path.join(root, symbol)

    p1 = os.path.join(base, f"{symbol}_{int(year)}_{period}")
    if os.path.isdir(p1):
        return p1

    p2 = os.path.join(base, f"{int(year)}_{period}")
    if os.path.isdir(p2):
        return p2

    if os.path.isdir(base):
        hits = sorted(glob.glob(os.path.join(base, f"*{int(year)}*{period}*")))
        for h in hits:
            if os.path.isdir(h):
                return h

    return p1  # default

def _find_financial_statement_jsonl(data_dir: str, symbol: str, year: int, period: str) -> Optional[str]:
    folder = _find_bctc_folder(data_dir, symbol, year, period)
    p = os.path.join(folder, f"{symbol.upper()}_financial_statement.jsonl")
    if os.path.exists(p):
        return p
    hits = sorted(glob.glob(os.path.join(folder, "*_financial_statement.jsonl")))
    return hits[0] if hits else None

def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    if not path or not os.path.exists(path):
        return []
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out

def _render_full_bctc_from_jsonl(records: List[Dict[str, Any]], symbol: str, year: int, period: str) -> Tuple[str, Optional[str]]:
    """Render full statements from jsonl as clean bullets with friendly units."""
    symbol = symbol.upper()
    period = (period or "").upper()

    def pick_stmt(keys: List[str]) -> Optional[Dict[str, Any]]:
        for r in records:
            st = str(r.get("statement_type") or r.get("type") or "").lower()
            if any(k in st for k in keys):
                return r
        return None

    bs = pick_stmt(["bcdkt", "balance"])
    is_ = pick_stmt(["kqkd", "income", "pnl", "profit"])
    cf = pick_stmt(["lctt", "cash"])

    url = None
    for r in [bs, is_, cf]:
        if not r:
            continue
        for k in ["filing_url", "attachment_url", "url", "source_url"]:
            v = r.get(k)
            if isinstance(v, str) and v.strip():
                url = v.strip()
                break
        if url:
            break

    META_PREFIXES = {
        "kỳ/năm", "trạng thái", "công ty kiểm toán", "ý kiến kiểm toán",
        "ngày công bố", "ngày ký", "ngày ky",
    }

    def items_to_lines(r: Optional[Dict[str, Any]]) -> List[str]:
        if not r:
            return ["(không có dữ liệu)"]
        items = r.get("items")
        if not isinstance(items, list):
            items = r.get("rows") if isinstance(r.get("rows"), list) else []
        lines: List[str] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            raw_name = it.get("name") or it.get("item") or it.get("line_item") or it.get("khoan_muc") or it.get("label") or ""
            name0 = _norm(raw_name)
            val = it.get("value")
            if val is None:
                for kk in ["current", "amount", "val", "value_vnd"]:
                    if kk in it:
                        val = it.get(kk)
                        break

            name, code = _clean_name_and_code(name0)
            low = name.lower()
            if any(low.startswith(p) for p in META_PREFIXES) and (_norm(val) == "" or val is None):
                continue

            val_s = _norm(val)
            val_fmt = _format_vnd_amount(val, name) if val_s != "" else ""

            if name and val_fmt:
                lines.append(f"- {name}{f' ({code})' if code else ''}: {val_fmt}")
            elif name:
                lines.append(f"- {name}")
            elif val_fmt:
                lines.append(f"- {val_fmt}")
        return lines or ["(không có dữ liệu)"]
    title = f"BCTC hợp nhất – {symbol} – {period}/{year}"
    out = [title, "", "1) Bảng cân đối kế toán (BCDKT)"] + items_to_lines(bs) + ["", "2) Báo cáo kết quả kinh doanh (KQKD)"] + items_to_lines(is_) + ["", "3) Báo cáo lưu chuyển tiền tệ (LCTT)"] + items_to_lines(cf)
    return "\n".join(out).strip(), url

def _render_full_bctc_from_csvs(csvs: Dict[str, Optional[str]], symbol: str, year: int, period: str) -> str:
    """Fallback renderer from CSVs to clean bullets with friendly units."""
    def rows_to_lines(rows: List[Dict[str, Any]]) -> List[str]:
        if not rows:
            return ["(không có dữ liệu)"]
        cols = [c for c in rows[0].keys() if _norm(c)]
        if not cols:
            return ["(không có dữ liệu)"]
        name_col = cols[0]
        # try find numeric col
        val_col = None
        for c in cols[1:]:
            if any(k in c.lower() for k in ["value", "giá trị", "gia tri", "current", "amount"]):
                val_col = c
                break
        if val_col is None and len(cols) >= 2:
            val_col = cols[1]
        lines=[]
        for r in rows:
            name0=_norm(r.get(name_col,"")) or ""
            val=r.get(val_col,"") if val_col else ""
            name, code = _clean_name_and_code(name0)
            val_fmt = _format_vnd_amount(val, name) if _norm(val)!="" else ""
            if name and val_fmt:
                lines.append(f"- {name}{f' ({code})' if code else ''}: {val_fmt}")
            elif name:
                lines.append(f"- {name}")
        return lines or ["(không có dữ liệu)"]
    bcdkt_rows=_read_csv_as_rows(csvs.get("BCDKT") or "")
    kqkd_rows=_read_csv_as_rows(csvs.get("KQKD") or "")
    lctt_rows=_read_csv_as_rows(csvs.get("LCTT") or "")
    title=f"BCTC hợp nhất – {symbol.upper()} – {period.upper()}/{int(year)}"
    out=[title, "", "1) Bảng cân đối kế toán (BCDKT)"]+rows_to_lines(bcdkt_rows)+["", "2) Báo cáo kết quả kinh doanh (KQKD)"]+rows_to_lines(kqkd_rows)+["", "3) Báo cáo lưu chuyển tiền tệ (LCTT)"]+rows_to_lines(lctt_rows)
    return "\n".join(out).strip()

def _append_source_block(answer: str, source_name: str = "Vietstock", url: Optional[str] = None) -> str:
    answer = (answer or "").rstrip()
    lines = ["", "Nguồn dữ liệu", f"- Nguồn crawl: **{source_name}**"]
    if url:
        lines.append(f"- Link: {url}")
    return answer + "\n" + "\n".join(lines) + "\n"


def _is_future_request(year: int, period: str) -> bool:
    """
    Return True if the requested (year, period) is logically in the future
    compared to current date (server local time).
    Rule-of-thumb:
      - year > current year => future
      - year == current year:
          FY always considered not available yet (until year ends & published)
          9M available only after Sep
          H1 available only after Jun
    """
    now = datetime.now()
    cy = now.year
    cm = now.month
    p = (period or "").upper()

    if year > cy:
        return True
    if year < cy:
        return False

    # year == current year
    if p == "FY":
        return True
    if p == "9M":
        return cm < 10  # before Oct => 9M not reliably available
    if p == "H1":
        return cm < 7   # before Jul => H1 not reliably available
    return False


def _contains_latest_intent(q: str) -> bool:
    """
    Latest intent:
      - explicit: "mới nhất / hiện tại / latest ..."
      - implicit: user asks for "báo cáo tài chính / BCTC" + has ticker, but DOES NOT specify year -> treat as latest
    """
    t = _norm(q).lower()

    # explicit hints
    if any(h in t for h in LATEST_HINTS):
        return True

    # implicit "latest" for generic BCTC ask without year
    has_year = re.search(r"\b20\d{2}\b", t) is not None

    # common BCTC phrases
    has_bctc_phrase = any(
        k in t for k in [
            "báo cáo tài chính", "bao cao tai chinh", "bctc", "báo cáo tc", "bao cao tc"
        ]
    )

    # has vn30 ticker
    up = _norm(q).upper()
    toks = re.findall(r"\b[A-Z]{2,5}\b", up)
    has_ticker = any((tok in VN30) for tok in toks)

    # If user asks BCTC for a ticker but doesn't specify year -> assume they want newest
    if has_bctc_phrase and has_ticker and (not has_year):
        return True

    return False


def _safe_read_text(path: str) -> str:
    if not path or not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _safe_read_json(path: str) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _period_text(period: str) -> str:
    p = (period or "").upper()
    return {"FY": "Năm", "9M": "9 tháng đầu năm", "H1": "6 tháng đầu năm"}.get(p, p)


def _no_data_line(symbol: str, year: int, period: str) -> str:
    return f"- **{symbol} {_period_text(period)} {year}**: chưa có dữ liệu / chưa công bố."


def _normalize_period_to_allowed(raw: str) -> Tuple[str, Optional[str]]:
    """
    Convert user period into allowed set FY/9M/H1.
    Returns (period, note) where note is optional mapping note.
    """
    p = _norm(raw).upper()
    if not p:
        return "FY", None

    if p in ALLOWED_PERIODS:
        return p, None

    # map quarters to allowed periods (nếu user hỏi quý)
    if p == "Q4":
        return "FY", "Mapped Q4 -> FY (năm)."
    if p == "Q3":
        return "9M", "Mapped Q3 -> 9M (9 tháng)."
    if p == "Q2":
        return "H1", "Mapped Q2 -> H1 (6 tháng)."
    if p == "Q1":
        return "H1", "Mapped Q1 -> H1 (6 tháng) vì hệ thống chỉ hỗ trợ FY/H1/9M."

    return "FY", f"Unsupported period '{p}', fallback to FY."


def _parse_symbol(query: str) -> str:
    """
    Robust symbol parse:
    - Ignore STOP tokens like 'BCTC'
    - Prefer VN30 tickers if present
    - Fallback to first reasonable uppercase token
    """
    up = _norm(query).upper()
    toks = re.findall(r"\b[A-Z]{2,5}\b", up)

    for t in toks:
        if t in STOP_TOKENS:
            continue
        if t in VN30:
            return t

    for t in toks:
        if t not in STOP_TOKENS:
            return t

    return "FPT"


def _parse_year_period(query: str) -> Tuple[Optional[int], Optional[str]]:
    q = _norm(query)
    up = q.upper()

    # year
    y = None
    my = re.search(r"\b(20\d{2})\b", q)
    if my:
        y = int(my.group(1))

    # token first
    mp = re.search(r"\b(Q[1-4]|FY|H1|9M)\b", up)
    if mp:
        return y, mp.group(1)

    mp2 = re.search(r"(Q[1-4]|FY|H1|9M)", up)  # 2025H1, 2025Q3...
    if mp2:
        return y, mp2.group(1)

    low = q.lower()

    # H1: 6 months / half-year (handle "nửa" and the common typo "nữa")
    if re.search(r"(6\s*tháng|6\s*thang|6t|h1)", low):
        # prioritize phrases like "6 tháng đầu năm"
        return y, "H1"
    if re.search(r"(nửa\s*năm|nua\s*nam|nữa\s*năm|bán\s*niên|ban\s*nien)", low):
        return y, "H1"

    # 9M: 9 months
    if re.search(r"(9\s*tháng|9\s*thang|9m|9t|chín\s*tháng|chin\s*thang)", low):
        return y, "9M"

    # FY: full year
    if re.search(r"(cả\s*năm|ca\s*nam|nguyên\s*năm|nguyen\s*nam|full\s*year)", low):
        return y, "FY"

    return y, None


def _default_bctc_base_dir(data_dir: str, symbol: str, year: int, period: str) -> str:
    root = _bctc_root(data_dir)
    symbol = symbol.upper()
    period = period.upper()
    # prefer your current structure
    return os.path.join(root, symbol, f"{symbol}_{int(year)}_{period}")


def _is_cached_bundle(data_dir: str, symbol: str, year: int, period: str) -> bool:
    """Quick local check WITHOUT crawling: manifest.json + report.md + summary.json exist."""
    symbol = symbol.upper()
    period = period.upper()
    root = _bctc_root(data_dir)

    preferred = os.path.join(root, symbol, f"{symbol}_{int(year)}_{period}")
    legacy = os.path.join(root, symbol, f"{int(year)}_{period}")

    def check(dirpath: str) -> bool:
        manifest = os.path.join(dirpath, "manifest.json")
        report_md = os.path.join(dirpath, "_report", "report.md")
        summary_json = os.path.join(dirpath, "_report", "summary.json")
        return os.path.exists(manifest) and os.path.exists(report_md) and os.path.exists(summary_json)

    return check(preferred) or check(legacy)


def _resolve_latest_bctc(symbol: str, data_dir: str, lookback_years: int = 6) -> Tuple[int, str, Dict[str, Any]]:
    """
    Strategy:
      - try current year first
      - within a year, only try FY -> 9M -> H1
      - if cached exists, use immediately
      - else default to current year FY as starting point
    """
    cur_year = date.today().year
    trace = {
        "strategy": "latest",
        "cur_year": cur_year,
        "lookback_years": lookback_years,
        "allowed_periods": ALLOWED_PERIODS,
        "preferred_order": PREFERRED_PERIOD_ORDER,
        "cache_scan": [],
    }

    for y in range(cur_year, cur_year - lookback_years - 1, -1):
        for p in PREFERRED_PERIOD_ORDER:
            hit = _is_cached_bundle(data_dir, symbol, y, p)
            trace["cache_scan"].append({"year": y, "period": p, "cache_hit": hit})
            if hit:
                return y, p, trace

    return cur_year, "FY", trace


def _extract_key_metrics(summary: Dict[str, Any]) -> Dict[str, Any]:
    meta = summary.get("meta", {}) if isinstance(summary.get("meta"), dict) else {}
    ratios = summary.get("ratios", {}) if isinstance(summary.get("ratios"), dict) else {}

    keys = [
        "roe", "roa",
        "gross_margin", "net_margin",
        "debt_to_equity", "current_ratio",
        "interest_coverage",
        "cfo_to_pat", "cfo_to_pbt", "cfo_to_np",
    ]
    picked_ratios = {k: ratios[k] for k in keys if k in ratios}

    flags = summary.get("flags") if isinstance(summary.get("flags"), dict) else {}
    highlights = summary.get("highlights") if isinstance(summary.get("highlights"), list) else []

    return {
        "meta": meta,
        "picked_ratios": picked_ratios,
        "flags": flags,
        "highlights": highlights,
    }


# -----------------------------
# NEW: Prompt that answers user first, then shows a standard form
# -----------------------------
def _needs_full_bctc(user_query: str) -> bool:
    """
    Heuristic: user explicitly asks for full / entire statements.
    Only triggers FULL mode when user intent is clear.
    """
    q = _norm(user_query).lower()
    patterns = [
        r"\b(full|đầy đủ|day du|toàn bộ|toan bo|nguyên bảng|nguyen bang|in hết|in het|xuất hết|xuat het|liệt kê hết|liet ke het|tất cả khoản mục|tat ca khoan muc)\b",
        r"\b(bctc)\b.*\b(đầy đủ|toàn bộ|full)\b",
        r"\b(đầy đủ|toàn bộ|full)\b.*\b(bctc)\b",
    ]
    return any(re.search(p, q, flags=re.IGNORECASE) for p in patterns)


def _format_rows_plain(rows: List[Dict[str, Any]], max_rows: Optional[int] = None) -> str:
    """
    Format rows as plain text WITHOUT markdown tables and WITHOUT '|' characters.
    Each row becomes: "- <first_col>: <col2>=..., <col3>=..."
    """
    if not rows:
        return "(không có dữ liệu)"
    # pick column order from first row
    cols = [c for c in rows[0].keys() if _norm(c)]
    if not cols:
        return "(không có dữ liệu)"
    first_col = cols[0]
    other_cols = cols[1:]

    lines: List[str] = []
    n = len(rows) if max_rows is None else min(len(rows), max_rows)
    for i in range(n):
        r = rows[i]
        head = _norm(r.get(first_col, ""))
        if not head:
            head = f"Dòng {i+1}"
        parts = []
        for c in other_cols:
            v = r.get(c, "")
            v = _norm(v)
            if v == "":
                continue
            parts.append(f"{_norm(c)}={v}")
        if parts:
            lines.append(f"- {head}: " + ", ".join(parts))
        else:
            lines.append(f"- {head}")
    if max_rows is not None and len(rows) > max_rows:
        lines.append(f"... (còn {len(rows) - max_rows} dòng)")
    return "\n".join(lines)


def _read_csv_as_rows(csv_path: str) -> List[Dict[str, Any]]:
    if not csv_path or not os.path.exists(csv_path):
        return []
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # keep as-is, just store
            rows.append(row)
    return rows


def _find_bctc_csvs(data_dir: str, symbol: str, year: int, period: str) -> Dict[str, Optional[str]]:
    """
    Expected:
      data/bctc/<SYMBOL>/<YEAR>_<PERIOD>/<SYMBOL>_<YEAR>_<PERIOD>_BCDKT.csv
      ..._KQKD.csv
      ..._LCTT.csv
    Fallback: glob in the period folder.
    """
    period = (period or "").upper()
    folder = _find_bctc_folder(data_dir, symbol, year, period)
    key = f"{symbol}_{year}_{period}"
    candidates = {
        "BCDKT": os.path.join(folder, f"{key}_BCDKT.csv"),
        "KQKD": os.path.join(folder, f"{key}_KQKD.csv"),
        "LCTT": os.path.join(folder, f"{key}_LCTT.csv"),
    }

    out: Dict[str, Optional[str]] = {}
    for k, p in candidates.items():
        out[k] = p if os.path.exists(p) else None

    # fallback glob if missing
    if not out["BCDKT"] or not out["KQKD"] or not out["LCTT"]:
        if os.path.isdir(folder):
            for kind in ["BCDKT", "KQKD", "LCTT"]:
                if out.get(kind):
                    continue
                pat = os.path.join(folder, f"*_{kind}.csv")
                hits = sorted(glob.glob(pat))
                out[kind] = hits[0] if hits else None
    return out


def _build_bctc_prompt_answer(
    user_query: str,
    symbol: str,
    year: int,
    period: str,
    summary: Dict[str, Any],
    report_md_excerpt: str,
    period_note: Optional[str] = None,
) -> str:
    """
    Answer-first prompt. NO forced form. NO markdown tables.
    """
    compact = _extract_key_metrics(summary)

    excerpt = _norm(report_md_excerpt)
    if len(excerpt) > 1800:
        excerpt = excerpt[:1800].rstrip() + "..."

    note_line = f"Ghi chú kỳ: {period_note}\n" if period_note else ""

    return (
        "Bạn là trợ lý phân tích BCTC cho chứng khoán Việt Nam.\n"
        "Nhiệm vụ: trả lời đúng câu hỏi người dùng dựa trên dữ liệu được cung cấp.\n\n"
        "QUY TẮC BẮT BUỘC:\n"
        "- Chỉ dùng thông tin có trong dữ liệu; không bịa số liệu.\n"
        "- Nếu thiếu dữ liệu để kết luận: nói rõ thiếu gì.\n"
        "- KHÔNG xuất bảng markdown, KHÔNG dùng ký tự '|' trong output.\n"
        "- Trả lời gọn, dễ đọc, ưu tiên bullet.\n\n"
        f"NGỮ CẢNH: {symbol} {year}_{period}\n"
        f"{note_line}"
        f"CÂU HỎI: {user_query.strip()}\n\n"
        "DỮ LIỆU TÓM TẮT (summary.json - rút gọn):\n"
        f"{json.dumps(compact, ensure_ascii=False, indent=2)}\n\n"
        "TRÍCH ĐOẠN BÁO CÁO (report.md - có thể không đầy đủ):\n"
        f"{excerpt}\n\n"
        "YÊU CẦU OUTPUT:\n"
        "- Trả lời trực tiếp câu hỏi.\n"
        "- Nếu user muốn 'đầy đủ BCTC', hãy nói user cần yêu cầu rõ (FULL) (nhưng trong mode này bạn KHÔNG in full).\n"
    )


def _build_bctc_prompt_full(
    user_query: str,
    symbol: str,
    year: int,
    period: str,
    bcdkt_rows: List[Dict[str, Any]],
    kqkd_rows: List[Dict[str, Any]],
    lctt_rows: List[Dict[str, Any]],
    period_note: Optional[str] = None,
) -> str:
    """
    Full mode prompt: provide full statements in plain text lists (no markdown tables).
    """
    note_line = f"Ghi chú kỳ: {period_note}\n" if period_note else ""

    bcdkt_text = _format_rows_plain(bcdkt_rows)
    kqkd_text = _format_rows_plain(kqkd_rows)
    lctt_text = _format_rows_plain(lctt_rows)

    return (
        "Bạn là trợ lý trình bày BCTC cho chứng khoán Việt Nam.\n"
        "User yêu cầu xem ĐẦY ĐỦ BCTC, hãy xuất toàn bộ nội dung từ dữ liệu CSV được cung cấp.\n\n"
        "QUY TẮC BẮT BUỘC:\n"
        "- KHÔNG dùng bảng markdown, KHÔNG dùng ký tự '|' trong output.\n"
        "- Giữ nguyên số liệu theo dữ liệu.\n"
        "- Trình bày theo 3 phần rõ ràng: BCDKT, KQKD, LCTT.\n\n"
        f"NGỮ CẢNH: {symbol} {year}_{period}\n"
        f"{note_line}"
        f"CÂU HỎI: {user_query.strip()}\n\n"
        "DỮ LIỆU CSV (đã parse thành dòng):\n\n"
        "PHẦN 1) BẢNG CÂN ĐỐI KẾ TOÁN (BCDKT)\n"
        f"{bcdkt_text}\n\n"
        "PHẦN 2) BÁO CÁO KẾT QUẢ KINH DOANH (KQKD)\n"
        f"{kqkd_text}\n\n"
        "PHẦN 3) BÁO CÁO LƯU CHUYỂN TIỀN TỆ (LCTT)\n"
        f"{lctt_text}\n\n"
        "KẾT THÚC.\n"
    )


# -----------------------------
# Main entry
# -----------------------------
def answer_bctc_chat(
    user_query: str,
    data_dir: str,
    state_path: str,
    headless: bool = True,
    force_refresh: bool = False,
    report_mode: str = "auto",
    response_mode: str = "auto",
    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,
    latest_lookback_years: int = 6,
) -> BCTCChatResult:
    """
    BCTC chatbot:
    - If query implies "latest": try newest year first, ONLY FY/9M/H1. If missing -> inform user + fallback year-1.
    - Else: parse explicit year/period; if missing output -> inform user "chưa công bố".
    """
    q = _norm(user_query)
    symbol = _parse_symbol(q)

    explicit_year, explicit_period = _parse_year_period(q)
    period_note = None
    latest_intent = _contains_latest_intent(q)

    trace: Dict[str, Any] = {
        "service": "bctc_answer_service",
        "latest_intent": latest_intent,
        "explicit_year": explicit_year,
        "explicit_period": explicit_period,
        "allowed_periods": ALLOWED_PERIODS,
    }

    # -----------------------
    # Case 1: latest intent
    # -----------------------
    if latest_intent:
        start_year, _start_period, strat_trace = _resolve_latest_bctc(
            symbol=symbol,
            data_dir=data_dir,
            lookback_years=latest_lookback_years,
        )
        trace["latest_strategy"] = strat_trace

        missing_notes: List[str] = []
        resolved: Optional[Tuple[int, str, Any]] = None  # (year, period, res)

        for y in range(start_year, start_year - latest_lookback_years - 1, -1):
            for p in PREFERRED_PERIOD_ORDER:

                # FUTURE GUARD: nếu kỳ này vượt thời gian hiện tại -> không crawl
                if _is_future_request(y, p):
                    missing_notes.append(_no_data_line(symbol, y, p))
                    continue

                try:
                    res = ensure_bctc(
                        symbol=symbol,
                        year=y,
                        period=p,
                        data_dir=data_dir,
                        state_path=state_path,
                        headless=headless,
                        force_refresh=force_refresh,
                        report_mode=report_mode,
                        log_fn=print,
                    )

                    # If no summary -> treat as "not published / no data"
                    if not res.summary_json or not os.path.exists(res.summary_json):
                        missing_notes.append(_no_data_line(symbol, y, p))
                        continue

                    resolved = (y, p, res)
                    break

                except Exception as e:
                    trace.setdefault("latest_attempt_errors", []).append(
                        {"year": y, "period": p, "error": str(e)}
                    )
                    # vẫn báo user là chưa truy xuất được
                    missing_notes.append(_no_data_line(symbol, y, p) + " (không truy xuất được)")
                    continue

            if resolved:
                break

        # Found fallback
        if resolved:
            year, period, res = resolved
            summary_path = res.summary_json
            report_md_path = res.report_md

            summary = _safe_read_json(summary_path)
            report_md = _safe_read_text(report_md_path) if report_md_path else ""

            mode = (response_mode or "auto").lower()
            want_full = (mode == "full") or (mode == "auto" and _needs_full_bctc(user_query))
            if mode == "answer":
                want_full = False

            if want_full:
                csvs = _find_bctc_csvs(data_dir=data_dir, symbol=symbol, year=year, period=period)
                bcdkt_rows = _read_csv_as_rows(csvs.get("BCDKT") or "")
                kqkd_rows = _read_csv_as_rows(csvs.get("KQKD") or "")
                lctt_rows = _read_csv_as_rows(csvs.get("LCTT") or "")

                prompt = _build_bctc_prompt_full(
                    user_query=user_query,
                    symbol=symbol,
                    year=year,
                    period=period,
                    bcdkt_rows=bcdkt_rows,
                    kqkd_rows=kqkd_rows,
                    lctt_rows=lctt_rows,
                )
            else:
                prompt = _build_bctc_prompt_answer(
                    user_query=user_query,
                    symbol=symbol,
                    year=year,
                    period=period,
                    summary=summary,
                    report_md_excerpt=report_md,
                )

            if want_full:
                # Prefer JSONL full-schema; fallback to CSVs
                url = None
                jsonl_path = _find_financial_statement_jsonl(data_dir, symbol, year, period)
                if jsonl_path:
                    records = _read_jsonl(jsonl_path)
                    if records:
                        core_answer, url = _render_full_bctc_from_jsonl(records, symbol, year, period)
                    else:
                        core_answer = _render_full_bctc_from_csvs(_find_bctc_csvs(data_dir, symbol, year, period), symbol, year, period)
                else:
                    core_answer = _render_full_bctc_from_csvs(_find_bctc_csvs(data_dir, symbol, year, period), symbol, year, period)
                core_answer = _append_source_block(core_answer, url=url)
            else:
                core_answer = llm_text(prompt, provider=llm_provider, model=llm_model).strip()
                core_answer = _append_source_block(core_answer)

            preface = ""
            if missing_notes:
                preface = (
                    "Mình đã kiểm tra các kỳ **mới nhất**, nhưng một số kỳ **chưa có dữ liệu/chưa công bố**:\n"
                    + "\n".join(missing_notes[:8])
                    + "\n\n"
                    f"➡️ Mình sẽ dùng kỳ gần nhất có dữ liệu: **{symbol} {_period_text(period)} {year}**.\n\n"
                )

            answer = preface + core_answer

            trace.update(res.trace or {})
            trace["resolved_latest"] = {"year": year, "period": period}
            trace["missing_notes"] = missing_notes

            return BCTCChatResult(
                answer=answer,
                symbol=symbol,
                year=year,
                period=period,
                report_md_path=report_md_path,
                summary_json_path=summary_path,
                trace=trace,
            )

        # Nothing found at all
        answer = (
            f"Hiện tại **chưa có thông tin BCTC đã công bố** cho **{symbol}** "
            f"trong phạm vi {latest_lookback_years} năm gần đây (chỉ xét FY, 9M, H1).\n"
        )
        if missing_notes:
            answer += "\nMình đã thử các kỳ sau nhưng không có dữ liệu:\n" + "\n".join(missing_notes[:12])

        return BCTCChatResult(
            answer=answer,
            symbol=symbol,
            year=date.today().year,
            period="FY",
            report_md_path=None,
            summary_json_path=None,
            trace={**trace, "missing_notes": missing_notes},
        )

    # -----------------------
    # Case 2: explicit or normal query
    # -----------------------
    year = explicit_year if explicit_year else date.today().year
    period_raw = explicit_period if explicit_period else "FY"
    period, period_note = _normalize_period_to_allowed(period_raw)

    # FUTURE GUARD: nếu user hỏi kỳ vượt thời gian hiện tại -> trả luôn, không crawl
    if _is_future_request(year, period):
        return BCTCChatResult(
            answer=(
                f"**{symbol} {_period_text(period)} {year}** hiện **chưa có thông tin / chưa công bố** "
                "vì kỳ này đang vượt thời gian hiện tại.\n"
                "Bạn có thể thử:\n"
                "- hỏi kỳ gần hơn (lùi 1 năm)\n"
                "- hoặc hỏi **BCTC mới nhất** để mình tự tìm kỳ gần nhất có dữ liệu.\n"
            ),
            symbol=symbol,
            year=year,
            period=period,
            report_md_path=None,
            summary_json_path=None,
            trace={**trace, "future_guard": True},
        )

    res = ensure_bctc(
        symbol=symbol,
        year=year,
        period=period,
        data_dir=data_dir,
        state_path=state_path,
        headless=headless,
        force_refresh=force_refresh,
        report_mode=report_mode,
        log_fn=print,
    )

    # Nếu không có file output => báo user "chưa công bố"
    if not res.summary_json or not os.path.exists(res.summary_json):
        trace.update(res.trace or {})
        return BCTCChatResult(
            answer=(
                f"**{symbol} {_period_text(period)} {year}** hiện **chưa có dữ liệu / chưa công bố** "
                "trên nguồn Vietstock (hoặc hệ thống chưa truy xuất được).\n"
                "Bạn có thể:\n"
                "- hỏi **BCTC mới nhất** để mình tự tìm kỳ gần nhất có dữ liệu\n"
                "- hoặc lùi năm (for example: 2025)\n"
            ),
            symbol=symbol,
            year=year,
            period=period,
            report_md_path=None,
            summary_json_path=None,
            trace=trace,
        )

    summary_path = res.summary_json
    report_md_path = res.report_md

    summary = _safe_read_json(summary_path) if summary_path else {}
    report_md = _safe_read_text(report_md_path) if report_md_path else ""

    mode = (response_mode or "auto").lower()
    want_full = (mode == "full") or (mode == "auto" and _needs_full_bctc(user_query))
    if mode == "answer":
        want_full = False

    if want_full:
        csvs = _find_bctc_csvs(data_dir=data_dir, symbol=symbol, year=year, period=period)
        bcdkt_rows = _read_csv_as_rows(csvs.get("BCDKT") or "")
        kqkd_rows = _read_csv_as_rows(csvs.get("KQKD") or "")
        lctt_rows = _read_csv_as_rows(csvs.get("LCTT") or "")

        prompt = _build_bctc_prompt_full(
            user_query=user_query,
            symbol=symbol,
            year=year,
            period=period,
            bcdkt_rows=bcdkt_rows,
            kqkd_rows=kqkd_rows,
            lctt_rows=lctt_rows,
            period_note=period_note,
        )
    else:
        prompt = _build_bctc_prompt_answer(
            user_query=user_query,
            symbol=symbol,
            year=year,
            period=period,
            summary=summary,
            report_md_excerpt=report_md,
            period_note=period_note,
        )

    if want_full:
        url = None
        jsonl_path = _find_financial_statement_jsonl(data_dir, symbol, year, period)
        if jsonl_path:
            records = _read_jsonl(jsonl_path)
            if records:
                answer, url = _render_full_bctc_from_jsonl(records, symbol, year, period)
            else:
                answer = _render_full_bctc_from_csvs(_find_bctc_csvs(data_dir, symbol, year, period), symbol, year, period)
        else:
            answer = _render_full_bctc_from_csvs(_find_bctc_csvs(data_dir, symbol, year, period), symbol, year, period)
        answer = _append_source_block(answer, url=url)
    else:
        answer = llm_text(prompt, provider=llm_provider, model=llm_model).strip()
        answer = _append_source_block(answer)

    trace.update(res.trace or {})
    trace["resolved"] = {"symbol": symbol, "year": year, "period": period, "period_note": period_note}

    return BCTCChatResult(
        answer=answer,
        symbol=symbol,
        year=year,
        period=period,
        report_md_path=report_md_path,
        summary_json_path=summary_path,
        trace=trace,
    )
