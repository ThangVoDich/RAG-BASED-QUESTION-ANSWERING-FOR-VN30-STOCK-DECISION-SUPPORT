# app/services/stock_overview_service.py
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from app.tools.news_tool import ensure_news
from app.tools.bctc_tool import ensure_bctc
from app.tools.price_tool import ensure_price_report

from app.services.llm_gemini import llm_text

# -----------------------------
# Types
# -----------------------------
@dataclass
class StockOverviewResult:
    answer: str
    symbol: str
    trace: Dict[str, Any]


# -----------------------------
# VN30 ticker whitelist
# -----------------------------
VN30_SYMBOLS = {
    "ACB","BCM","BID","BVH","CTG","FPT","GAS","GVR","HDB","HPG",
    "MBB","MSN","MWG","PLX","POW","SAB","SHB","SSB","SSI","STB",
    "TCB","TPB","VCB","VHM","VIC","VJC","VNM","VPB","VRE","VIB",
    "EIB","MARKET"
}


# -----------------------------
# Helpers
# -----------------------------
def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())


def _extract_symbol(text: str) -> str:
    t = _norm(text).upper()
    m = re.findall(r"\b[A-Z]{3,5}\b", t)
    for x in m:
        if x in VN30_SYMBOLS and x not in {"VN30", "MARKET"}:
            return x
    if "VIN" in t:
        return "VIC"
    return "MARKET"


def _parse_date_range_from_text(text: str, default_days: int) -> Tuple[date, date]:
    raw = _norm(text)
    today = date.today()

    dates: List[date] = []
    for token in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", raw):
        try:
            dates.append(datetime.strptime(token, "%Y-%m-%d").date())
        except Exception:
            pass

    for token in re.findall(r"\b\d{2}/\d{2}/\d{4}\b", raw):
        try:
            dates.append(datetime.strptime(token, "%d/%m/%Y").date())
        except Exception:
            pass

    if len(dates) >= 2:
        d1, d2 = sorted(dates[:2])
        return d1, d2
    if len(dates) == 1:
        return dates[0], dates[0]

    t = raw.lower()
    if "tuần" in t or "7 ngày" in t or "7 ngay" in t:
        return today - timedelta(days=7), today
    if "14 ngày" in t or "14 ngay" in t or "2 tuần" in t or "2 tuan" in t:
        return today - timedelta(days=14), today
    if "tháng" in t or "30 ngày" in t or "30 ngay" in t:
        return today - timedelta(days=30), today

    return today - timedelta(days=default_days), today


def _safe_read_jsonl(path: str) -> List[Dict[str, Any]]:
    import os
    if not path or (not os.path.exists(path)):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                out.append(json.loads(s))
            except Exception:
                continue
    return out


def _safe_read_json(path: str) -> Optional[Dict[str, Any]]:
    import os
    if not path or (not os.path.exists(path)):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# --- NEW: robust pickers so LLM gets "real facts" instead of just keys
def _to_number(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if not s:
        return None
    s = s.replace(",", "").replace(" ", "")
    if s.count(".") >= 2:
        s = s.replace(".", "")
    try:
        return float(s)
    except Exception:
        return None


def _deep_get(d: Any, path: List[str]) -> Any:
    cur = d
    for k in path:
        if not isinstance(cur, dict):
            return None
        if k not in cur:
            return None
        cur = cur[k]
    return cur


def _find_first_by_keys(obj: Any, key_aliases: List[str]) -> Optional[Tuple[str, Any]]:
    aliases = [a.lower() for a in key_aliases]

    def walk(x: Any) -> Optional[Tuple[str, Any]]:
        if isinstance(x, dict):
            for k, v in x.items():
                kl = str(k).lower()
                if any(a in kl for a in aliases):
                    return (str(k), v)
            for _, v in x.items():
                r = walk(v)
                if r is not None:
                    return r
        elif isinstance(x, list):
            for it in x:
                r = walk(it)
                if r is not None:
                    return r
        return None

    return walk(obj)


# --- NEW: lightweight relevance scoring for news (method B)
_STOPWORDS_VI = {
    "và","là","của","cho","với","trong","từ","đến","này","kia","một","các","những",
    "đang","sẽ","đã","vẫn","có","không","về","tại","theo","khi","như","lại","nhiều",
    "ít","hơn","nhất","hiện","tại","nay","hôm","qua","trước","sau","gần","đây"
}


def _tokenize_vi(text: str) -> List[str]:
    t = _norm(text).lower()
    t = re.sub(r"[^a-z0-9àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]+", " ", t)
    toks = [x for x in t.split() if len(x) >= 2 and x not in _STOPWORDS_VI]
    return toks


def _score_news_item(query_toks: List[str], item: Dict[str, Any]) -> float:
    title = _norm(item.get("title",""))
    content = _norm(item.get("content",""))
    highlight = _norm(item.get("highlight",""))
    src = _norm(item.get("source",""))

    hay = " ".join([title, highlight, content, src]).lower()
    if not hay.strip():
        return 0.0

    score = 0.0
    for tok in query_toks:
        if tok in hay:
            if tok in title.lower():
                score += 3.0
            elif tok in highlight.lower():
                score += 2.0
            else:
                score += 1.0
    if _norm(item.get("published_at","")):
        score += 0.1
    return score


def _rank_news_items(user_query: str, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    qt = _tokenize_vi(user_query)
    if not qt:
        return items
    scored = []
    for it in items:
        it2 = dict(it)
        it2["_rel_score"] = _score_news_item(qt, it)
        scored.append(it2)
    scored.sort(key=lambda x: (x.get("_rel_score", 0.0), x.get("published_at") or ""), reverse=True)
    return scored


def _shorten(text: str, n: int) -> str:
    s = _norm(text)
    if len(s) <= n:
        return s
    return s[:n] + "…"


def _as_evidence_block(evs: List[Dict[str, str]]) -> str:
    if not evs:
        return ""
    lines = ["\n**Nguồn tham khảo**"]
    for e in evs:
        sid = e.get("id","")
        src = e.get("source","")
        pub = e.get("published_at","")
        title = e.get("title","")
        url = e.get("url","")
        parts = [p for p in [src, pub] if p]
        meta = " | ".join(parts)
        if meta:
            meta = f"({meta})"
        if url:
            lines.append(f"- [{sid}] {title} {meta} — {url}")
        else:
            lines.append(f"- [{sid}] {title} {meta}")
    return "\n".join(lines)


def _brief_json(obj: Any, max_chars: int = 600) -> str:
    try:
        s = json.dumps(obj, ensure_ascii=False)
    except Exception:
        s = str(obj)
    if len(s) > max_chars:
        s = s[:max_chars] + "…"
    return s


def _build_overview_prompt(
    symbol: str,
    user_query: str,
    price_facts: str,
    bctc_facts: str,
    news_facts: str,
    evidence_instructions: str,
) -> str:
    return f"""
Bạn là trợ lý tài chính/chứng khoán VN30. Chỉ trả lời trong phạm vi: giá cổ phiếu (kỹ thuật), BCTC, tin tức.
Không trả lời lan man ngoài phạm vi. Không bịa số liệu.

QUY TẮC CHỨNG CỨ (BẮT BUỘC):
- Chỉ sử dụng thông tin có trong FACTS bên dưới.
- Khi nêu một sự kiện/tin tức cụ thể hoặc số liệu, hãy gắn trích dẫn dạng [S#] ngay cuối câu (ví dụ: ... [S1]).
- Nếu thiếu dữ liệu để trả lời đúng yêu cầu, nói rõ thiếu phần nào và gợi ý user hỏi lại với phạm vi/đầu vào rõ hơn.

NGƯỜI DÙNG HỎI:
{user_query}

MÃ CỔ PHIẾU:
{symbol}

DỮ LIỆU GIÁ (FACTS):
{price_facts}

DỮ LIỆU BCTC (FACTS):
{bctc_facts}

TIN TỨC (FACTS):
{news_facts}

HƯỚNG DẪN TRẢ LỜI THEO YÊU CẦU USER:
- Trả lời đúng trọng tâm đúng “ý định” của user (tóm tắt / liệt kê / so sánh / hỏi tiêu cực / hỏi theo thời gian).
- Nếu user hỏi “tình hình/overview/đánh giá”: trả 5 phần:
  (1) Tóm tắt nhanh (3 dòng) (2) Giá & kỹ thuật (3) BCTC kỳ mới nhất (4) Tin tức nổi bật (5) Rủi ro & lưu ý.
- Nếu user thiên về giá: ưu tiên phần (2) trước, các phần khác ngắn.
- Nếu user thiên về BCTC: ưu tiên phần (3) trước.
- Nếu user thiên về tin tức: ưu tiên phần (4) trước.

QUY TẮC LSTM:
- Nếu có dự đoán LSTM: ghi rõ “dự đoán 5 phiên tới”, xác suất dạng %, và nhấn mạnh “chỉ tham khảo”.

{evidence_instructions}

Văn phong: tiếng Việt, sạch, dễ đọc, ưu tiên bullet. KHÔNG dùng bảng markdown (không dùng ký tự |).
""".strip()


# -----------------------------
# Public API
# -----------------------------
def answer_stock_overview(
    user_query: str,
    *,
    # ---- NEWS configs
    news_model_dir: str = "models/phobert_sentiment_v1",
    news_data_dir: str = "data/news",
    news_fetch_content: bool = True,
    news_force_crawl: Optional[bool] = None,
    force_crawl_news: bool = False,
    news_top_k: int = 8,
    top_k: Optional[int] = None,
    news_days_default: int = 14,
    news_max_pages: int = 10,

    # ---- BCTC configs
    bctc_data_dir: str = "data/bctc",
    vietstock_state_path: str = "vietstock_state.json",
    bctc_headless: bool = True,
    bctc_force_refresh: bool = False,
    bctc_report_mode: str = "auto",

    # ---- PRICE configs (updated to current PatchTST_V2 pipeline)
    price_project_root: str = ".",
    price_reports_dir: str = "data/price/reports/price_json",
    price_ohlcv_dir: str = "data/price/ohlcv/raw",
    price_force: bool = False,
    price_days_default: int = 30,

    # PatchTST V2 locations (match current ensure_price_report)
    price_patchtst_models_dir: str = "models/PatchTST_V2",
    price_dataset_reg_v2_dir: str = "data/price/ohlcv/dataset_reg_v2",
    price_report_script_path: str = "app/sources/price/generate_ohlcv_report.py",
    price_L: int = 60,
    price_H: int = 5,

    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,

    **_ignored_kwargs,
) -> StockOverviewResult:
    q = _norm(user_query)
    symbol = _extract_symbol(q)

    if news_force_crawl is not None:
        force_crawl_news = bool(news_force_crawl)
    if top_k is not None:
        news_top_k = int(top_k)

    trace: Dict[str, Any] = {"mode": "stock_overview", "symbol": symbol}
    errors: Dict[str, str] = {}

    p_start, p_end = _parse_date_range_from_text(q, default_days=price_days_default)
    n_start, n_end = _parse_date_range_from_text(q, default_days=news_days_default)

    # PRICE (✅ updated call signature)
    price_report_path = None
    price_obj = None
    try:
        pr = ensure_price_report(
            symbol=symbol,
            project_root=price_project_root,
            reports_dir=price_reports_dir,
            ohlcv_dir=price_ohlcv_dir,
            patchtst_models_dir=price_patchtst_models_dir,
            dataset_reg_v2_dir=price_dataset_reg_v2_dir,
            report_script_path=price_report_script_path,
            L=int(price_L),
            H=int(price_H),
            start_date=p_start.isoformat(),
            end_date=p_end.isoformat(),
            force=price_force,
            log_fn=print,
        )
        trace["price"] = getattr(pr, "trace", {}) or {}
        price_report_path = getattr(pr, "report_path", None)
        if price_report_path:
            price_obj = _safe_read_json(price_report_path)
    except Exception as e:
        errors["price"] = str(e)
        trace["price_error"] = str(e)

    # BCTC
    bctc_summary = None
    bctc_trace = None
    try:
        br = ensure_bctc(
            symbol=symbol,
            data_dir=bctc_data_dir,
            state_path=vietstock_state_path,
            headless=bctc_headless,
            force_refresh=bctc_force_refresh,
            report_mode=bctc_report_mode,
            log_fn=print,
        )
        bctc_trace = getattr(br, "trace", None)
        trace["bctc"] = getattr(br, "trace", {}) or {}

        summary_path = getattr(br, "summary_json", None) or getattr(br, "summary_path", None)
        if summary_path:
            bctc_summary = _safe_read_json(summary_path)
            trace["bctc_summary_path"] = summary_path
    except Exception as e:
        errors["bctc"] = str(e)
        trace["bctc_error"] = str(e)

    # NEWS
    news_items: List[Dict[str, Any]] = []
    try:
        nr = ensure_news(
            symbol=symbol,
            data_dir=news_data_dir,
            model_dir=news_model_dir,
            start_date=n_start,
            end_date=n_end,
            max_pages=news_max_pages,
            fetch_content=news_fetch_content,
            headless=True,
            force=force_crawl_news,
            need_fullschema=True,
            log_fn=print,
        )
        trace["news"] = getattr(nr, "trace", {}) or {}
        if getattr(nr, "fullschema_path", None):
            news_items = _safe_read_jsonl(nr.fullschema_path)
            news_items = [x for x in news_items if _norm(x.get("symbol", "")).upper() == symbol]
            news_items = sorted(news_items, key=lambda x: (x.get("published_at") or ""), reverse=True)
    except Exception as e:
        errors["news"] = str(e)
        trace["news_error"] = str(e)

    # FACTS: PRICE
    price_facts_lines: List[str] = []
    if "price" in errors:
        price_facts_lines.append(f"- (Không có dữ liệu giá) Lỗi: {errors['price']}")
    else:
        price_facts_lines.append(f"- Period: {p_start.isoformat()} → {p_end.isoformat()}")
        price_facts_lines.append(f"- Report: {price_report_path or '(none)'}")

        if isinstance(price_obj, dict):
            summ = price_obj.get("summary", {}) if isinstance(price_obj.get("summary"), dict) else {}
            perf = price_obj.get("performance_risk", {}) if isinstance(price_obj.get("performance_risk"), dict) else {}
            tech = price_obj.get("technical_indicators", {}) if isinstance(price_obj.get("technical_indicators"), dict) else {}
            liq  = price_obj.get("liquidity", {}) if isinstance(price_obj.get("liquidity"), dict) else {}
            lstm = price_obj.get("lstm_directional_forecast", {}) if isinstance(price_obj.get("lstm_directional_forecast"), dict) else {}

            trend = summ.get("trend_rule")
            if trend:
                price_facts_lines.append(f"- Xu hướng: {trend}")

            tr = summ.get("total_return_pct", perf.get("total_return_pct"))
            if tr is not None:
                try:
                    price_facts_lines.append(f"- Tổng lợi suất: {float(tr):.2f}%")
                except Exception:
                    pass

            dd = summ.get("max_drawdown_pct", perf.get("max_drawdown_pct"))
            if dd is not None:
                try:
                    price_facts_lines.append(f"- Max drawdown: {float(dd):.2f}%")
                except Exception:
                    pass

            vol = summ.get("vol_ann_pct", perf.get("vol_ann_pct"))
            if vol is not None:
                try:
                    price_facts_lines.append(f"- Volatility năm hoá: {float(vol):.2f}%")
                except Exception:
                    pass

            rsi = summ.get("rsi14", tech.get("rsi14"))
            if rsi is not None:
                try:
                    price_facts_lines.append(f"- RSI(14): {float(rsi):.2f}")
                except Exception:
                    pass

            ma50 = tech.get("ma50")
            ma200 = tech.get("ma200")
            if ma50 is not None:
                price_facts_lines.append(f"- MA50: {ma50}")
            if ma200 is not None:
                price_facts_lines.append(f"- MA200: {ma200}")

            avg_vol = liq.get("avg_volume")
            avg_val = liq.get("avg_trading_value")
            if avg_vol is not None:
                try:
                    price_facts_lines.append(f"- Khối lượng TB: {float(avg_vol):,.0f}")
                except Exception:
                    pass
            if avg_val is not None:
                try:
                    price_facts_lines.append(f"- GTGD TB: {float(avg_val):,.0f}")
                except Exception:
                    pass

            if isinstance(lstm, dict) and lstm.get("found") is True:
                pred = lstm.get("pred_label")
                p_up = lstm.get("prob_up")
                p_down = lstm.get("prob_down")
                if pred:
                    price_facts_lines.append(f"- LSTM 5 phiên tới (hướng): {pred}")
                if p_up is not None:
                    try:
                        price_facts_lines.append(f"- LSTM p_up: {float(p_up)*100:.1f}%")
                    except Exception:
                        pass
                if p_down is not None:
                    try:
                        price_facts_lines.append(f"- LSTM p_down: {float(p_down)*100:.1f}%")
                    except Exception:
                        pass

    # FACTS: BCTC
    bctc_facts_lines: List[str] = []
    if "bctc" in errors:
        bctc_facts_lines.append(f"- (Không có BCTC) Lỗi: {errors['bctc']}")
    else:
        if isinstance(bctc_trace, dict):
            used = bctc_trace.get("used_period") or bctc_trace.get("period")
            yr = bctc_trace.get("used_year") or bctc_trace.get("year")
            if used and yr:
                bctc_facts_lines.append(f"- Kỳ dùng: {yr} {used}")

        if isinstance(bctc_summary, dict) and bctc_summary:
            bctc_facts_lines.append("- Summary (summary.json) loaded: YES")

            picks: List[str] = []
            r = _find_first_by_keys(bctc_summary, ["doanh thu", "revenue", "sales", "tong doanh thu"])
            p = _find_first_by_keys(bctc_summary, ["lợi nhuận sau thuế", "net profit", "profit after tax", "lnst"])
            if r:
                picks.append(f"• {r[0]}: {r[1]}")
            if p:
                picks.append(f"• {p[0]}: {p[1]}")

            a = _find_first_by_keys(bctc_summary, ["tổng tài sản", "total assets", "tong tai san"])
            e = _find_first_by_keys(bctc_summary, ["vốn chủ", "equity", "von chu", "owner"])
            d = _find_first_by_keys(bctc_summary, ["nợ phải trả", "liabilities", "tong no", "debt"])
            if a:
                picks.append(f"• {a[0]}: {a[1]}")
            if e:
                picks.append(f"• {e[0]}: {e[1]}")
            if d:
                picks.append(f"• {d[0]}: {d[1]}")

            cfo = _find_first_by_keys(bctc_summary, ["cfo", "lưu chuyển tiền từ hđkd", "operating cash"])
            cfi = _find_first_by_keys(bctc_summary, ["cfi", "hđđt", "investing cash"])
            cff = _find_first_by_keys(bctc_summary, ["cff", "hđtc", "financing cash"])
            if cfo:
                picks.append(f"• {cfo[0]}: {cfo[1]}")
            if cfi:
                picks.append(f"• {cfi[0]}: {cfi[1]}")
            if cff:
                picks.append(f"• {cff[0]}: {cff[1]}")

            if picks:
                bctc_facts_lines.append("- Key figures (auto-picked):")
                bctc_facts_lines.extend([f"  {x}" for x in picks[:10]])
            else:
                bctc_facts_lines.append("- Summary excerpt:")
                bctc_facts_lines.append(f"  {_brief_json(bctc_summary, max_chars=700)}")
        else:
            bctc_facts_lines.append("- Summary (summary.json) loaded: NO")

    # FACTS: NEWS
    evidence: List[Dict[str, str]] = []
    news_facts_lines: List[str] = []
    if "news" in errors:
        news_facts_lines.append(f"- (Không có tin tức) Lỗi: {errors['news']}")
    else:
        news_facts_lines.append(f"- Range: {n_start.isoformat()} → {n_end.isoformat()}")
        news_facts_lines.append(f"- fetch_content={news_fetch_content}")
        if not news_items:
            news_facts_lines.append("- (Không có bài nào trong khoảng thời gian này)")
        else:
            ranked = _rank_news_items(q, news_items)
            top_full = 5
            full_len = 8000
            short_len = 350

            use_items = ranked[: max(news_top_k, top_full)]
            news_facts_lines.append(f"- Articles provided to LLM: {len(use_items)} (full_content for top {min(top_full, len(use_items))})")

            for i, it in enumerate(use_items, start=1):
                sid = f"S{i}"
                src_name = _norm(it.get("source", ""))
                pub = _norm(it.get("published_at", ""))
                title = _norm(it.get("title", ""))
                url = _norm(it.get("url", ""))

                evidence.append({"id": sid, "source": src_name, "published_at": pub, "title": title, "url": url})

                highlight = _norm(it.get("highlight", ""))
                content = _norm(it.get("content", ""))

                if i <= top_full and content:
                    content_used = _shorten(content, full_len)
                    news_facts_lines.append(f"  - [{sid}] {pub} | {src_name}: {title}")
                    if highlight:
                        news_facts_lines.append(f"    HIGHLIGHT: {highlight}")
                    news_facts_lines.append(f"    CONTENT_FULL: {content_used}")
                    if url:
                        news_facts_lines.append(f"    URL: {url}")
                else:
                    snippet = highlight or content
                    snippet = _shorten(snippet, short_len) if snippet else ""
                    news_facts_lines.append(f"  - [{sid}] {pub} | {src_name}: {title}")
                    if snippet:
                        news_facts_lines.append(f"    SNIPPET: {snippet}")
                    if url:
                        news_facts_lines.append(f"    URL: {url}")

    evidence_instructions = "Bạn phải gắn trích dẫn [S#] cho các câu dùng tin tức/số liệu liên quan; cuối câu là đủ."

    prompt = _build_overview_prompt(
        symbol=symbol,
        user_query=q,
        price_facts="\n".join(price_facts_lines),
        bctc_facts="\n".join(bctc_facts_lines),
        news_facts="\n".join(news_facts_lines),
        evidence_instructions=evidence_instructions,
    )

    final_answer = llm_text(prompt, provider=llm_provider, model=llm_model).strip()

    if evidence:
        final_answer = final_answer + "\n" + _as_evidence_block(evidence)

    final_answer = final_answer + "\n\n---\n" + "Lưu ý: Đây là tổng hợp tự động từ dữ liệu hệ thống (giá/BCTC/tin tức) và **không phải khuyến nghị đầu tư**."

    trace["errors"] = errors
    trace["symbol"] = symbol
    trace["price_range"] = {"start": p_start.isoformat(), "end": p_end.isoformat()}
    trace["news_range"] = {"start": n_start.isoformat(), "end": n_end.isoformat()}
    trace["evidence_count"] = len(evidence)

    return StockOverviewResult(answer=final_answer, symbol=symbol, trace=trace)