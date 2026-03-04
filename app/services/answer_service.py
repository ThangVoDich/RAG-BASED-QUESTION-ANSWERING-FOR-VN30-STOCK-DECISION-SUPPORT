# app/services/answer_service.py
from __future__ import annotations

import os
import re
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from collections import Counter

from app.tools.news_tool import ensure_news
from app.services.llm_gemini import llm_text


# -----------------------------
# Types
# -----------------------------
@dataclass
class NewsSource:
    title: str
    url: str
    source: str
    published_at: str
    sentiment: Optional[str] = None


@dataclass
class ChatResult:
    answer: str
    symbol: str
    start_date: str
    end_date: str
    sources: List[NewsSource]
    trace: Dict[str, Any]


# -----------------------------
# Utils
# -----------------------------
VN30_SYMBOLS = {
    "ACB","BCM","BID","BVH","CTG","FPT","GAS","GVR","HDB","HPG",
    "MBB","MSN","MWG","PLX","POW","SAB","SHB","SSB","SSI","STB",
    "TCB","TPB","VCB","VHM","VIC","VJC","VNM","VPB","VRE","VIB",
    "VN30","MARKET"
}


def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())


def _safe_read_jsonl(path: str) -> List[Dict[str, Any]]:
    if not path or (not os.path.exists(path)):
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


def _parse_symbol_from_text(text: str) -> str:
    t = _norm(text).upper()
    m = re.findall(r"\b[A-Z]{3,5}\b", t)
    for x in m:
        if x in VN30_SYMBOLS:
            return x
    if "THI TRUONG" in t or "THỊ TRƯỜNG" in t or "VNINDEX" in t or "VN-INDEX" in t:
        return "MARKET"
    if "VN30" in t:
        return "VN30"
    return "MARKET"


def _try_parse_date_yyyy_mm_dd(s: str) -> Optional[date]:
    s = _norm(s)
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except Exception:
        return None


def _parse_date_range_from_text(text: str) -> Tuple[date, date]:
    """
    Parse range from injected string in main.py:
      "... (YYYY-MM-DD to YYYY-MM-DD)" or "(YYYY-MM-DD)"
    And also handles 'tuần này', 'tháng này' fallback.
    """
    t = _norm(text).lower()
    today = date.today()

    dates: List[date] = []
    for token in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text):
        d = _try_parse_date_yyyy_mm_dd(token)
        if d:
            dates.append(d)

    if len(dates) >= 2:
        d1, d2 = sorted(dates[:2])
        return d1, d2
    if len(dates) == 1:
        return dates[0], dates[0]

    if "hôm nay" in t:
        return today, today
    if "tuần này" in t or "7 ngày" in t or "7 ngay" in t:
        return today - timedelta(days=7), today
    if "tháng này" in t or "30 ngày" in t or "30 ngay" in t:
        return today - timedelta(days=30), today

    return today - timedelta(days=7), today


def _fmt_sentiment(s: str) -> str:
    s = _norm(s).upper()
    if s in {"POS", "POSITIVE"}:
        return "POS"
    if s in {"NEG", "NEGATIVE"}:
        return "NEG"
    if s in {"NEU", "NEUTRAL"}:
        return "NEU"
    return ""


def _short_content(text: str, max_len: int = 900) -> str:
    """
    ✅ Increased max_len: give LLM enough body text to extract highlights.
    """
    t = _norm(text)
    if not t:
        return ""
    if len(t) <= max_len:
        return t
    return t[:max_len].rsplit(" ", 1)[0] + "..."


def _split_sentences_vi(text: str) -> List[str]:
    """
    Very light sentence splitter (good enough for highlight extraction).
    """
    t = _norm(text)
    if not t:
        return []
    # keep it simple; split by . ! ? ; and common Vietnamese punctuation
    parts = re.split(r"(?<=[\.\?\!;:])\s+", t)
    out = []
    for p in parts:
        p = _norm(p)
        if len(p) >= 15:
            out.append(p)
    return out


def _extract_highlight(title: str, content: str) -> str:
    """
    ✅ Create 1–2 sentence highlight from content.
    - Prefer first 1–2 meaningful sentences.
    - If content empty -> fallback to title-based note.
    """
    c = _norm(content)
    if not c:
        return f"(Theo tiêu đề) { _norm(title) }"

    sents = _split_sentences_vi(c)
    if not sents:
        # fallback: first ~180 chars
        return _short_content(c, max_len=220)

    # pick up to 2 first sentences, but keep it short
    hl = " ".join(sents[:2])
    return _short_content(hl, max_len=260)


def _sentiment_overview(items: List[Dict[str, Any]]) -> Dict[str, int]:
    cnt = Counter()
    for it in items:
        cnt[_fmt_sentiment(it.get("sentiment", "")) or "UNK"] += 1
    return {k: int(cnt.get(k, 0)) for k in ["POS", "NEU", "NEG", "UNK"]}


def _dedupe_items(items: List[Dict[str, Any]], max_keep: int) -> List[Dict[str, Any]]:
    """
    ✅ Remove near-duplicates by normalized title + source.
    Keep newest first.
    """
    items_sorted = sorted(items, key=lambda x: (x.get("published_at") or ""), reverse=True)
    seen = set()
    out: List[Dict[str, Any]] = []

    for it in items_sorted:
        title = _norm(it.get("title", "")).lower()
        src = _norm(it.get("source", "")).lower()
        key = (re.sub(r"[^a-z0-9à-ỹ\s]", "", title), src)
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
        if len(out) >= max_keep:
            break
    return out


def _tokenize_query(text: str) -> List[str]:
    """Light tokenizer for Vietnamese/English queries."""
    t = _norm(text).lower()
    # keep letters/numbers, split others
    toks = re.split(r"[^0-9a-zA-ZÀ-ỹ]+", t)
    toks = [x for x in toks if x and len(x) > 1]
    # very small stopword set (VN + EN) to stabilize scoring
    stop = {
        "của","và","là","như","thế","nào","gì","bao","nhiêu","mấy","có","không",
        "hiện","tại","mới","nhất","gần","đây","trong","khi","được","cho","về",
        "the","a","an","and","or","to","of","in","on","for","with","is","are",
    }
    return [x for x in toks if x not in stop]


def _score_news_item(q_tokens: List[str], it: Dict[str, Any]) -> float:
    """Score relevance by token occurrences in title/highlight/content."""
    if not q_tokens:
        return 0.0
    title = _norm(it.get("title", "")).lower()
    content = _norm(it.get("content", "")).lower()
    src = _norm(it.get("source", "")).lower()
    hay = " ".join([title, src, content])
    score = 0.0
    for tok in q_tokens:
        # title hits are stronger
        if tok in title:
            score += 3.0
        # content hits
        if tok in content:
            score += 1.0
        # source hit (rare)
        if tok in src:
            score += 0.5
    # slight boost for newer items if published_at parseable (keep simple)
    pub = _norm(it.get("published_at", ""))
    dt = _try_parse_date_yyyy_mm_dd(pub) if pub else None
    if dt:
        # within last 7 days of window => small boost
        score += 0.2
    return score


def _pick_fulltext_items(question: str, items: List[Dict[str, Any]], top_full: int = 5) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (full_items, rest_items) based on simple relevance scoring."""
    q_tokens = _tokenize_query(question)
    scored = []
    for it in items:
        scored.append((_score_news_item(q_tokens, it), it))
    scored.sort(key=lambda x: x[0], reverse=True)
    full = [it for s, it in scored[: max(0, int(top_full))]]
    full_ids = {id(x) for x in full}
    rest = [it for it in items if id(it) not in full_ids]
    return full, rest


def _build_prompt(
    question: str,
    symbol: str,
    items: List[Dict[str, Any]],
    top_k: int,
    start_d: date,
    end_d: date,
) -> str:
    """Build LLM prompt for NEWS mode.

    Design goals
    - Answer strictly according to the user's request.
    - Use ONLY the collected news data provided in CONTEXT.
    - Avoid rigid templates; keep the answer compact and question-driven.
    - When stating concrete events/claims, attach a small evidence line with source/date/url.

    Note: Context includes a short HIGHLIGHT extracted from each article.
    """
    k = max(1, int(top_k or 8))

    # newest first + dedupe
    items_pick = _dedupe_items(items, max_keep=k)
    senti = _sentiment_overview(items_pick)

    
    # Select only a few most relevant articles to pass longer body text (Method B).
    full_items, rest_items = _pick_fulltext_items(question, items_pick, top_full=5)

    ctx_blocks: List[str] = []

    def _ctx_block(it: Dict[str, Any], *, include_full: bool) -> str:
        title = _norm(it.get("title", ""))
        raw_content = _norm(it.get("content", ""))
        if include_full:
            content = _short_content(raw_content, max_len=8000)
        else:
            # keep short snippet only to save tokens
            content = _short_content(raw_content, max_len=320)

        hl = _extract_highlight(title, content)

        src = _norm(it.get("source", ""))
        pub = _norm(it.get("published_at", ""))
        url = _norm(it.get("url", ""))
        s = _fmt_sentiment(it.get("sentiment", ""))

        return (
            f"[{src} | {pub} | {s}]\n"
            f"TITLE: {title}\n"
            f"HIGHLIGHT: {hl}\n"
            f"URL: {url}\n"
            + (f"CONTENT: {content}\n" if content else "")
        )

    # Put full-text items first, then the rest.
    for it in full_items:
        ctx_blocks.append(_ctx_block(it, include_full=True))
    for it in rest_items:
        ctx_blocks.append(_ctx_block(it, include_full=False))

    ctx = "\n---\n".join(ctx_blocks).strip()

    return f"""
Bạn là trợ lý phân tích tin tức chứng khoán VN30 (MODE = NEWS).
Người dùng hỏi về mã: {symbol}
Khoảng thời gian: {start_d.strftime("%d/%m/%Y")} → {end_d.strftime("%d/%m/%Y")}

TỔNG QUAN SENTIMENT (từ hệ thống gán nhãn):
- POS: {senti.get("POS",0)} | NEU: {senti.get("NEU",0)} | NEG: {senti.get("NEG",0)} | UNK: {senti.get("UNK",0)}

YÊU CẦU OUTPUT (TRẢ LỜI THEO CÂU HỎI):

1) Trả lời đúng trọng tâm yêu cầu của user.
   - Nếu user hỏi “tóm tắt”: 3–6 gạch đầu dòng (ưu tiên mới nhất).
   - Nếu user hỏi “liệt kê”: liệt kê các tin liên quan (giới hạn theo dữ liệu; ưu tiên mới nhất).
   - Nếu user hỏi “có/không có tin tiêu cực”: kết luận có/không và nêu 1–2 bằng chứng.
   - Nếu user hỏi theo chủ đề (pháp lý/hợp đồng/KQKD/cổ tức/dự án/nhân sự…): nhóm theo chủ đề.

2) Evidence (bắt buộc khi nêu sự kiện/cáo buộc cụ thể):
   - Sau mỗi ý chính hoặc cuối câu, thêm: (Nguồn: <source>, <date>, <url>).
   - Chỉ dùng tối đa 3–6 nguồn phù hợp nhất.

3) Quy tắc:
   - CHỈ dùng dữ liệu CONTEXT bên dưới.
   - Không bịa. Nếu không đủ dữ liệu để kết luận chắc chắn, nói rõ “chưa thấy tin trong dữ liệu hiện có”.
   - Không nói về giá/kỹ thuật/BCTC.
   - Không dùng markdown table (không dùng ký tự bảng như |).

QUESTION:
{question}

CONTEXT (chỉ dùng dữ liệu này):
{ctx}
""".strip()


# -----------------------------
# Main: News chat (MATCH main.py)
# -----------------------------
def answer_news_chat(
    question: str = "",
    *,
    user_query: Optional[str] = None,
    sources: Optional[List[str]] = None,
    fetch_content: bool = True,
    force_crawl: bool = False,
    top_k: int = 8,
    max_pages: int = 10,
    model_dir: str = "models/phobert_sentiment_v1",
    data_dir: str = "data/news",
    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> ChatResult:
    q_text = user_query if (user_query is not None and str(user_query).strip()) else question
    q_text = str(q_text or "")
    q = _norm(q_text)

    symbol = _parse_symbol_from_text(q)
    start_d, end_d = _parse_date_range_from_text(q)

    res = ensure_news(
        symbol=symbol,
        data_dir=data_dir,
        model_dir=model_dir,
        start_date=start_d,
        end_date=end_d,
        sources=sources,
        max_pages=max_pages,
        fetch_content=fetch_content,
        headless=True,
        force=force_crawl,
        need_fullschema=True,
        log_fn=print,
    )

    items = _safe_read_jsonl(res.fullschema_path or "")
    items = [x for x in items if _norm(x.get("symbol", "")).upper() == symbol]

    k = max(1, int(top_k or 8))

    # Build sources list for API/UI
    sources_out: List[NewsSource] = []
    for it in sorted(items, key=lambda x: (x.get("published_at") or ""), reverse=True)[: min(6, k)]:
        sources_out.append(
            NewsSource(
                title=_norm(it.get("title", "")),
                url=_norm(it.get("url", "")),
                source=_norm(it.get("source", "")),
                published_at=_norm(it.get("published_at", "")),
                sentiment=_fmt_sentiment(it.get("sentiment", "")) or None,
            )
        )

    prompt = _build_prompt(q_text, symbol, items, top_k=k, start_d=start_d, end_d=end_d)
    answer = llm_text(prompt, provider=llm_provider, model=llm_model).strip()

    trace = {
        **res.__dict__,
        "n_total": len(items),
        "n_prompt": min(len(items), k),
        "top_k": k,
        "fetch_content": fetch_content,
        "force_crawl": force_crawl,
        "sources": sources,
    }

    # ✅ IMPORTANT: do NOT append SOURCES/TRACE into answer text
    return ChatResult(
        answer=answer,
        symbol=symbol,
        start_date=start_d.isoformat(),
        end_date=end_d.isoformat(),
        sources=sources_out,
        trace=trace,
    )
