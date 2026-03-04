# app/services/finance_qa_service.py
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from app.services.llm_gemini import llm_text

@dataclass
class FinanceQAResult:
    answer: str
    trace: Dict[str, Any]


# -----------------------------
# Helpers
# -----------------------------
def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())


def _has_any(text: str, keywords: List[str]) -> bool:
    t = text.lower()
    return any(k.lower() in t for k in keywords)


def _extract_ticker_guess(q: str) -> Optional[str]:
    m = re.findall(r"\b[A-Z]{3,5}\b", q.upper())
    return m[0] if m else None


def _has_number(text: str) -> bool:
    return re.search(r"\d", text) is not None


def _word_count(text: str) -> int:
    return len(_norm(text).split())


# -----------------------------
# Classification (chỉ để chọn FORMAT)
# -----------------------------
INTENT_REALTIME = "realtime_numbers"
INTENT_RECOMMEND = "recommendation"
INTENT_CALC = "calculation_from_inputs"
INTENT_CONCEPT = "concept_explanation"
INTENT_HOWTO = "howto_procedure"

REALTIME_HINTS = [
    "hiện tại", "hôm nay", "bây giờ", "mới nhất", "latest",
    "giá bao nhiêu", "p/e bao nhiêu", "p/b bao nhiêu", "eps bao nhiêu",
    "room ngoại", "market cap", "vốn hóa", "khối lượng hôm nay",
    "đang bao nhiêu", "bao nhiêu điểm", "lãi suất hôm nay",
]

RECOMMEND_HINTS = [
    "mua không", "bán không", "có nên mua", "có nên bán", "khuyến nghị",
    "target", "giá mục tiêu", "điểm mua", "điểm bán", "all in",
    "tư vấn đầu tư", "chốt lời", "cắt lỗ bao nhiêu",
]

CALC_HINTS = [
    "tính", "calculate", "bao nhiêu nếu", "giúp mình tính",
    "ví dụ mình có", "giá là", "eps là", "bvps là", "doanh thu",
    "lợi nhuận", "vốn chủ", "nợ vay", "capex", "cfo",
]

HOWTO_HINTS = [
    "cách", "làm sao", "như thế nào", "how to", "hướng dẫn",
    "đọc", "phân tích", "đánh giá", "so sánh", "checklist",
]

CONCEPT_HINTS = [
    "là gì", "meaning", "định nghĩa", "khái niệm", "công thức",
    "giải thích", "phân biệt",
]

_SMALLTALK_HINTS = [
    "bạn là ai", "ban la ai", "giới thiệu", "gioi thieu",
    "bạn làm được gì", "ban lam duoc gi", "bạn làm gì", "ban lam gi",
    "help", "cách dùng", "cach dung",
    "xin chào", "xin chao", "chào", "chao", "hello", "hi",
    "cảm ơn", "cam on", "thanks", "thank you",
]


def is_smalltalk(q: str) -> bool:
    t = _norm(q).lower()
    return any(k in t for k in _SMALLTALK_HINTS)


def classify_finance_intent(q: str) -> str:
    qq = _norm(q)

    if _has_any(qq, REALTIME_HINTS):
        return INTENT_REALTIME
    if _has_any(qq, RECOMMEND_HINTS):
        return INTENT_RECOMMEND

    # CALC chỉ khi có số + có cụm tính toán
    has_calc_phrase = _has_any(qq, ["bao nhiêu", "tính", "calculate", "giúp mình tính"])
    if _has_any(qq, CALC_HINTS) and has_calc_phrase and _has_number(qq):
        return INTENT_CALC

    if _has_any(qq, HOWTO_HINTS):
        return INTENT_HOWTO
    if _has_any(qq, CONCEPT_HINTS):
        return INTENT_CONCEPT

    return INTENT_CONCEPT


# -----------------------------
# Knowledge base (expandable)
# -----------------------------
KB: Dict[str, Dict[str, str]] = {
    "PE": {
        "definition": "P/E (Price-to-Earnings) là tỷ số giữa giá cổ phiếu và lợi nhuận trên mỗi cổ phần (EPS). Dùng để so sánh định giá giữa các doanh nghiệp cùng ngành/cùng giai đoạn.",
        "formula": "P/E = Price / EPS (EPS thường là EPS 4 quý gần nhất hoặc EPS dự phóng).",
        "interpretation": "- P/E cao: thị trường kỳ vọng tăng trưởng, hoặc lợi nhuận đang thấp tạm thời.\n- P/E thấp: có thể rẻ, hoặc doanh nghiệp rủi ro/tăng trưởng kém.\n- So sánh P/E nên theo ngành và chu kỳ.",
        "pitfalls": "- EPS âm → P/E không còn ý nghĩa.\n- EPS bất thường làm P/E “ảo”.\n- So sánh khác ngành dễ sai.\n- Trailing vs forward phải nói rõ.",
        "example": "Giá 50,000đ và EPS 5,000đ → P/E = 10."
    },
    "PB": {
        "definition": "P/B (Price-to-Book) là tỷ số giữa giá cổ phiếu và giá trị sổ sách trên mỗi cổ phần (BVPS). Hay dùng cho ngân hàng và doanh nghiệp tài sản lớn.",
        "formula": "P/B = Price / BVPS.",
        "interpretation": "- P/B cao thường đi kèm ROE cao.\n- P/B thấp có thể do ROE thấp hoặc rủi ro tài sản.",
        "pitfalls": "- Book value chịu ảnh hưởng kế toán.\n- Ngân hàng: xem NPL, dự phòng.\n- Nên xem P/B cùng ROE.",
        "example": "Giá 30, BVPS 20 → P/B = 1.5."
    },
    "EPS": {
        "definition": "EPS là lợi nhuận sau thuế thuộc cổ đông công ty mẹ chia cho số cổ phiếu lưu hành bình quân.",
        "formula": "EPS = Net income to parent / Avg. diluted shares.",
        "interpretation": "EPS tăng bền vững thường hỗ trợ định giá.",
        "pitfalls": "Pha loãng/one-off làm EPS méo.",
        "example": "LNST 1,000 tỷ, CP bình quân 500 triệu → EPS ≈ 2,000đ/cp."
    },
    "ROE": {
        "definition": "ROE đo hiệu quả sinh lời trên vốn chủ sở hữu.",
        "formula": "ROE = Net income / Avg. equity.",
        "interpretation": "ROE cao & ổn định thường tốt (tùy ngành).",
        "pitfalls": "ROE cao do đòn bẩy quá mức; lợi nhuận bất thường.",
        "example": "LNST 2,000; VCSH bình quân 20,000 → ROE=10%."
    },
    "DE": {
        "definition": "D/E đo đòn bẩy: nợ so với vốn chủ.",
        "formula": "D/E = Total liabilities (or interest-bearing debt) / Equity.",
        "interpretation": "D/E cao → rủi ro lãi suất/thanh khoản (tùy ngành).",
        "pitfalls": "Phải thống nhất định nghĩa nợ; xem thêm CFO/ICR/kỳ hạn nợ.",
        "example": "Nợ 30, VCSH 10 → D/E=3."
    },
    "CFO": {
        "definition": "CFO (Cash Flow from Operating Activities) là dòng tiền thuần từ hoạt động kinh doanh trong Báo cáo lưu chuyển tiền tệ (LCTT). Nó phản ánh tiền thật vào/ra từ hoạt động cốt lõi.",
        "formula": "Gián tiếp (phổ biến): CFO ≈ LNST + khấu hao ± thay đổi vốn lưu động ± điều chỉnh phi tiền.",
        "interpretation": "- CFO dương ổn định: hoạt động kinh doanh tạo tiền tốt.\n- CFO âm kéo dài: cần kiểm tra thu tiền, tồn kho, công nợ, hoặc giai đoạn mở rộng.",
        "pitfalls": "- Lợi nhuận cao nhưng CFO thấp/âm: rủi ro chất lượng lợi nhuận.\n- CFO biến động mạnh do vốn lưu động theo chu kỳ.\n- Cần xem nhiều kỳ, không chỉ 1 kỳ.",
        "example": "LNST 100, khấu hao 30, tăng phải thu 20, tăng phải trả 10 → CFO ≈ 120."
    },
}

TOPIC_ALIASES: List[Tuple[str, List[str]]] = [
    ("PE", ["p/e", "pe", "price to earnings"]),
    ("PB", ["p/b", "pb", "price to book"]),
    ("EPS", ["eps", "earnings per share"]),
    ("ROE", ["roe", "return on equity"]),
    ("DE", ["d/e", "debt to equity", "đòn bẩy", "no/von", "nợ/vốn", "nợ trên vốn"]),
    ("CFO", ["cfo", "cash flow from operating", "dòng tiền từ hoạt động kinh doanh", "dong tien tu hoat dong kinh doanh"]),
]


def detect_topic(q: str) -> Optional[str]:
    t = q.lower()
    for topic, keys in TOPIC_ALIASES:
        if any(k in t for k in keys):
            return topic
    return None


# -----------------------------
# Prompt strategy: NO "scope" words, soft redirect
# -----------------------------
def build_prompt_adaptive(
    q: str,
    intent: str,
    topic: Optional[str],
    ticker_guess: Optional[str],
    kb_pack: Dict[str, str],
) -> str:
    wc = _word_count(q)
    short_question = wc <= 10

    policy = """
Bạn là trợ lý AI thân thiện về tài chính/chứng khoán VN30.

NGUYÊN TẮC:
- Nếu câu hỏi liên quan tài chính/chứng khoán/đầu tư: trả lời thẳng, đúng trọng tâm, dễ hiểu.
- Nếu câu hỏi không liên quan (thời tiết, chính trị, giải trí...):
  + KHÔNG trả lời nội dung đó.
  + KHÔNG dùng các câu như “ngoài phạm vi/scope”.
  + Chỉ phản hồi 1 câu ngắn kiểu: “Mình không có thông tin về chủ đề đó.”
  + Sau đó kéo về tài chính bằng 1 câu hỏi gợi mở + 2–3 gợi ý câu hỏi tài chính.
- Không bịa số liệu thị trường hiện tại (giá, P/E hiện tại, vốn hóa, room ngoại...). Nếu người dùng hỏi số realtime mà chưa có tool dữ liệu,
  hãy nói rõ cần dữ liệu gì để tính/đánh giá.
- Văn phong: tự nhiên, ngắn gọn, không lan man.
""".strip()

    if is_smalltalk(q):
        fmt = """
FORMAT:
- Trả lời 1–2 câu thân thiện.
- Hỏi lại 1 câu để chuyển sang tài chính/chứng khoán.
- Gợi ý 2–3 câu hỏi phù hợp.
""".strip()

    elif intent == INTENT_HOWTO:
        fmt = """
FORMAT:
1) Mục tiêu (1 câu).
2) Checklist/steps (5–10 bullet).
3) Lưu ý/bẫy (2–4 bullet).
4) Nếu cần thêm dữ liệu: hỏi 1–2 câu ngắn.
""".strip()

    elif intent == INTENT_CALC:
        fmt = """
FORMAT:
1) Công thức.
2) Thay số từng bước.
3) Kết quả + diễn giải 1–2 câu.
4) Nếu thiếu dữ liệu: liệt kê dữ liệu cần.
""".strip()

    elif intent == INTENT_REALTIME:
        fmt = """
FORMAT:
- Nếu thiếu dữ liệu realtime: nói rõ bạn chưa có số realtime.
- Đưa 2 lựa chọn:
  (1) Giải thích khái niệm/cách tự tính
  (2) Người dùng cung cấp số liệu để bạn tính/diễn giải
""".strip()

    elif intent == INTENT_RECOMMEND:
        fmt = """
FORMAT:
- Không khẳng định “mua/bán chắc chắn”.
- Hỏi 2–3 câu để hiểu bối cảnh (horizon, rủi ro, mục tiêu).
- Đưa checklist quyết định + rủi ro cần lưu ý.
""".strip()

    else:
        if short_question:
            fmt = """
FORMAT:
1) Trả lời ngắn 1–2 câu (định nghĩa/kết luận).
2) 3–6 bullet (ý nghĩa, dùng khi nào).
3) (Nếu cần) 1 ví dụ ngắn (số giả lập).
""".strip()
        else:
            fmt = """
FORMAT:
1) Trả lời ngắn 1–2 câu (định nghĩa/kết luận).
2) Giải thích chi tiết (bullet).
3) (Nếu liên quan) công thức/cách tính.
4) Bẫy thường gặp (2–4 bullet).
5) Ví dụ minh hoạ (số giả lập).
""".strip()

    anchor = f"""
KIẾN THỨC GỢI Ý (nếu phù hợp, ưu tiên dùng và không mâu thuẫn):
- Definition: {kb_pack.get("definition","")}
- Formula: {kb_pack.get("formula","")}
- Interpretation: {kb_pack.get("interpretation","")}
- Pitfalls: {kb_pack.get("pitfalls","")}
- Example: {kb_pack.get("example","")}
""".strip()

    return f"""
{policy}

CÂU HỎI:
{q}

{anchor}

{fmt}

Ngôn ngữ: tiếng Việt. Đúng trọng tâm, dễ hiểu, không lan man.
""".strip()


def answer_finance_qa(
    user_query: str,
    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> FinanceQAResult:
    q = _norm(user_query)
    intent = classify_finance_intent(q)
    topic = detect_topic(q)
    ticker = _extract_ticker_guess(q)

    kb_pack = KB.get(topic or "", {})

    prompt = build_prompt_adaptive(
        q=q,
        intent=intent,
        topic=topic,
        ticker_guess=ticker,
        kb_pack=kb_pack,
    )

    ans = llm_text(prompt, provider=llm_provider, model=llm_model).strip()

    return FinanceQAResult(
        answer=ans,
        trace={"mode": "finance_qa", "intent": intent, "topic": topic, "ticker_guess": ticker}
    )
