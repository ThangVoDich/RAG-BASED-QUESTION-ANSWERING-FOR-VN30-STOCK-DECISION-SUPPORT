# -*- coding: utf-8 -*-
"""
VietstockFinance - Export Báo cáo tài chính (Truy xuất dữ liệu)
- Dùng Playwright storage_state (vietstock_state.json) đã login sẵn
- Bắt buộc: click "Một kỳ" -> click sub-radio "Kỳ" -> dropdown Quý/Năm mới enable
- Export từng báo cáo một (BCDKT/KQKD/LCTT) để khỏi lẫn bảng
- Lưu CSV + JSON schema giống code SSC (financial_statement)
- Skip LCTT cho Q2/Q3/Q4 (theo yêu cầu)
"""

import re
import json
import uuid
import time
import math
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone, date
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import pandas as pd
from io import StringIO

from playwright.sync_api import sync_playwright

URL_BCTC = "https://finance.vietstock.vn/truy-xuat-du-lieu/bao-cao-tai-chinh.htm"

TAB_TO_STATEMENT = {
    "BCDKT": "balance_sheet",
    "KQKD": "income_statement",
    "LCTT": "cashflow",
}

REPORT_LABELS = {
    "BCDKT": "Cân đối kế toán",
    "KQKD": "Kết quả kinh doanh",
    "LCTT": "Lưu chuyển tiền tệ",
}

VN_PERIOD_LABEL = {
    "FY": "năm",
    "Q1": "Quý 1",
    "Q2": "Quý 2",
    "Q3": "Quý 3",
    "Q4": "Quý 4",
    "H1": "6 tháng đầu năm",
    "9M": "9 tháng đầu năm",
}

# VN30 banking tickers (used to select cashflow method)
BANK_SYMBOLS = {
    "ACB","BID","CTG","HDB","MBB","SHB","SSB","STB","TCB","TPB","VCB","VIB","VPB",
}

def _is_bank_symbol(symbol: str) -> bool:
    return (symbol or "").strip().upper() in BANK_SYMBOLS


def _find_lctt_section_idx(df: pd.DataFrame, want: str) -> int | None:
    # want: 'truc tiep' or 'gian tiep' (without accents)
    if df is None or df.empty:
        return None
    want = (want or '').strip().lower()
    for i in range(len(df)):
        try:
            row = df.iloc[i]
        except Exception:
            continue
        parts = []
        for v in row.values:
            if v is None:
                continue
            sv = str(v).strip()
            if not sv or sv.lower() in ('nan', 'none'):
                continue
            parts.append(sv)
        joined = ' '.join(parts)
        t = _strip_accents_lower(joined)
        if 'luu chuyen tien te' in t:
            if want == 'truc tiep' and 'truc tiep' in t:
                return i
            if want == 'gian tiep' and 'gian tiep' in t:
                return i
    return None


def _filter_cashflow_df_by_method(df: pd.DataFrame, prefer_vn: str):
    """
    Filter cashflow (LCTT) table to keep ONLY one method section inside the exported table:
      - "LƯU CHUYỂN TIỀN TỆ GIÁN TIẾP"  OR  "LƯU CHUYỂN TIỀN TỆ TRỰC TIẾP"

    Keeps the meta header rows at the top (Kỳ/năm, kiểm toán, ngày công bố, ...),
    then keeps the preferred section block and removes the other section block entirely.

    Returns: (df_filtered, ok: bool, removed_rows: int)
    """
    if df is None or df.empty:
        return df, False, 0

    prefer_norm = _strip_accents_lower(prefer_vn)
    want = "truc tiep" if "truc tiep" in prefer_norm else "gian tiep"
    other = "gian tiep" if want == "truc tiep" else "truc tiep"

    idx_want = _find_lctt_section_idx(df, want)
    idx_other = _find_lctt_section_idx(df, other)

    if idx_want is None:
        return df, False, 0

    # Meta rows are before the first section heading (whichever comes first)
    idxs = [x for x in [idx_want, idx_other] if x is not None]
    meta_end = min(idxs) if idxs else 0

    start = idx_want
    end = idx_other if (idx_other is not None and idx_other > start) else len(df)

    try:
        df_meta = df.iloc[:meta_end]
        df_body = df.iloc[start:end]
        df_out = pd.concat([df_meta, df_body], ignore_index=True)
        removed = int(len(df) - len(df_out))
        return df_out, True, removed
    except Exception:
        return df, False, 0


# =========================
# Helpers: text / numbers
# =========================
def _strip_accents_lower(s: str) -> str:
    s = (s or "").strip().lower()
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_number(v) -> Optional[float]:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    s = str(v).strip()
    if not s or s.lower() in ("nan", "none", "-", "—"):
        return None
    s = s.replace("\u00a0", " ").strip()

    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()

    s2 = re.sub(r"[^\d,.\-]", "", s)
    if s2.count(",") >= 1 and s2.count(".") == 0:
        s2 = s2.replace(",", "")
    elif s2.count(".") >= 1 and s2.count(",") == 0:
        s2 = s2.replace(".", "")
    else:
        if s2.count(",") >= 1 and s2.count(".") == 1:
            s2 = s2.replace(",", "")

    try:
        x = float(s2)
        return -x if neg else x
    except Exception:
        return None

def _df_has_enough_numeric_data(df: pd.DataFrame, tab: str) -> Tuple[bool, int]:
    """Heuristic to detect 'no data' exports.

    Vietstock sometimes returns a table that only contains labels (1 column) or almost no numeric cells
    when the selected period/report has no published data yet. In that case we should NOT save CSV/JSON.
    Returns (ok, numeric_cells_count).
    """
    if df is None or df.empty:
        return False, 0
    if df.shape[1] < 2:
        return False, 0

    tab = (tab or "").strip().upper()
    min_cells_map = {"BCDKT": 20, "KQKD": 10, "LCTT": 15}
    min_cells = int(min_cells_map.get(tab, 10))

    label_col = df.columns[0]
    value_cols = list(df.columns[1:])

    meta_kw = [
        "ky/nam", "ky nam", "trang thai", "cong ty kiem toan", "y kien kiem toan",
        "ngay cong bo bao cao", "ma ck", "don vi",
    ]

    def is_meta_label(s: str) -> bool:
        t = _strip_accents_lower(s or "")
        return any(k in t for k in meta_kw)

    numeric = 0
    for _, row in df.iterrows():
        lab = str(row.get(label_col, "")).strip()
        if is_meta_label(lab):
            continue
        for c in value_cols:
            v = row.get(c)
            if v is None:
                continue
            sv = str(v).strip()
            if not sv or sv.lower() in ("nan", "none", "-", "—"):
                continue
            # skip date-like
            if re.fullmatch(r"\d{1,2}[-/]\d{1,2}[-/]\d{4}", sv):
                continue
            if parse_number(sv) is not None:
                numeric += 1

    return (numeric >= min_cells), numeric



def infer_unit(text: str) -> str:
    """Vietstock tables are in VND; we store unit as 'Đ' (Vietnamese đồng)."""
    return "Đ"


def infer_scope(text: str) -> str:
    t = _strip_accents_lower(text or "")
    if "hop nhat" in t:
        return "consolidated"
    if "cong ty me" in t or re.search(r"\bme\b", t):
        return "parent_only"
    return "unknown"


def make_period_info(year: int, period: str) -> Dict:
    period = period.upper().strip()
    y = int(year)

    if period == "FY":
        start = date(y, 1, 1)
        end = date(y, 12, 31)
        return {
            "period_type": "annual",
            "fiscal_year": y,
            "fiscal_quarter": None,
            "period_start": start.isoformat(),
            "period_end": end.isoformat(),
            "period_label": f"FY/{y}",
            "report_release_date": None,
        }

    if period in ("Q1", "Q2", "Q3", "Q4"):
        q = int(period[1])
        start_map = {1: (1, 1), 2: (4, 1), 3: (7, 1), 4: (10, 1)}
        end_map = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
        sm, sd = start_map[q]
        em, ed = end_map[q]
        start = date(y, sm, sd)
        end = date(y, em, ed)
        return {
            "period_type": "quarter",
            "fiscal_year": y,
            "fiscal_quarter": q,
            "period_start": start.isoformat(),
            "period_end": end.isoformat(),
            "period_label": f"Q{q}/{y}",
            "report_release_date": None,
        }

    if period == "H1":
        start = date(y, 1, 1)
        end = date(y, 6, 30)
        return {
            "period_type": "semiannual",
            "fiscal_year": y,
            "fiscal_quarter": None,
            "period_start": start.isoformat(),
            "period_end": end.isoformat(),
            "period_label": f"H1/{y}",
            "report_release_date": None,
        }

    if period == "9M":
        start = date(y, 1, 1)
        end = date(y, 9, 30)
        return {
            "period_type": "nine_month",
            "fiscal_year": y,
            "fiscal_quarter": None,
            "period_start": start.isoformat(),
            "period_end": end.isoformat(),
            "period_label": f"9M/{y}",
            "report_release_date": None,
        }

    raise ValueError(f"Unsupported period={period}. Use FY, Q1..Q4, H1, 9M")


def extract_release_date_from_text(page_text: str) -> Optional[str]:
    if not page_text:
        return None
    m = re.search(r"Ngày\s+công\s+bố\s+báo\s+cáo\s*[:\-]?\s*(\d{2}[-/]\d{2}[-/]\d{4})", page_text, flags=re.I)
    if not m:
        return None
    d = m.group(1).replace("/", "-")
    try:
        dd, mm, yyyy = d.split("-")
        return f"{yyyy}-{mm}-{dd}"
    except Exception:
        return None


def extract_release_date_from_df(df: pd.DataFrame) -> Optional[str]:
    """Prefer extracting 'Ngày công bố báo cáo' from the exported table itself.

    Returns ISO date YYYY-MM-DD if found.
    """
    if df is None or df.empty:
        return None

    # Search each row for the keyword, then parse the first dd-mm-yyyy / dd/mm/yyyy occurrence.
    for i in range(len(df)):
        try:
            row = df.iloc[i]
        except Exception:
            continue

        parts = []
        for v in row.values:
            if v is None:
                continue
            sv = str(v).strip()
            if not sv or sv.lower() in ("nan", "none"):
                continue
            parts.append(sv)

        joined = " ".join(parts)
        joined_norm = _strip_accents_lower(joined)
        if "ngay cong bo bao cao" in joined_norm:
            m = re.search(r"(\d{2})[-/](\d{2})[-/](\d{4})", joined)
            if not m:
                # try normalized string (already lowered without accents)
                m = re.search(r"(\d{2})[-/](\d{2})[-/](\d{4})", joined_norm)
            if m:
                dd, mm, yyyy = m.group(1), m.group(2), m.group(3)
                return f"{yyyy}-{mm}-{dd}"

    return None


def df_to_items_generic(df: pd.DataFrame) -> List[Dict]:
    if df is None or df.empty:
        return []

    df2 = df.copy().dropna(how="all")
    cols = list(df2.columns)
    if len(cols) < 2:
        return []

    col_line = cols[0]
    col_code = cols[1]

    # If this is key-value (2 columns) export, treat column 2 as value (no code).
    if len(cols) == 2:
        items = []
        for _, row in df2.iterrows():
            line_item = str(row.get(col_line, "")).strip()
            if not line_item or line_item.lower() in ("nan", "none"):
                continue
            items.append({
                "line_item": line_item,
                "code": None,
                "value": parse_number(row.get(col_code)),
                "value_prior": None,
            })
        return items

    numeric_cols = cols[2:] if len(cols) >= 3 else []

    items = []
    for _, row in df2.iterrows():
        line_item = str(row.get(col_line, "")).strip()
        if not line_item or line_item.lower() in ("nan", "none"):
            continue

        code = row.get(col_code)
        code_s = str(code).strip() if code is not None else None
        if code_s and code_s.lower() in ("nan", "none"):
            code_s = None

        value = None
        value_prior = None
        if numeric_cols:
            value = parse_number(row.get(numeric_cols[-1]))
            if len(numeric_cols) >= 2:
                value_prior = parse_number(row.get(numeric_cols[-2]))
        else:
            value = parse_number(row.get(col_code))

        items.append({
            "line_item": line_item,
            "code": code_s,
            "value": value,
            "value_prior": value_prior,
        })
    return items


def build_financial_statement_doc(
    symbol: str,
    company_name: str,
    report_title: str,
    tab: str,
    df_norm: pd.DataFrame,
    page_url: str,
    attachments: list,
    page_text: str,
    period_info: dict
):
    statement_type = TAB_TO_STATEMENT.get(tab, "other")
    scope = infer_scope((company_name or "") + "\n" + (report_title or "") + "\n" + (page_text or ""))
    unit = infer_unit(page_text or "")

    items = df_to_items_generic(df_norm)
    derived_metrics = {}

    attachment_urls = [a.get("url") for a in attachments if a.get("url")]
    filing_url = attachment_urls[0] if attachment_urls else page_url

    ingested_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    period_label = period_info.get("period_label")

    title = f"{symbol} | {company_name} | {statement_type} | {period_label or 'unknown_period'}"

    preview_lines = []
    for it in items[:120]:
        preview_lines.append(f"- {it.get('line_item')} | value={it.get('value')} | prior={it.get('value_prior')}")
    text = "\n".join([
        f"Symbol: {symbol}",
        f"Company: {company_name}",
        f"Report title: {report_title}",
        f"Statement: {statement_type}",
        f"Scope: {scope}",
        f"Period: {period_label}",
        f"Unit: {unit}",
        f"Evidence: {filing_url}",
        "",
        "Line items:",
        *preview_lines
    ])

    uid_seed = f"{symbol}|{company_name}|{statement_type}|{period_info.get('period_end')}|{filing_url}"
    doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, uid_seed))

    return {
        "id": doc_id,
        "doc_type": "financial_statement",
        "statement_type": statement_type,

        "symbol": symbol,
        "company_name": company_name,

        "title": title,
        "text": text,

        "scope": scope,
        "audited": False,
        "standard": "VAS",

        "period_type": period_info.get("period_type"),
        "fiscal_year": period_info.get("fiscal_year"),
        "fiscal_quarter": period_info.get("fiscal_quarter"),
        "period_start": period_info.get("period_start"),
        "period_end": period_info.get("period_end"),
        "period_label": period_label,

        "currency": "VND",
        "unit": unit,

        "report_release_date": period_info.get("report_release_date"),
        "ingested_at": ingested_at,

        "filing_url": filing_url,
        "attachment_url": attachment_urls,
        "report_name": report_title,

        "notes_available": False,
        "items": items,
        "derived_metrics": derived_metrics
    }


# =========================
# Playwright: click đúng "Kỳ"
# =========================
def _ensure_radio_one_period(page) -> None:
    # Click "Một kỳ" (tầng 1)
    page.evaluate(r"""
    () => {
      const panel = Array.from(document.querySelectorAll("body *"))
        .find(el => (el.innerText||"").includes("Báo cáo tài chính") && el.querySelector("input[type=radio]"));
      if (!panel) return false;

      const t = Array.from(panel.querySelectorAll("*"))
        .find(e => (e.innerText||"").trim() === "Một kỳ");
      if (!t) return false;

      let p = t;
      for (let i=0;i<12;i++){
        if (!p) break;
        const r = p.querySelector && p.querySelector("input[type=radio]");
        if (r){ r.click(); return true; }
        p = p.parentElement;
      }
      t.click();
      return true;
    }
    """)
    page.wait_for_timeout(300)


def _ensure_subradio_ky(page) -> None:
    # Click "Kỳ" (tầng 2) để dropdown Quý/Năm enable
    page.evaluate(r"""
    () => {
      const panel = Array.from(document.querySelectorAll("body *"))
        .find(el => (el.innerText||"").includes("Báo cáo tài chính") && el.querySelector("input[type=radio]"));
      if (!panel) return false;

      const kyNode = Array.from(panel.querySelectorAll("*"))
        .find(e => (e.innerText||"").trim() === "Kỳ");
      if (!kyNode) return false;

      let p = kyNode;
      for (let i=0;i<12;i++){
        if (!p) break;
        const r = p.querySelector && p.querySelector("input[type=radio]");
        if (r){ r.click(); return true; }
        p = p.parentElement;
      }
      kyNode.click();
      return true;
    }
    """)
    page.wait_for_timeout(300)


def _find_period_selects(page):
    selects = page.locator("select")
    n = selects.count()
    period_sel = None
    year_sel = None

    for i in range(n):
        sel = selects.nth(i)
        try:
            if not sel.is_visible():
                continue
        except Exception:
            continue
        try:
            opts = sel.locator("option").all_inner_texts()
        except Exception:
            continue

        opts_norm = [_strip_accents_lower(x) for x in opts]
        if any("quy 1" in o or "6 thang" in o or "9 thang" in o or o.strip() == "nam" for o in opts_norm):
            period_sel = sel
            continue

        if len(opts_norm) >= 5 and all(re.fullmatch(r"\d{4}", (o or "").strip()) for o in opts_norm if o.strip()):
            year_sel = sel
            continue

    return period_sel, year_sel


def _wait_selects_enabled(page, timeout_ms: int = 15000) -> None:
    t0 = time.time()
    while (time.time() - t0) * 1000 < timeout_ms:
        psel, ysel = _find_period_selects(page)
        ok = (psel is not None and ysel is not None)
        if ok:
            try:
                dis1 = psel.get_attribute("disabled")
                dis2 = ysel.get_attribute("disabled")
                if dis1 is None and dis2 is None:
                    return
            except Exception:
                pass
        page.wait_for_timeout(250)
    raise RuntimeError("Dropdown Kỳ/Năm chưa enable (chưa click đúng 'Kỳ' hoặc trang render chậm).")


def _set_select_by_label(select_loc, label: str) -> None:
    try:
        select_loc.select_option(label=label)
        return
    except Exception:
        pass
    try:
        opt = select_loc.locator("option").filter(has_text=re.compile(re.escape(label), re.I)).first
        v = opt.get_attribute("value")
        if v is not None:
            select_loc.select_option(value=v)
            return
    except Exception:
        pass


def _set_symbol(page, symbol: str) -> None:
    symbol = (symbol or "").strip().upper()
    # Robust: dùng xpath theo label "Mã CK" nếu có
    candidates = [
        "xpath=(//*[contains(normalize-space(.),'Mã CK')]/following::input[1])[1]",
        "input[placeholder*='Mã' i]",
        "input[type='text']",
    ]
    box = None
    for sel in candidates:
        loc = page.locator(sel).first
        try:
            if loc.count() > 0 and loc.is_visible():
                box = loc
                break
        except Exception:
            continue
    if box is None:
        raise RuntimeError("Không tìm thấy ô nhập Mã CK.")

    box.click()
    box.fill(symbol)
    try:
        box.press("Enter")
    except Exception:
        pass
    page.wait_for_timeout(300)


def _set_only_one_report(page, tab: str) -> None:
    want = REPORT_LABELS[tab]
    page.evaluate(
        r"""
    (want) => {
      const panel = Array.from(document.querySelectorAll("body *"))
        .find(el => (el.innerText||"").includes("Báo cáo tài chính") && el.querySelector("input[type=checkbox]"));
      if (!panel) return false;

      const labels = ["Cân đối kế toán", "Kết quả kinh doanh", "Lưu chuyển tiền tệ"];
      for (const lb of labels){
        const node = Array.from(panel.querySelectorAll("*"))
          .find(e => (e.innerText||"").trim() === lb);
        if (!node) continue;

        let p = node, cb = null;
        for (let i=0;i<12;i++){
          if (!p) break;
          cb = p.querySelector && p.querySelector("input[type=checkbox]");
          if (cb) break;
          p = p.parentElement;
        }
        if (!cb) continue;

        cb.checked = (lb === want);
        cb.dispatchEvent(new Event("change", {bubbles:true}));
      }
      return true;
    }
    """,
        want
    )
    page.wait_for_timeout(200)


def _set_cashflow_method(page, prefer_label: str) -> bool:
    """Chọn phương pháp LCTT: 'Trực tiếp' hoặc 'Gián tiếp' nếu UI có lựa chọn.
    Trả về True nếu click được, False nếu không tìm thấy (không raise).
    """
    prefer_label = (prefer_label or "").strip()
    if not prefer_label:
        return False

    ok = False
    try:
        ok = bool(page.evaluate(r"""
        (prefer) => {
          const targets = [
            prefer,
            prefer.toUpperCase(),
            `Lưu chuyển tiền tệ ${prefer.toLowerCase()}`,
            `LƯU CHUYỂN TIỀN TỆ ${prefer.toUpperCase()}`
          ].map(x => (x||"").trim());

          const nodes = Array.from(document.querySelectorAll('body *'));
          const hit = nodes.find(el => {
            const t = (el.innerText || '').trim();
            return targets.includes(t);
          });

          const clickInputNear = (node) => {
            let p = node;
            for (let i=0;i<14;i++){
              if (!p) break;
              const r = p.querySelector && p.querySelector("input[type=radio], input[type=checkbox]");
              if (r){ r.click(); return true; }
              p = p.parentElement;
            }
            node && node.click && node.click();
            return true;
          };

          if (hit) return clickInputNear(hit);

          // fallback: find any element that contains BOTH 'Lưu chuyển tiền tệ' and prefer
          const hit2 = nodes.find(el => {
            const t = (el.innerText || '').trim().toLowerCase();
            return t.includes('lưu chuyển tiền tệ') && t.includes(prefer.trim().toLowerCase());
          });
          if (hit2) return clickInputNear(hit2);

          // fallback: find short label 'Trực tiếp/Gián tiếp' near any cashflow section
          const shortHit = nodes.find(el => (el.innerText||'').trim() === prefer.trim());
          if (shortHit) return clickInputNear(shortHit);

          return false;
        }
        """, prefer_label))
    except Exception:
        ok = False

    if ok:
        try:
            page.wait_for_timeout(150)
        except Exception:
            pass
    return ok


def _click_xem(page) -> None:
    # robust click
    try:
        btn = page.get_by_role("button", name=re.compile(r"^Xem$", re.I))
        if btn.count() > 0:
            btn.first.click()
            page.wait_for_timeout(350)
            return
    except Exception:
        pass

    # fallback: find any button/a contains "Xem"
    page.locator("xpath=(//button[contains(normalize-space(.),'Xem')])[1] | (//a[contains(normalize-space(.),'Xem')])[1]").first.click()
    page.wait_for_timeout(350)


def _pick_best_table_outer_html(page) -> str:
    tables = page.locator("table")
    n = tables.count()
    best_html = None
    best_score = -1

    for i in range(n):
        t = tables.nth(i)
        try:
            txt = t.inner_text(timeout=2000) or ""
            html = t.evaluate("el => el.outerHTML") or ""
        except Exception:
            continue

        tn = _strip_accents_lower(txt)
        score = 0
        if "ms" in tn or "ma so" in tn:
            score += 12
        if "tai san" in tn or "nguon von" in tn or "doanh thu" in tn or "luu chuyen" in tn:
            score += 12
        score += min(len(txt) // 200, 60)
        score += min(len(html) // 2000, 60)

        if score > best_score:
            best_score = score
            best_html = html

    if not best_html:
        raise RuntimeError("Không tìm thấy bảng <table> để parse.")
    return best_html


def _parse_table_to_df(table_html: str) -> pd.DataFrame:
    dfs = pd.read_html(StringIO(table_html))
    if not dfs:
        raise RuntimeError("read_html không parse ra bảng.")
    dfs = sorted(dfs, key=lambda d: d.shape[0] * d.shape[1], reverse=True)
    return dfs[0]


def _format_kyn(year: int, period: str) -> str:
    period = (period or "").upper()
    if period == "H1":
        return f"6 tháng/{year}"
    if period == "9M":
        return f"9 tháng/{year}"
    if period == "FY":
        return f"Năm/{year}"
    if period in ("Q1","Q2","Q3","Q4"):
        return f"Quý {period[-1]}/{year}"
    return f"{period}/{year}"


def _pick_value_column(df: pd.DataFrame, year: int) -> str:
    cols = list(df.columns)
    if len(cols) <= 1:
        return cols[-1]
    year_s = str(year)
    # Prefer columns containing the target year (and not the prior year if both exist)
    candidates = [c for c in cols[1:] if year_s in str(c)]
    if candidates:
        # If multiple, prefer the one that also contains common period phrases (9 tháng/6 tháng/quý/năm)
        pri = []
        for c in candidates:
            s = str(c).lower()
            score = 0
            if "9" in s and "tháng" in s:
                score += 3
            if "6" in s and "tháng" in s:
                score += 3
            if "quý" in s:
                score += 2
            if "năm" in s:
                score += 1
            pri.append((score, c))
        pri.sort(key=lambda x: x[0], reverse=True)
        return pri[0][1]
    # Fallback to the rightmost column (often current period)
    return cols[-1]


def _ensure_kv_df(df: pd.DataFrame, symbol: str, year: int, period: str, period_info: dict) -> pd.DataFrame:
    """Ensure the exported CSV is 2-column key-value:
    col0 = labels, col1 header = symbol.
    If df is already KV (2 cols, col1 == symbol), returns as-is.
    """
    if df is None or df.empty:
        return df

    cols = list(df.columns)
    if len(cols) == 2 and str(cols[1]).strip().upper() == symbol:
        return df

    label_col = cols[0]
    val_col = _pick_value_column(df, year)

    rows = []
    rows.append(("Mã CK", symbol))
    rows.append(("Kỳ/năm", _format_kyn(year, period)))
    # optional release date if already in period_info
    if period_info and period_info.get("report_release_date"):
        rows.append(("Ngày công bố báo cáo", period_info.get("report_release_date")))

    for _, r in df.iterrows():
        lab = r.get(label_col)
        if lab is None:
            continue
        lab_s = str(lab).strip()
        if not lab_s or lab_s.lower() in ("nan", "none"):
            continue
        val = r.get(val_col)
        # Keep raw as-is (string/number)
        rows.append((lab_s, val))

    return pd.DataFrame(rows, columns=["Mã CK", symbol])
    return dfs[0]


# =========================
# Core export
# =========================
@dataclass
class ExportConfig:
    state_path: str
    out_dir: str
    headless: bool = True
    slow_mo: int = 0
    ready_timeout_ms: int = 90000
    min_wait_ms: int = 1500
    skip_lctt_q234: bool = True
    generate_report: bool = True
    report_mode: str = "auto"  # auto|bank|corp
    report_out_subdir: str = "_report"


def export_one(symbol: str, year: int, period: str, tabs: Tuple[str, ...], cfg: ExportConfig, log_fn=print) -> None:
    symbol = (symbol or "").strip().upper()
    period = period.upper().strip()

    if period not in VN_PERIOD_LABEL:
        raise ValueError(f"period không hợp lệ: {period} (FY/Q1/Q2/Q3/Q4/H1/9M)")

    period_info = make_period_info(year, period)

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=cfg.headless, slow_mo=cfg.slow_mo)
        context = browser.new_context(storage_state=cfg.state_path)
        page = context.new_page()
        page.set_default_timeout(cfg.ready_timeout_ms)

        log_fn(f"[NAV] {URL_BCTC}")
        page.goto(URL_BCTC, wait_until="domcontentloaded")
        page.wait_for_timeout(int(cfg.min_wait_ms))

        log_fn(f"[SET] Symbol={symbol}")
        _set_symbol(page, symbol)

        # ✅ IMPORTANT: One period -> Subradio Ky
        log_fn("[SET] Mode='Một kỳ'")
        _ensure_radio_one_period(page)

        log_fn("[SET] Subradio='Kỳ'")
        _ensure_subradio_ky(page)

        _wait_selects_enabled(page, timeout_ms=min(cfg.ready_timeout_ms, 20000))

        period_sel, year_sel = _find_period_selects(page)
        if period_sel is None or year_sel is None:
            raise RuntimeError("Không tìm thấy dropdown Kỳ/Năm sau khi click 'Kỳ'.")

        vn_period = VN_PERIOD_LABEL[period]
        log_fn(f"[SET] Period={vn_period} | Year={year}")
        _set_select_by_label(period_sel, vn_period)
        _set_select_by_label(year_sel, str(year))
        page.wait_for_timeout(400)

        # read page text once
        page_text = ""
        try:
            page_text = page.inner_text("body")
        except Exception:
            pass

        release_iso = extract_release_date_from_text(page_text)
        if release_iso:
            period_info["report_release_date"] = release_iso

        base_dir = out / symbol / f"{year}_{period}"
        base_dir.mkdir(parents=True, exist_ok=True)
        json_dir = base_dir / "_json"
        json_dir.mkdir(parents=True, exist_ok=True)
        
        # JSONL file aggregates all exported statements for this symbol & period.
        # Since we re-export the same period often, we truncate it at the start of each run
        # to avoid mixing old (possibly unfiltered) records with the latest run.
        jsonl_path = base_dir / f"{symbol}_financial_statement.jsonl"
        try:
            jsonl_path.write_text("", encoding="utf-8")
        except Exception:
            # If truncation fails, we will still append below.
            pass


        for tab in [t.strip().upper() for t in tabs if t.strip()]:
            if tab not in REPORT_LABELS:
                continue

            # ✅ skip LCTT for Q2/Q3/Q4 (as requested)
            if cfg.skip_lctt_q234 and tab == "LCTT" and period in ("Q2", "Q3", "Q4"):
                log_fn(f"[SKIP] {tab} (skip LCTT for {period})")
                continue

            log_fn(f"[REPORT] {tab} - {REPORT_LABELS[tab]}")
            _set_only_one_report(page, tab)
            # LCTT method selection is handled by filtering rows in the exported table (no UI toggle).

            log_fn("  [ACTION] Click Xem")
            _click_xem(page)

            # wait render
            page.wait_for_timeout(int(cfg.min_wait_ms))

            table_html = _pick_best_table_outer_html(page)
            df = _parse_table_to_df(table_html)
                        # ✅ Filter LCTT table by method *inside* the exported table (Vietstock usually contains BOTH sections)
            if tab == "LCTT":
                prefer = "Trực tiếp" if _is_bank_symbol(symbol) else "Gián tiếp"
                before = len(df)
                df2, ok, removed = _filter_cashflow_df_by_method(df, prefer)
                if ok:
                    df = df2
                    log_fn(f"  [FILTER] LCTT giữ '{prefer}', đã xóa {removed} dòng của method còn lại (rows: {before} -> {len(df)}).")
                else:
                    log_fn("  [WARN] Không tìm thấy section LCTT Trực tiếp/Gián tiếp trong bảng (giữ nguyên).")


            # Prefer release date from the table itself (more reliable than page body text).
            df_release = extract_release_date_from_df(df)
            if df_release:
                period_info["report_release_date"] = df_release

            
            # Skip saving if the table has no real numeric data (common when Vietstock has not published that period yet)
            ok_data, numeric_cells = _df_has_enough_numeric_data(df, tab)
            if not ok_data:
                log_fn(f"  [SKIP] Không có số liệu ({tab}). numeric_cells={numeric_cells}. Không lưu CSV/JSON.")
                # Clean old artifacts if they exist (avoid stale data)
                old_csv = base_dir / f"{symbol}_{year}_{period}_{tab}.csv"
                old_json = (base_dir / "_json") / f"{symbol}_{year}_{period}_{tab}.json"
                try:
                    if old_csv.exists():
                        old_csv.unlink()
                    if old_json.exists():
                        old_json.unlink()
                except Exception:
                    pass
                continue

            csv_path = base_dir / f"{symbol}_{year}_{period}_{tab}.csv"
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")

            company_name = symbol  # nếu sau này bạn muốn lấy tên công ty, mình sẽ bổ sung
            report_title = f"VietstockFinance | BCTC | {period_info.get('period_label')} | {REPORT_LABELS[tab]}"
            doc = build_financial_statement_doc(
                symbol=symbol,
                company_name=company_name,
                report_title=report_title,
                tab=tab,
                df_norm=df,
                page_url=page.url,
                attachments=[],
                page_text=page_text,
                period_info=period_info,
            )

            json_path = json_dir / f"{symbol}_{year}_{period}_{tab}.json"
            json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
            with open(jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")

            log_fn(f"  [OK] CSV : {csv_path}")
            log_fn(f"  [OK] JSON: {json_path}")

        # =========================
        
        # =========================
        # Optional: generate consolidated Markdown report after export
        # Uses user's report.py (same folder) and produces:
        #   {base_dir}/_report/report.md
        #   {base_dir}/_report/summary.json
        # =========================
        if getattr(cfg, "generate_report", False):
            try:
                # Only run if all 3 required CSVs exist
                bcdkt_csv = base_dir / f"{symbol}_{year}_{period}_BCDKT.csv"
                kqkd_csv  = base_dir / f"{symbol}_{year}_{period}_KQKD.csv"
                lctt_csv  = base_dir / f"{symbol}_{year}_{period}_LCTT.csv"
                if not (bcdkt_csv.exists() and kqkd_csv.exists() and lctt_csv.exists()):
                    log_fn("  [WARN] Skip report: missing one of BCDKT/KQKD/LCTT CSV.")
                else:
                    # Try import-style first (fast, no subprocess). Falls back to build_report(...) if wrapper missing.
                    import importlib
                    report_mod = importlib.import_module("report")

                    report_out = base_dir / getattr(cfg, "report_out_subdir", "_report")
                    report_out.mkdir(parents=True, exist_ok=True)

                    mode = getattr(cfg, "report_mode", "auto")

                    if hasattr(report_mod, "generate_report_from_export_dir"):
                        # Our wrapper (recommended)
                        data, md, md_path, js_path = report_mod.generate_report_from_export_dir(
                            export_dir=str(base_dir),
                            symbol=symbol,
                            year=year,
                            period=period,
                            mode=mode,
                            outdir=str(report_out),
                        )
                    elif hasattr(report_mod, "build_report"):
                        # Your original report.py API
                        data, md = report_mod.build_report(
                            str(bcdkt_csv), str(kqkd_csv), str(lctt_csv), mode
                        )
                        md_path = report_out / "report.md"
                        js_path = report_out / "summary.json"
                        md_path.write_text(md, encoding="utf-8")
                        import json as _json
                        js_path.write_text(_json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                    else:
                        raise RuntimeError("report.py missing required function: build_report (or generate_report_from_export_dir).")

                    log_fn(f"  [OK] REPORT: {md_path}")
                    log_fn(f"  [OK] SUMMARY: {js_path}")
            except Exception as e:
                log_fn(f"  [WARN] Generate report failed: {e}")

        context.close()
        browser.close()


# =========================
# CLI for quick test
# =========================
def main_cli():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True, help="vietstock_state.json")
    ap.add_argument("--symbols", required=True, help="Comma-separated: VNM,VCB")
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--period", required=True, choices=["FY", "Q1", "Q2", "Q3", "Q4", "H1", "9M"])
    ap.add_argument("--outdir", default="out_vietstock")
    ap.add_argument("--tabs", default="BCDKT,KQKD,LCTT")
    ap.add_argument("--headless", type=int, default=1)
    ap.add_argument("--slowmo", type=int, default=80)
    ap.add_argument("--min_wait_ms", type=int, default=1500)
    ap.add_argument("--skip_lctt_q234", type=int, default=1)
    ap.add_argument("--generate_report", type=int, default=1, help="1=generate report.md after export")
    ap.add_argument("--report_mode", default="auto", choices=["auto","bank","corp"])
    args = ap.parse_args()

    cfg = ExportConfig(
        state_path=args.state,
        out_dir=args.outdir,
        headless=bool(args.headless),
        slow_mo=int(args.slowmo),
        min_wait_ms=int(args.min_wait_ms),
        skip_lctt_q234=bool(args.skip_lctt_q234),
        generate_report=bool(args.generate_report),
        report_mode=str(args.report_mode),
    )

    tabs = tuple([t.strip().upper() for t in (args.tabs or "").split(",") if t.strip()])
    symbols = [s.strip().upper() for s in (args.symbols or "").split(",") if s.strip()]

    for i, sym in enumerate(symbols, 1):
        print(f"\n=== [{i}/{len(symbols)}] {sym} {args.year} {args.period} ===")
        export_one(sym, args.year, args.period, tabs, cfg, log_fn=print)

    print("\nDONE ✅")


if __name__ == "__main__":
    main_cli()
