# -*- coding: utf-8 -*-
"""
make_vietstock_report.py
- Input: 3 CSV dạng key-value (2 cột): [label, value] (kiểu Vietstock export)
- Auto-detect: bank vs corp (doanh nghiệp thường)
- Output: report.md (Markdown) + summary.json

Run (auto):
  python make_vietstock_report.py --bcdkt A.csv --kqkd B.csv --lctt C.csv --outdir out

Force mode:
  python make_vietstock_report.py ... --mode bank
  python make_vietstock_report.py ... --mode corp
"""

import argparse
import json
import math
import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd


# -----------------------------
# Helpers: read + parse + format
# -----------------------------
def read_kv_csv(path: str) -> Tuple[pd.DataFrame, str, str]:
    # Try comma first; if 1-col then try semicolon
    df = pd.read_csv(path)
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=";")

    # Drop an index column like "Unnamed: 0"
    if df.shape[1] > 2 and str(df.columns[0]).lower().startswith("unnamed"):
        df = df.drop(columns=[df.columns[0]])

    # If still >2, keep first 2 columns
    if df.shape[1] > 2:
        df = df.iloc[:, :2]

    if df.shape[1] != 2:
        raise ValueError(f"[{path}] Expected 2 columns (key-value), got {df.shape[1]} columns.")

    key_col = df.columns[0]
    val_col = df.columns[1]
    df[key_col] = df[key_col].astype(str).str.strip()
    return df, key_col, val_col


def to_int(x) -> Optional[int]:
    """Parse integer from raw cell:
    supports: 123456, -123, (123), '1.234.567', '1,234,567'
    """
    if x is None:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, (int,)):
        return int(x)

    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return None

    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()

    s = s.replace("\u00a0", " ").strip()
    s = s.replace(".", "").replace(",", "")
    m = re.search(r"-?\d+", s)
    if not m:
        return None

    v = int(m.group(0))
    if neg:
        v = -abs(v)
    return v


def find_value(df: pd.DataFrame, key_col: str, val_col: str, patterns: List[str]) -> Tuple[Optional[int], Optional[str]]:
    """
    patterns:
      - "text" : substring match (case-insensitive)
      - "re:<regex>" : regex match (case-insensitive)

    NOTE:
      - Vietstock CSV thường có nhiều dòng cùng khớp pattern (ví dụ: "Chi phí hoạt động" vs "Chi phí hoạt động dịch vụ")
      - Nhiều dòng cũng có thể có NaN (do là header/nhóm)
    => Hàm này sẽ trả về dòng ĐẦU TIÊN có giá trị số hợp lệ (không phải NaN).
    """
    s = df[key_col].astype(str)

    for pat in patterns:
        if pat.startswith("re:"):
            rx = pat[3:]
            m = df[s.str.contains(rx, case=False, regex=True, na=False)]
        else:
            m = df[s.str.contains(pat, case=False, regex=False, na=False)]

        if len(m) > 0:
            # ưu tiên dòng có số
            for _, row in m.iterrows():
                label = str(row[key_col])
                val = to_int(row[val_col])
                if val is not None:
                    return val, label
            # nếu tất cả đều NaN thì vẫn trả dòng đầu tiên (để debug)
            label = str(m.iloc[0][key_col])
            val = to_int(m.iloc[0][val_col])
            return val, label

    return None, None


def find_text(df: pd.DataFrame, key_col: str, val_col: str, label: str) -> Optional[str]:
    m = df[df[key_col].astype(str).str.contains(label, case=False, regex=False, na=False)]
    if len(m) == 0:
        return None
    v = m.iloc[0][val_col]
    if v is None:
        return None
    s = str(v)
    if s.lower() == "nan":
        return None
    return s


def safe_div(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None or b == 0:
        return None
    return a / b


def fmt_pct(x: Optional[float]) -> str:
    if x is None:
        return "NA"
    return f"{x*100:.2f}%"


def fmt_x(x: Optional[float], digits: int = 2) -> str:
    if x is None:
        return "NA"
    return f"{x:.{digits}f}x"


def fmt_vnd(v: Optional[int]) -> str:
    """format raw VND number into 'nghìn tỷ / tỷ / triệu'"""
    if v is None:
        return "NA"
    sign = "-" if v < 0 else ""
    av = abs(v)

    if av >= 1e12:
        return f"{sign}{av/1e12:,.2f} nghìn tỷ".replace(",", " ")
    if av >= 1e9:
        return f"{sign}{av/1e9:,.2f} tỷ".replace(",", " ")
    if av >= 1e6:
        return f"{sign}{av/1e6:,.2f} triệu".replace(",", " ")
    return f"{v:,}".replace(",", " ")


def detect_mode(bcdkt_df: pd.DataFrame, key_col: str) -> str:
    """Heuristic: nếu BCDKT có các dòng đặc trưng ngân hàng -> bank, else corp."""
    s = bcdkt_df[key_col].astype(str)
    bank_markers = [
        "Tiền gửi của khách hàng",
        "Cho vay khách hàng",
        "Tiền gửi và vay các TCTD khác",
    ]
    for mk in bank_markers:
        if s.str.contains(mk, case=False, regex=False, na=False).any():
            return "bank"
    return "corp"


# -----------------------------
# Extractors
# -----------------------------
def extract_meta(df_any: pd.DataFrame, key_col: str, val_col: str, symbol: str) -> Dict:
    return {
        "symbol": symbol,
        "period": find_text(df_any, key_col, val_col, "Kỳ/năm"),
        "consolidated": find_text(df_any, key_col, val_col, "Trạng thái hợp nhất"),
        "audited": find_text(df_any, key_col, val_col, "Trạng thái kiểm toán"),
        "auditor": find_text(df_any, key_col, val_col, "Công ty kiểm toán"),
        "audit_opinion": find_text(df_any, key_col, val_col, "Ý kiến kiểm toán"),
        "publish_date": find_text(df_any, key_col, val_col, "Ngày công bố báo cáo"),
        "sign_date": find_text(df_any, key_col, val_col, "Ngày ký kiểm toán"),
    }


def extract_bank(bcdkt_path: str, kqkd_path: str, lctt_path: str) -> Dict:
    bcdkt, bk, bv = read_kv_csv(bcdkt_path)
    kqkd, kk, kv = read_kv_csv(kqkd_path)
    lctt, ck, cv = read_kv_csv(lctt_path)

    symbol = bv
    meta = extract_meta(kqkd, kk, kv, symbol)

    # --- Balance Sheet ---
    assets, _ = find_value(bcdkt, bk, bv, ["TỔNG CỘNG TÀI SẢN"])
    liabilities, _ = find_value(bcdkt, bk, bv, ["TỔNG NỢ PHẢI TRẢ"])
    equity = (assets - liabilities) if (assets is not None and liabilities is not None) else None

    # Vietstock bank BS thường có:
    # - V.06.1: Cho vay & cho thuê TC KH (gộp)
    # - V.06.2: Dự phòng rủi ro cho vay & cho thuê TC KH
    # - V.06   : Cho vay khách hàng (ròng) = V.06.1 + V.06.2
    loans_gross, _ = find_value(
        bcdkt, bk, bv,
        [
            "re:\\bV\\.06\\.1\\b",  # ưu tiên đúng code
            "re:Cho vay.*cho thuê tài chính.*khách hàng.*V\\.06\\.1",
        ],
    )
    loan_prov, _ = find_value(
        bcdkt, bk, bv,
        [
            "re:\\bV\\.06\\.2\\b",
            "re:Dự phòng rủi ro.*cho vay.*khách hàng.*V\\.06\\.2",
            "re:Dự phòng rủi ro.*cho vay.*khách hàng",
        ],
    )
    loans_net, _ = find_value(
        bcdkt, bk, bv,
        [
            "re:\\bV\\.06\\b(?!\\.)",  # V.06 nhưng không phải V.06.x
            "re:^\\s*VI\\..*Cho vay khách hàng.*V\\.06",
        ],
    )
    # fallback: nếu không có dòng ròng thì tự tính
    if loans_net is None and loans_gross is not None and loan_prov is not None:
        loans_net = loans_gross + loan_prov


    deposits, _ = find_value(bcdkt, bk, bv, ["Tiền gửi của khách hàng"])
    interbank_assets, _ = find_value(
        bcdkt, bk, bv,
        ["Tiền, vàng gửi tại các TCTD khác", "Cho vay các TCTD khác", "re:^\\s*III\\..*TCTD khác"]
    )
    interbank_liab, _ = find_value(bcdkt, bk, bv, ["Tiền gửi và vay các TCTD khác", "re:^\\s*II\\..*Tiền gửi và vay các TCTD khác"])
    securities, _ = find_value(bcdkt, bk, bv, ["Chứng khoán đầu tư", "re:^\\s*VIII\\..*Chứng khoán đầu tư"])
    papers, _ = find_value(bcdkt, bk, bv, ["Phát hành giấy tờ có giá", "re:^\\s*VI\\..*Phát hành giấy tờ có giá"])

    # --- Income Statement ---
    nii, _ = find_value(kqkd, kk, kv, ["Thu nhập lãi thuần", "re:^\\s*I\\..*Thu nhập lãi thuần"])
    service_net, _ = find_value(kqkd, kk, kv, ["re:^\\s*II\\..*thuần.*dịch vụ", "re:^\\s*II\\..*dịch vụ", "re:Lãi/lỗ thuần từ hoạt động dịch vụ", "re:^\\s*II\\."])
    fx_net, _ = find_value(kqkd, kk, kv, ["ngoại hối", "re:^\\s*III\\..*ngoại hối"])
    trading_net, _ = find_value(kqkd, kk, kv, ["chứng khoán kinh doanh", "re:^\\s*IV\\..*chứng khoán kinh doanh"])
    inv_net, _ = find_value(kqkd, kk, kv, ["chứng khoán đầu tư", "re:^\\s*V\\..*chứng khoán đầu tư"])
    other_net, _ = find_value(kqkd, kk, kv, ["re:^\\s*VI\\..*thuần.*hoạt động khác", "re:Lãi/lỗ thuần từ hoạt động khác", "re:^\\s*VI\\..*hoạt động khác"])
    cap_income, _ = find_value(kqkd, kk, kv, ["góp vốn", "mua cổ phần", "Thu nhập từ góp vốn"])

    opex, _ = find_value(kqkd, kk, kv, ["re:^\\s*VIII\\..*Chi phí hoạt động", "re:^\\s*VIII\\.", "re:^\\s*VIII\\..*hoạt động"])
    ppop, _ = find_value(kqkd, kk, kv, ["trước chi phí dự phòng", "re:^\\s*IX\\..*trước chi phí dự phòng"])
    provisions, _ = find_value(kqkd, kk, kv, ["re:^\\s*X\\..*dự phòng", "re:^\\s*X\\.", "re:Chi phí dự phòng rủi ro tín dụng"])
    pbt, _ = find_value(kqkd, kk, kv, ["trước thuế", "Tổng lợi nhuận trước thuế", "re:^\\s*XI\\..*trước thuế"])
    tax, _ = find_value(kqkd, kk, kv, ["re:^\\s*XII\\..*thuế", "re:^\\s*XII\\.", "Chi phí thuế TNDN"])
    pat, _ = find_value(kqkd, kk, kv, ["Lợi nhuận sau thuế", "re:^\\s*XIII\\..*sau thuế"])
    eps, _ = find_value(kqkd, kk, kv, ["Lãi cơ bản trên cổ phiếu"])

    operating_income = 0
    for x in [nii, service_net, fx_net, trading_net, inv_net, other_net, cap_income]:
        if x is not None:
            operating_income += x
    if operating_income == 0:
        operating_income = None

    # --- Cash Flow ---
    # NOTE: tránh lấy nhầm dòng "... trước những thay đổi về tài sản và vốn lưu động"
    cfo, _ = find_value(
        lctt, ck, cv,
        [
            "re:^\\s*I\\s*[-\\.]\\s*Lưu chuyển tiền thuần từ hoạt động kinh doanh",
            "re:^\\s*I\\.\\s*Lưu chuyển tiền thuần từ hoạt động kinh doanh",
        ],
    )
    cfi, _ = find_value(
        lctt, ck, cv,
        [
            "re:^\\s*II\\s*[-\\.]\\s*Lưu chuyển tiền thuần từ hoạt động đầu tư",
            "re:^\\s*II\\.\\s*Lưu chuyển tiền thuần từ hoạt động đầu tư",
        ],
    )
    cff, _ = find_value(
        lctt, ck, cv,
        [
            "re:^\\s*III\\s*[-\\.]\\s*Lưu chuyển tiền thuần từ hoạt động tài chính",
            "re:^\\s*III\\.\\s*Lưu chuyển tiền thuần từ hoạt động tài chính",
        ],
    )
    net_change, _ = find_value(
        lctt, ck, cv,
        [
            "re:^\\s*IV\\s*[-\\.]\\s*Lưu chuyển tiền thuần trong kỳ",
            "re:^\\s*IV\\.\\s*Lưu chuyển tiền thuần trong kỳ",
        ],
    )
    fx_effect, _ = find_value(
        lctt, ck, cv,
        [
            "re:^\\s*VI\\s*[-\\.]\\s*Điều chỉnh ảnh hưởng của thay đổi tỷ giá",
            "re:^\\s*VI\\.\\s*Điều chỉnh ảnh hưởng của thay đổi tỷ giá",
        ],
    )
    cash_begin, _ = find_value(lctt, ck, cv, ["re:^\\s*V\\s*[-\\.]\\s*Tiền và các khoản tương đương tiền tại thời điểm đầu kỳ", "đầu kỳ"])
    cash_end, _ = find_value(lctt, ck, cv, ["re:^\\s*VII\\.\\s*Tiền và các khoản tương đương tiền tại thời điểm cuối kỳ", "cuối kỳ"])

    # Cổ tức: tách rõ "thu" và "trả"
    div_received, _ = find_value(lctt, ck, cv, ["re:Tiền thu cổ tức", "re:^\\s*9\\.\\s*Tiền thu cổ tức"])
    div_paid, _ = find_value(lctt, ck, cv, ["re:Cổ tức trả", "re:lợi nhuận đã chia", "re:^\\s*4\\.\\s*Cổ tức trả"])


    ratios = {
        "loans_net_assets": safe_div(loans_net, assets),
        "securities_assets": safe_div(securities, assets),
        "interbank_assets_assets": safe_div(interbank_assets, assets),
        "deposits_assets": safe_div(deposits, assets),
        "papers_assets": safe_div(papers, assets),
        "equity_assets": safe_div(equity, assets),
        "leverage_assets_equity": safe_div(assets, equity),
        "ldr_gross_loans_deposits": safe_div(loans_gross, deposits),
        "ldr_net_loans_deposits": safe_div(loans_net, deposits),
        "provision_loans": safe_div(abs(loan_prov) if loan_prov is not None else None, loans_gross),
        "cir_opex_operating_income": safe_div(opex, operating_income),
        "provision_ppop": safe_div(provisions, ppop),
        "naive_roa": safe_div(pat, assets),
        "naive_roe": safe_div(pat, equity),
    }

    return {
        "mode": "bank",
        "meta": meta,
        "balance_sheet": {
            "assets": assets,
            "liabilities": liabilities,
            "equity_est": equity,
            "loans_gross": loans_gross,
            "loan_provision": loan_prov,
            "loans_net": loans_net,
            "customer_deposits": deposits,
            "interbank_assets": interbank_assets,
            "interbank_liabilities": interbank_liab,
            "investment_securities": securities,
            "papers_issued": papers,
        },
        "income_statement": {
            "nii": nii,
            "service_net": service_net,
            "fx_net": fx_net,
            "trading_net": trading_net,
            "inv_net": inv_net,
            "other_net": other_net,
            "cap_income": cap_income,
            "operating_income_calc": operating_income,
            "opex": opex,
            "ppop": ppop,
            "provisions": provisions,
            "pbt": pbt,
            "tax": tax,
            "pat": pat,
            "eps": eps,
        },
        "cash_flow": {
            "cfo": cfo,
            "cfi": cfi,
            "cff": cff,
            "net_change": net_change,
            "cash_begin": cash_begin,
            "cash_end": cash_end,
            "div_paid": div_paid,
            "div_received": div_received,
            "fx_effect": fx_effect,
        },
        "ratios": ratios,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


def extract_corp(bcdkt_path: str, kqkd_path: str, lctt_path: str) -> Dict:
    bcdkt, bk, bv = read_kv_csv(bcdkt_path)
    kqkd, kk, kv = read_kv_csv(kqkd_path)
    lctt, ck, cv = read_kv_csv(lctt_path)

    symbol = bv
    meta = extract_meta(kqkd, kk, kv, symbol)

    # --- Balance Sheet (Corporate form) ---
    assets, _ = find_value(bcdkt, bk, bv, ["TỔNG CỘNG TÀI SẢN"])
    current_assets, _ = find_value(bcdkt, bk, bv, ["A. TÀI SẢN NGẮN HẠN"])
    noncurrent_assets, _ = find_value(bcdkt, bk, bv, ["B. TÀI SẢN DÀI HẠN"])

    liabilities, _ = find_value(bcdkt, bk, bv, ["A. NỢ PHẢI TRẢ"])
    equity, _ = find_value(bcdkt, bk, bv, ["B. VỐN CHỦ SỞ HỮU"])
    if equity is None and assets is not None and liabilities is not None:
        equity = assets - liabilities

    current_liab, _ = find_value(bcdkt, bk, bv, ["I. Nợ ngắn hạn"])
    noncurrent_liab, _ = find_value(bcdkt, bk, bv, ["II. Nợ dài hạn"])

    cash, _ = find_value(bcdkt, bk, bv, ["Tiền và các khoản tương đương tiền"])
    st_invest, _ = find_value(bcdkt, bk, bv, ["Đầu tư tài chính ngắn hạn"])
    receivables, _ = find_value(bcdkt, bk, bv, ["Các khoản phải thu ngắn hạn"])
    inventory, _ = find_value(bcdkt, bk, bv, ["Hàng tồn kho"])
    ppe, _ = find_value(bcdkt, bk, bv, ["Tài sản cố định"])
    intangible, _ = find_value(bcdkt, bk, bv, ["Tài sản vô hình"])
    goodwill, _ = find_value(bcdkt, bk, bv, ["Lợi thế thương mại"])

    st_borrow, _ = find_value(bcdkt, bk, bv, ["Vay và nợ thuê tài chính ngắn hạn"])
    lt_borrow, _ = find_value(bcdkt, bk, bv, ["Vay và nợ thuê tài chính dài hạn"])
    total_borrow = None
    if st_borrow is not None or lt_borrow is not None:
        total_borrow = (st_borrow or 0) + (lt_borrow or 0)

    working_capital = None
    if current_assets is not None and current_liab is not None:
        working_capital = current_assets - current_liab

    net_debt = None
    if total_borrow is not None and cash is not None:
        net_debt = total_borrow - cash

    # --- Income Statement ---
    rev_net, _ = find_value(kqkd, kk, kv, ["Doanh thu thuần", "3. Doanh thu thuần"])
    cogs, _ = find_value(kqkd, kk, kv, ["Giá vốn hàng bán"])
    gross_profit, _ = find_value(kqkd, kk, kv, ["Lợi nhuận gộp"])

    fin_income, _ = find_value(kqkd, kk, kv, ["Doanh thu hoạt động tài chính"])
    fin_exp, _ = find_value(kqkd, kk, kv, ["Chi phí tài chính"])
    interest_exp, _ = find_value(kqkd, kk, kv, ["Chi phí lãi vay"])

    sell_exp, _ = find_value(kqkd, kk, kv, ["Chi phí bán hàng"])
    ga_exp, _ = find_value(kqkd, kk, kv, ["Chi phí quản lý doanh nghiệp"])

    op_profit, _ = find_value(kqkd, kk, kv, ["Lợi nhuận thuần từ hoạt động kinh doanh"])
    pbt, _ = find_value(kqkd, kk, kv, ["Tổng lợi nhuận kế toán trước thuế", "trước thuế"])
    tax, _ = find_value(kqkd, kk, kv, ["Chi phí thuế TNDN", "Thuế TNDN", "re:^\s*XII\.", "re:chi phí thuế"])
    pat, _ = find_value(kqkd, kk, kv, ["Lợi nhuận sau thuế thu nhập doanh nghiệp", "Lợi nhuận sau thuế", "sau thuế"])
    pat_parent, _ = find_value(kqkd, kk, kv, ["Lợi nhuận sau thuế của cổ đông của Công ty mẹ"])
    eps, _ = find_value(kqkd, kk, kv, ["Lãi cơ bản trên cổ phiếu"])

    # EBIT-like: add back interest expense to op_profit (heuristic)
    ebit_like = None
    if op_profit is not None and interest_exp is not None:
        ebit_like = op_profit + interest_exp

    # --- Cash Flow ---
    cfo, _ = find_value(lctt, ck, cv, ["Lưu chuyển tiền thuần từ hoạt động kinh doanh"])
    cfi, _ = find_value(lctt, ck, cv, ["Lưu chuyển tiền thuần từ hoạt động đầu tư"])
    cff, _ = find_value(lctt, ck, cv, ["Lưu chuyển tiền thuần từ hoạt động tài chính"])
    net_change, _ = find_value(lctt, ck, cv, ["Lưu chuyển tiền thuần trong kỳ"])
    cash_begin, _ = find_value(lctt, ck, cv, ["Tiền và tương đương tiền đầu kỳ", "đầu kỳ"])
    cash_end, _ = find_value(lctt, ck, cv, ["Tiền và tương đương tiền cuối kỳ", "cuối kỳ"])

    capex, _ = find_value(lctt, ck, cv, ["Tiền chi để mua sắm, xây dựng TSCĐ"])
    depreciation, _ = find_value(lctt, ck, cv, ["Khấu hao TSCĐ", "Khấu hao"])
    fx_effect, _ = find_value(lctt, ck, cv, ["re:^\s*VI\s*[-\.]\s*Điều chỉnh ảnh hưởng của thay đổi tỷ giá", "re:^\s*VI\.\s*Điều chỉnh ảnh hưởng của thay đổi tỷ giá", "Ảnh hưởng của thay đổi tỷ giá"])
    div_received, _ = find_value(lctt, ck, cv, ["Tiền thu cổ tức", "Cổ tức thu", "re:^\s*9\.\s*Tiền thu cổ tức"])
    div_paid, _ = find_value(lctt, ck, cv, ["Cổ tức, lợi nhuận đã trả", "Cổ tức"])

    capex_out = abs(capex) if capex is not None else None
    fcf = None
    if cfo is not None and capex_out is not None:
        fcf = cfo - capex_out

    ebitda_like = None
    if ebit_like is not None and depreciation is not None:
        ebitda_like = ebit_like + depreciation

    ratios = {
        # structure
        "cash_assets": safe_div(cash, assets),
        "receivables_assets": safe_div(receivables, assets),
        "inventory_assets": safe_div(inventory, assets),
        "ppe_assets": safe_div(ppe, assets),
        "current_assets_assets": safe_div(current_assets, assets),
        "current_liab_liab": safe_div(current_liab, liabilities),

        # liquidity & leverage
        "current_ratio": safe_div(current_assets, current_liab),
        "quick_ratio": safe_div(
            ((cash or 0) + (st_invest or 0) + (receivables or 0))
            if (cash is not None or st_invest is not None or receivables is not None) else None,
            current_liab
        ),
        "debt_to_equity": safe_div(liabilities, equity),
        "borrowings_to_equity": safe_div(total_borrow, equity),
        "net_debt_to_ebitda_like": safe_div(net_debt, ebitda_like),

        # profitability
        "gross_margin": safe_div(gross_profit, rev_net),
        "operating_margin": safe_div(op_profit, rev_net),
        "net_margin": safe_div(pat, rev_net),
        "sga_ratio": safe_div(((sell_exp or 0) + (ga_exp or 0)) if (sell_exp is not None or ga_exp is not None) else None, rev_net),
        "fin_cost_ratio": safe_div(fin_exp, rev_net),
        "interest_ratio": safe_div(interest_exp, rev_net),
        "interest_coverage_like": safe_div(ebit_like, interest_exp),

        # cashflow
        "cfo_margin": safe_div(cfo, rev_net),
        "fcf_margin": safe_div(fcf, rev_net),
        "capex_ratio": safe_div(capex_out, rev_net),
        "cfo_to_pat": safe_div(cfo, pat),

        # returns naive
        "naive_roa": safe_div(pat, assets),
        "naive_roe": safe_div(pat, equity),
    }

    return {
        "mode": "corp",
        "meta": meta,
        "balance_sheet": {
            "assets": assets,
            "current_assets": current_assets,
            "noncurrent_assets": noncurrent_assets,
            "liabilities": liabilities,
            "equity": equity,
            "current_liabilities": current_liab,
            "noncurrent_liabilities": noncurrent_liab,
            "cash": cash,
            "st_invest": st_invest,
            "receivables": receivables,
            "inventory": inventory,
            "ppe": ppe,
            "intangible": intangible,
            "goodwill": goodwill,
            "borrowings_st": st_borrow,
            "borrowings_lt": lt_borrow,
            "borrowings_total": total_borrow,
            "working_capital": working_capital,
            "net_debt": net_debt,
        },
        "income_statement": {
            "revenue_net": rev_net,
            "cogs": cogs,
            "gross_profit": gross_profit,
            "fin_income": fin_income,
            "fin_exp": fin_exp,
            "interest_exp": interest_exp,
            "sell_exp": sell_exp,
            "ga_exp": ga_exp,
            "op_profit": op_profit,
            "pbt": pbt,
            "tax": tax,
            "pat": pat,
            "pat_parent": pat_parent,
            "eps": eps,
            "ebit_like": ebit_like,
            "ebitda_like": ebitda_like,
        },
        "cash_flow": {
            "cfo": cfo,
            "cfi": cfi,
            "cff": cff,
            "net_change": net_change,
            "cash_begin": cash_begin,
            "cash_end": cash_end,
            "capex": capex,
            "depreciation": depreciation,
            "div_paid": div_paid,
            "div_received": div_received,
            "fx_effect": fx_effect,
            "free_cash_flow": fcf,
        },
        "ratios": ratios,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


# -----------------------------
# Renderers (detailed)
# -----------------------------
def render_markdown_bank(data: Dict) -> str:
    m = data["meta"]
    bs = data["balance_sheet"]
    is_ = data["income_statement"]
    cf = data["cash_flow"]
    r = data["ratios"]

    symbol = m.get("symbol") or "NA"
    period = m.get("period") or "NA"

    op_inc = is_.get("operating_income_calc")

    def share(x):
        return safe_div(x, op_inc) if (x is not None and op_inc is not None and op_inc != 0) else None

    lines = []
    lines.append(f"# Financial Report (Bank) — {symbol} ({period})")
    lines.append("")
    lines.append(f"- **Consolidated:** {m.get('consolidated') or 'NA'}")
    lines.append(f"- **Audit status:** {m.get('audited') or 'NA'}")
    lines.append(f"- **Publish date:** {m.get('publish_date') or 'NA'}")
    lines.append("")
    lines.append("> Lưu ý: Các tỷ lệ dưới đây là **tính thô** từ số cuối kỳ trong CSV (không dùng bình quân).")
    lines.append("")

    lines.append("## 1) Snapshot nhanh")
    lines.append(f"- **Tổng tài sản:** {fmt_vnd(bs.get('assets'))}")
    lines.append(f"- **Vốn CSH (ước tính = Tài sản - Nợ phải trả):** {fmt_vnd(bs.get('equity_est'))}")
    lines.append(f"- **LNST:** {fmt_vnd(is_.get('pat'))}")
    lines.append(f"- **NII:** {fmt_vnd(is_.get('nii'))}")
    lines.append(f"- **ROA thô:** {fmt_pct(r.get('naive_roa'))} | **ROE thô:** {fmt_pct(r.get('naive_roe'))}")
    lines.append("")

    lines.append("## 2) Bảng cân đối kế toán (cơ cấu & nguồn vốn)")
    lines.append("")
    lines.append("| Hạng mục | Giá trị | Tỷ trọng / Ratio |")
    lines.append("|---|---:|---:|")
    lines.append(f"| Cho vay KH (ròng) | {fmt_vnd(bs.get('loans_net'))} | {fmt_pct(r.get('loans_net_assets'))} tổng tài sản |")
    lines.append(f"| Chứng khoán đầu tư | {fmt_vnd(bs.get('investment_securities'))} | {fmt_pct(r.get('securities_assets'))} tổng tài sản |")
    lines.append(f"| Liên NH (tài sản) | {fmt_vnd(bs.get('interbank_assets'))} | {fmt_pct(r.get('interbank_assets_assets'))} tổng tài sản |")
    lines.append(f"| Tiền gửi KH | {fmt_vnd(bs.get('customer_deposits'))} | {fmt_pct(r.get('deposits_assets'))} tổng tài sản |")
    lines.append(f"| Phát hành GTCG | {fmt_vnd(bs.get('papers_issued'))} | {fmt_pct(r.get('papers_assets'))} tổng tài sản |")
    lines.append(f"| Vốn CSH | {fmt_vnd(bs.get('equity_est'))} | {fmt_pct(r.get('equity_assets'))} tổng tài sản |")
    lines.append("")
    lines.append(f"- **Đòn bẩy (Tài sản/VCSH):** {fmt_x(r.get('leverage_assets_equity'))}")
    lines.append(f"- **LDR (Cho vay gộp / Tiền gửi KH):** {fmt_pct(r.get('ldr_gross_loans_deposits'))}")
    lines.append(f"- **LDR (Cho vay ròng / Tiền gửi KH):** {fmt_pct(r.get('ldr_net_loans_deposits'))}")
    lines.append(f"- **Dự phòng/Cho vay gộp:** {fmt_pct(r.get('provision_loans'))}")
    lines.append("")

    lines.append("## 3) Kết quả kinh doanh (động lực lợi nhuận)")
    lines.append("")
    lines.append(f"- **Thu nhập hoạt động (I→VII):** {fmt_vnd(op_inc)}")
    lines.append(f"- **Chi phí hoạt động (VIII):** {fmt_vnd(is_.get('opex'))}")
    lines.append(f"- **PPOP (IX):** {fmt_vnd(is_.get('ppop'))}")
    lines.append(f"- **Chi phí dự phòng (X):** {fmt_vnd(is_.get('provisions'))} (tỷ lệ/ppop: {fmt_pct(r.get('provision_ppop'))})")
    lines.append(f"- **LNTT:** {fmt_vnd(is_.get('pbt'))} | **Thuế TNDN:** {fmt_vnd(is_.get('tax'))} | **LNST:** {fmt_vnd(is_.get('pat'))} | **EPS:** {is_.get('eps') if is_.get('eps') is not None else 'NA'}")
    lines.append("")
    lines.append("| Thành phần thu nhập | Giá trị | Tỷ trọng |")
    lines.append("|---|---:|---:|")
    lines.append(f"| NII | {fmt_vnd(is_.get('nii'))} | {fmt_pct(share(is_.get('nii')))} |")
    lines.append(f"| Dịch vụ (ròng) | {fmt_vnd(is_.get('service_net'))} | {fmt_pct(share(is_.get('service_net')))} |")
    lines.append(f"| Ngoại hối (ròng) | {fmt_vnd(is_.get('fx_net'))} | {fmt_pct(share(is_.get('fx_net')))} |")
    lines.append(f"| CKKD (ròng) | {fmt_vnd(is_.get('trading_net'))} | {fmt_pct(share(is_.get('trading_net')))} |")
    lines.append(f"| CKĐT (ròng) | {fmt_vnd(is_.get('inv_net'))} | {fmt_pct(share(is_.get('inv_net')))} |")
    lines.append(f"| Thu nhập khác (ròng) | {fmt_vnd(is_.get('other_net'))} | {fmt_pct(share(is_.get('other_net')))} |")
    lines.append(f"| Góp vốn/mua CP | {fmt_vnd(is_.get('cap_income'))} | {fmt_pct(share(is_.get('cap_income')))} |")
    lines.append("")
    lines.append(f"- **CIR:** {fmt_pct(r.get('cir_opex_operating_income'))}")
    lines.append("")

    lines.append("## 4) Lưu chuyển tiền tệ (tóm tắt)")
    lines.append("")
    lines.append(f"- **CFO:** {fmt_vnd(cf.get('cfo'))}")
    lines.append(f"- **CFI:** {fmt_vnd(cf.get('cfi'))}")
    lines.append(f"- **CFF:** {fmt_vnd(cf.get('cff'))}")
    lines.append(f"- **Net change:** {fmt_vnd(cf.get('net_change'))}")
    lines.append(f"- **Tiền đầu kỳ → cuối kỳ:** {fmt_vnd(cf.get('cash_begin'))} → {fmt_vnd(cf.get('cash_end'))}")
    lines.append(f"- **FX effect (ảnh hưởng tỷ giá):** {fmt_vnd(cf.get('fx_effect'))}")
    lines.append(f"- **Cổ tức thu:** {fmt_vnd(cf.get('div_received'))}")
    lines.append(f"- **Cổ tức đã trả:** {fmt_vnd(cf.get('div_paid'))}")
    lines.append("")

    lines.append("## 5) Những phần muốn phân tích sâu nhưng CSV hiện tại chưa đủ")
    lines.append("- **NPL, nhóm nợ, coverage (LLR/NPL)**: thường nằm ở *Thuyết minh BCTC*.")
    lines.append("- **CAR/Basel, NIM, ROA/ROE chuẩn**: cần thêm bình quân tài sản/vốn và bảng chi tiết.")
    lines.append("- Nếu có thêm kỳ trước → làm **YoY/QoQ** sẽ “đúng bài” hơn.")
    lines.append("")

    return "\n".join(lines)


def render_markdown_corp(data: Dict) -> str:
    m = data["meta"]
    bs = data["balance_sheet"]
    is_ = data["income_statement"]
    cf = data["cash_flow"]
    r = data["ratios"]

    symbol = m.get("symbol") or "NA"
    period = m.get("period") or "NA"

    def ratio_x(key: str) -> str:
        v = r.get(key)
        return fmt_x(v) if v is not None else "NA"

    # rule-based flags
    flags = []
    if cf.get("cfo") is not None and cf.get("cfo") < 0 and is_.get("pat") is not None and is_.get("pat") > 0:
        flags.append("CFO âm nhưng LNST dương → xem biến động vốn lưu động (phải thu/tồn kho).")
    if r.get("current_ratio") is not None and r.get("current_ratio") < 1:
        flags.append("Current ratio < 1 → áp lực thanh khoản ngắn hạn (tuỳ ngành).")
    if r.get("debt_to_equity") is not None and r.get("debt_to_equity") > 2:
        flags.append("Debt/Equity cao → đòn bẩy lớn (tuỳ ngành).")
    if r.get("gross_margin") is not None and r.get("gross_margin") < 0.1:
        flags.append("Biên gộp thấp (<10%) → mô hình biên mỏng, nhạy với giá vốn.")

    lines = []
    lines.append(f"# Financial Report (Corporate) — {symbol} ({period})")
    lines.append("")
    lines.append(f"- **Consolidated:** {m.get('consolidated') or 'NA'}")
    lines.append(f"- **Audit status:** {m.get('audited') or 'NA'}")
    lines.append(f"- **Publish date:** {m.get('publish_date') or 'NA'}")
    lines.append("")
    lines.append("> Lưu ý: Các tỷ lệ dưới đây là **tính thô** từ số cuối kỳ trong CSV (không dùng bình quân/annualize).")
    lines.append("")

    lines.append("## 1) Snapshot nhanh")
    lines.append(f"- **Tổng tài sản:** {fmt_vnd(bs.get('assets'))} | **Nợ:** {fmt_vnd(bs.get('liabilities'))} | **VCSH:** {fmt_vnd(bs.get('equity'))}")
    lines.append(f"- **Doanh thu thuần:** {fmt_vnd(is_.get('revenue_net'))} | **LNST:** {fmt_vnd(is_.get('pat'))} | **EPS:** {is_.get('eps') if is_.get('eps') is not None else 'NA'}")
    lines.append(f"- **Gross margin:** {fmt_pct(r.get('gross_margin'))} | **Operating margin:** {fmt_pct(r.get('operating_margin'))} | **Net margin:** {fmt_pct(r.get('net_margin'))}")
    lines.append(f"- **ROA thô:** {fmt_pct(r.get('naive_roa'))} | **ROE thô:** {fmt_pct(r.get('naive_roe'))}")
    lines.append("")

    if flags:
        lines.append("**Điểm cần chú ý (rule-based):**")
        for f in flags:
            lines.append(f"- {f}")
        lines.append("")

    lines.append("## 2) Bảng cân đối kế toán (cơ cấu tài sản & vốn)")
    lines.append("")
    lines.append("| Nhóm | Giá trị | Tỷ trọng |")
    lines.append("|---|---:|---:|")
    lines.append(f"| Tài sản ngắn hạn | {fmt_vnd(bs.get('current_assets'))} | {fmt_pct(r.get('current_assets_assets'))} tổng tài sản |")
    lines.append(f"| Tiền & tương đương tiền | {fmt_vnd(bs.get('cash'))} | {fmt_pct(r.get('cash_assets'))} tổng tài sản |")
    lines.append(f"| Đầu tư TC ngắn hạn | {fmt_vnd(bs.get('st_invest'))} | NA |")
    lines.append(f"| Phải thu ngắn hạn | {fmt_vnd(bs.get('receivables'))} | {fmt_pct(r.get('receivables_assets'))} tổng tài sản |")
    lines.append(f"| Hàng tồn kho | {fmt_vnd(bs.get('inventory'))} | {fmt_pct(r.get('inventory_assets'))} tổng tài sản |")
    lines.append(f"| Tài sản cố định | {fmt_vnd(bs.get('ppe'))} | {fmt_pct(r.get('ppe_assets'))} tổng tài sản |")
    lines.append(f"| Tài sản vô hình | {fmt_vnd(bs.get('intangible'))} | NA |")
    lines.append(f"| Lợi thế thương mại | {fmt_vnd(bs.get('goodwill'))} | NA |")
    lines.append("")
    lines.append("| Nguồn vốn | Giá trị | Ghi chú |")
    lines.append("|---|---:|---|")
    lines.append(f"| Nợ ngắn hạn | {fmt_vnd(bs.get('current_liabilities'))} | chiếm {fmt_pct(r.get('current_liab_liab'))} tổng nợ |")
    lines.append(f"| Nợ dài hạn | {fmt_vnd(bs.get('noncurrent_liabilities'))} |  |")
    lines.append(f"| Tổng vay nợ | {fmt_vnd(bs.get('borrowings_total'))} |  |")
    lines.append(f"| Net debt (vay nợ - tiền) | {fmt_vnd(bs.get('net_debt'))} |  |")
    lines.append("")

    lines.append("## 3) Thanh khoản & đòn bẩy")
    lines.append("")
    lines.append(f"- **Working capital:** {fmt_vnd(bs.get('working_capital'))}")
    lines.append(f"- **Current ratio:** {ratio_x('current_ratio')} | **Quick ratio:** {ratio_x('quick_ratio')}")
    lines.append(f"- **Debt/Equity:** {ratio_x('debt_to_equity')} | **Borrowings/Equity:** {ratio_x('borrowings_to_equity')}")
    lines.append(f"- **Interest coverage (EBIT-like / lãi vay):** {ratio_x('interest_coverage_like')}")
    lines.append(f"- **Net debt / EBITDA-like:** {ratio_x('net_debt_to_ebitda_like')}")
    lines.append("")

    lines.append("## 4) Kết quả kinh doanh (động lực lợi nhuận)")
    lines.append("")
    lines.append("| Chỉ tiêu | Giá trị | Tỷ lệ trên doanh thu |")
    lines.append("|---|---:|---:|")
    lines.append(f"| Doanh thu thuần | {fmt_vnd(is_.get('revenue_net'))} | 100% |")
    lines.append(f"| Giá vốn | {fmt_vnd(is_.get('cogs'))} | {fmt_pct(safe_div(is_.get('cogs'), is_.get('revenue_net')))} |")
    lines.append(f"| Lợi nhuận gộp | {fmt_vnd(is_.get('gross_profit'))} | {fmt_pct(r.get('gross_margin'))} |")
    lines.append(f"| Doanh thu tài chính | {fmt_vnd(is_.get('fin_income'))} | {fmt_pct(safe_div(is_.get('fin_income'), is_.get('revenue_net')))} |")
    lines.append(f"| Chi phí tài chính | {fmt_vnd(is_.get('fin_exp'))} | {fmt_pct(r.get('fin_cost_ratio'))} |")
    lines.append(f"| Chi phí lãi vay | {fmt_vnd(is_.get('interest_exp'))} | {fmt_pct(r.get('interest_ratio'))} |")
    sga = (is_.get("sell_exp") or 0) + (is_.get("ga_exp") or 0) if (is_.get("sell_exp") is not None or is_.get("ga_exp") is not None) else None
    lines.append(f"| SG&A (BH + QLDN) | {fmt_vnd(sga)} | {fmt_pct(r.get('sga_ratio'))} |")
    lines.append(f"| Lợi nhuận HĐKD | {fmt_vnd(is_.get('op_profit'))} | {fmt_pct(r.get('operating_margin'))} |")
    lines.append(f"| LNTT | {fmt_vnd(is_.get('pbt'))} | {fmt_pct(safe_div(is_.get('pbt'), is_.get('revenue_net')))} |")
    lines.append(f"| LNST | {fmt_vnd(is_.get('pat'))} | {fmt_pct(r.get('net_margin'))} |")
    lines.append("")
    lines.append(f"- **EBIT-like:** {fmt_vnd(is_.get('ebit_like'))} | **EBITDA-like:** {fmt_vnd(is_.get('ebitda_like'))}")
    lines.append("")

    lines.append("## 5) Lưu chuyển tiền tệ (chất lượng lợi nhuận)")
    lines.append("")
    lines.append(f"- **CFO:** {fmt_vnd(cf.get('cfo'))} (CFO/Revenue: {fmt_pct(r.get('cfo_margin'))}, CFO/LNST: {fmt_x(r.get('cfo_to_pat'))})")
    lines.append(f"- **Capex:** {fmt_vnd(cf.get('capex'))} (|Capex|/Revenue: {fmt_pct(r.get('capex_ratio'))})")
    lines.append(f"- **FCF (CFO - |Capex|):** {fmt_vnd(cf.get('free_cash_flow'))} (FCF/Revenue: {fmt_pct(r.get('fcf_margin'))})")
    lines.append(f"- **CFI:** {fmt_vnd(cf.get('cfi'))} | **CFF:** {fmt_vnd(cf.get('cff'))}")
    lines.append(f"- **FX effect (ảnh hưởng tỷ giá):** {fmt_vnd(cf.get('fx_effect'))}")
    lines.append(f"- **Cổ tức thu:** {fmt_vnd(cf.get('div_received'))}")
    lines.append(f"- **Cổ tức đã trả:** {fmt_vnd(cf.get('div_paid'))}")
    lines.append(f"- **Tiền đầu kỳ → cuối kỳ:** {fmt_vnd(cf.get('cash_begin'))} → {fmt_vnd(cf.get('cash_end'))} (Net change: {fmt_vnd(cf.get('net_change'))})")
    lines.append("")

    lines.append("## 6) Những phần muốn phân tích sâu nhưng CSV hiện tại chưa đủ")
    lines.append("- **YoY/QoQ**: cần thêm kỳ trước (ví dụ 6T/2023 hoặc 2023FY).")
    lines.append("- **Phân tích theo mảng** (ví dụ: FPT theo CNTT/Viễn thông/Giáo dục), backlog, aging phải thu…: thường nằm ở thuyết minh.")
    lines.append("- **ROA/ROE chuẩn**: cần bình quân tài sản/vốn và annualize theo thông lệ.")
    lines.append("")

    return "\n".join(lines)


def build_report(bcdkt_path: str, kqkd_path: str, lctt_path: str, mode: str) -> Tuple[Dict, str]:
    bcdkt, bk, _ = read_kv_csv(bcdkt_path)
    if mode == "auto":
        mode = detect_mode(bcdkt, bk)

    if mode == "bank":
        data = extract_bank(bcdkt_path, kqkd_path, lctt_path)
        md = render_markdown_bank(data)
    else:
        data = extract_corp(bcdkt_path, kqkd_path, lctt_path)
        md = render_markdown_corp(data)

    return data, md



def generate_report_from_export_dir(export_dir: str, symbol: str, year: int, period: str, mode: str = "auto", outdir: str = "_report"):
    """
    Helper for exporter: given export_dir (out_vietstock/SYMBOL/YEAR_PERIOD),
    find required CSVs, run build_report(), and write:
      - report.md
      - summary.json
    Returns (data, md, md_path, js_path)
    """
    export_dir = os.path.abspath(export_dir)
    bcdkt = os.path.join(export_dir, f"{symbol}_{year}_{period}_BCDKT.csv")
    kqkd  = os.path.join(export_dir, f"{symbol}_{year}_{period}_KQKD.csv")
    lctt  = os.path.join(export_dir, f"{symbol}_{year}_{period}_LCTT.csv")

    if not (os.path.exists(bcdkt) and os.path.exists(kqkd) and os.path.exists(lctt)):
        raise FileNotFoundError("Missing one of required CSVs: BCDKT/KQKD/LCTT.")

    os.makedirs(outdir, exist_ok=True)

    data, md = build_report(bcdkt, kqkd, lctt, mode)

    md_path = os.path.join(outdir, "report.md")
    js_path = os.path.join(outdir, "summary.json")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    with open(js_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return data, md, md_path, js_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bcdkt", required=True)
    ap.add_argument("--kqkd", required=True)
    ap.add_argument("--lctt", required=True)
    ap.add_argument("--outdir", default="out_report")
    ap.add_argument("--mode", default="auto", choices=["auto", "bank", "corp"])
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    data, md = build_report(args.bcdkt, args.kqkd, args.lctt, args.mode)

    md_path = os.path.join(args.outdir, "report.md")
    js_path = os.path.join(args.outdir, "summary.json")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    with open(js_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"[OK] mode={data['mode']} Saved: {md_path}")
    print(f"[OK] Saved: {js_path}")


if __name__ == "__main__":
    main()
