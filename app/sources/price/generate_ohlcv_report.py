# -*- coding: utf-8 -*-
"""
generate_ohlcv_report.py

Sinh báo cáo GIÁ dạng JSON từ OHLCV CSVs (tiếng Việt).

Period modes:
  (1) Quý:        --quarter 2025Q4
  (2) Tháng:      --month 2026-01
  (3) N tháng:    --months_back 6 [--end_date 05-02-2026]
  (4) Date range: --start_date 05-08-2025 --end_date 05-02-2026
  (5) Interactive menu (nếu không truyền args)

**ĐỊNH DẠNG NGÀY ĐẦU VÀO: DD-MM-YYYY** (ví dụ 05-02-2026)

Tự động hoá dữ liệu:
- Nếu end_date user chọn > ngày dữ liệu đang có trong CSV
  => tự gọi OHLCV_data.update_one_symbol(...) để fetch phần thiếu (append + dedup)

Tích hợp LSTM (binary, directional):
- Đọc từ preds CSV (bạn đang dùng sẵn)
- Chọn dòng mới nhất nhưng <= end_date của báo cáo

Tích hợp PatchTST_V2 (regression, log-return):
- Nhận qua file JSON sidecar do backend tạo: --patchtst_forecast_json
- Nhét vào report key: patchtst_forecast

Run examples:
  python generate_ohlcv_report.py --data_dir data/ohlcv/raw --symbol VIC --months_back 6 --end_date 05-02-2026
  python generate_ohlcv_report.py --data_dir data/ohlcv/raw --symbol VIC --start_date 05-08-2025 --end_date 05-02-2026
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import numpy as np
import pandas as pd

# import updater (cùng folder)
try:
    from OHLCV_data import update_one_symbol
except Exception:
    update_one_symbol = None


# -----------------------------
# Helpers (NEW)
# -----------------------------
def safe_tag(tag: str) -> str:
    return tag.replace(" ", "").replace("/", "-").replace(":", "-").replace("__", "_")


def _safe_float(x) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return float("nan")
        return v
    except Exception:
        return float("nan")


def _pred_close_from_patchtst(patchtst_fc: Dict) -> Tuple[float, float, float]:
    """
    Return: (close_t, pred_return_ratio, pred_close)
    - pred_return (ratio): 0.01 = +1%
    - pred_close = close_t * (1 + pred_return)
    Fallback: if pred_return missing, use pred_log_return:
      pred_close = close_t * exp(pred_log_return)
      pred_return_ratio = exp(pred_log_return) - 1
    """
    if not isinstance(patchtst_fc, dict) or not patchtst_fc:
        return float("nan"), float("nan"), float("nan")

    close_t = _safe_float(patchtst_fc.get("close_t", float("nan")))
    pred_return = patchtst_fc.get("pred_return", None)
    pred_log_return = patchtst_fc.get("pred_log_return", None)

    pr = _safe_float(pred_return)
    plr = _safe_float(pred_log_return)

    pred_close = float("nan")
    pred_return_ratio = float("nan")

    if not math.isnan(close_t):
        if not math.isnan(pr):
            pred_return_ratio = pr
            pred_close = close_t * (1.0 + pred_return_ratio)
        elif not math.isnan(plr):
            # fallback via log-return
            pred_close = close_t * math.exp(plr)
            pred_return_ratio = math.exp(plr) - 1.0

    return close_t, pred_return_ratio, pred_close


def _get_horizon_from_patchtst(patchtst_fc: Optional[Dict]) -> int:
    """
    Try best to get H from patchtst sidecar.
    Default = 5 if not found.
    """
    if not isinstance(patchtst_fc, dict) or not patchtst_fc:
        return 5
    h = patchtst_fc.get("horizon", None)
    try:
        if h is None:
            return 5
        return int(h)
    except Exception:
        return 5


# -----------------------------
# Load OHLCV
# -----------------------------
def load_ohlcv_csv(data_dir: Path, symbol: str) -> pd.DataFrame:
    fp = data_dir / f"{symbol.upper()}.csv"
    if not fp.exists():
        raise FileNotFoundError(f"Thiếu OHLCV CSV: {fp}")

    df = pd.read_csv(fp)
    required = {"date", "close"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"CSV không hợp lệ: {fp} (cần cột: {sorted(required)})")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
    df = df[df["close"] > 0].copy()

    for c in ["open", "high", "low", "volume"]:
        if c not in df.columns:
            df[c] = np.nan

    return df


def list_symbols_from_dir(data_dir: Path) -> List[str]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy data_dir: {data_dir}")
    syms = []
    for fp in sorted(data_dir.glob("*.csv")):
        name = fp.stem.strip().upper()
        if name.isalpha():
            syms.append(name)
    seen, out = set(), []
    for s in syms:
        if s not in seen:
            out.append(s)
            seen.add(s)
    return out


# -----------------------------
# Date parsing (DD-MM-YYYY)
# -----------------------------
def parse_date_dmy(s: str) -> pd.Timestamp:
    s = str(s).strip()
    dt = pd.to_datetime(s, format="%d-%m-%Y", errors="coerce")
    if pd.isna(dt):
        raise ValueError(f"Ngày không hợp lệ: {s} (đúng DD-MM-YYYY, ví dụ 05-02-2026)")
    return pd.Timestamp(dt.date())


def today_ts() -> pd.Timestamp:
    return pd.Timestamp(datetime.now().date())


# -----------------------------
# Period helpers
# -----------------------------
def quarter_to_dates(year: int, q: int) -> Tuple[pd.Timestamp, pd.Timestamp]:
    if q not in (1, 2, 3, 4):
        raise ValueError("Quý phải trong 1..4")
    start_month = {1: 1, 2: 4, 3: 7, 4: 10}[q]
    start = pd.Timestamp(year=year, month=start_month, day=1)
    end_month = start_month + 2
    end = pd.Timestamp(year=year, month=end_month, day=1) + pd.offsets.MonthEnd(1)
    return start, end


def month_to_dates(ym: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    ym = ym.strip()
    dt = pd.to_datetime(ym + "-01", errors="coerce")
    if pd.isna(dt):
        raise ValueError(f"Tháng không hợp lệ: {ym} (đúng format YYYY-MM)")
    start = pd.Timestamp(dt.year, dt.month, 1)
    end = start + pd.offsets.MonthEnd(1)
    return start, end


def parse_quarter_str(qs: str) -> Tuple[int, int]:
    qs = qs.strip().upper().replace(" ", "")
    if "Q" not in qs:
        raise ValueError("quarter phải dạng 2025Q4")
    y, q = qs.split("Q", 1)
    return int(y), int(q)


def available_quarters(df: pd.DataFrame) -> List[str]:
    d = df.copy()
    d["year"] = d["date"].dt.year
    d["q"] = d["date"].dt.quarter
    return (
        d[["year", "q"]]
        .drop_duplicates()
        .sort_values(["year", "q"])
        .apply(lambda r: f"{int(r['year'])}Q{int(r['q'])}", axis=1)
        .tolist()
    )


def available_months(df: pd.DataFrame) -> List[str]:
    d = df.copy()
    d["ym"] = d["date"].dt.to_period("M").astype(str)
    return d[["ym"]].drop_duplicates().sort_values("ym")["ym"].tolist()


def months_back_range(end_date: pd.Timestamp, n_months: int) -> Tuple[pd.Timestamp, pd.Timestamp]:
    if n_months <= 0:
        raise ValueError("--months_back phải > 0")
    end = pd.Timestamp(end_date.date())
    start = end - pd.DateOffset(months=n_months)
    return pd.Timestamp(start.date()), pd.Timestamp(end.date())


def filter_period(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    out = df[(df["date"] >= start) & (df["date"] <= end)].copy()
    return out.sort_values("date").reset_index(drop=True)


# -----------------------------
# Indicators
# -----------------------------
def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    close = pd.to_numeric(close, errors="coerce").astype(float)
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = (-delta).clip(lower=0.0)
    roll_up = up.ewm(alpha=1 / period, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / period, adjust=False).mean().replace(0.0, np.nan)
    rs = roll_up / roll_down
    return 100.0 - (100.0 / (1.0 + rs))


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def bollinger(close: pd.Series, window: int = 20, num_std: float = 2.0):
    mid = close.rolling(window, min_periods=window).mean()
    std = close.rolling(window, min_periods=window).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    return lower, mid, upper


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = true_range(df["high"], df["low"], df["close"])
    return tr.ewm(alpha=1 / period, adjust=False).mean()


# -----------------------------
# Metrics
# -----------------------------
def max_drawdown(close: pd.Series) -> float:
    if close is None or close.empty:
        return float("nan")
    peak = close.cummax()
    dd = close / peak - 1.0
    return float(dd.min()) if len(dd) else float("nan")


def annualized_vol(daily_ret: pd.Series, trading_days: int = 252) -> float:
    daily_ret = daily_ret.dropna()
    if daily_ret.empty:
        return float("nan")
    return float(daily_ret.std(ddof=0) * math.sqrt(trading_days))


def cagr(close: pd.Series, trading_days: int = 252) -> float:
    if close is None or close.empty:
        return float("nan")
    first = float(close.iloc[0])
    last = float(close.iloc[-1])
    if first <= 0:
        return float("nan")
    years = len(close) / trading_days
    if years <= 0:
        return float("nan")
    return (last / first) ** (1 / years) - 1


def compute_recent_return(close: pd.Series, lookback_days: int) -> float:
    if close is None or close.empty or len(close) <= lookback_days:
        return float("nan")
    return float(close.iloc[-1] / close.iloc[-1 - lookback_days] - 1.0)


def sharpe_approx(daily_ret: pd.Series, trading_days: int = 252) -> float:
    daily_ret = daily_ret.dropna()
    if len(daily_ret) < 30:
        return float("nan")
    mu = float(daily_ret.mean())
    sd = float(daily_ret.std(ddof=0))
    if sd == 0:
        return float("nan")
    return float((mu / sd) * math.sqrt(trading_days))


def win_rate(daily_ret: pd.Series) -> float:
    daily_ret = daily_ret.dropna()
    if daily_ret.empty:
        return float("nan")
    return float((daily_ret > 0).mean())


def hi_lo_rolling(close_all: pd.Series, window: int = 252) -> Tuple[float, float]:
    if close_all is None or close_all.empty:
        return float("nan"), float("nan")
    w = close_all.tail(window)
    if w.empty:
        return float("nan"), float("nan")
    return float(w.max()), float(w.min())


def volume_trend(volume: pd.Series) -> Tuple[float, str]:
    if volume is None or volume.empty:
        return float("nan"), "NA"
    vol20 = volume.rolling(20, min_periods=20).mean()
    vol60 = volume.rolling(60, min_periods=60).mean()
    if pd.isna(vol20.iloc[-1]) or pd.isna(vol60.iloc[-1]) or vol60.iloc[-1] == 0:
        return float("nan"), "NA"
    r = float(vol20.iloc[-1] / vol60.iloc[-1])
    if r >= 1.15:
        return r, "Tăng (TB 20 phiên > 60 phiên)"
    if r <= 0.85:
        return r, "Giảm (TB 20 phiên < 60 phiên)"
    return r, "Ổn định"


def close_position_vs_ma(last_close: float, ma: float) -> str:
    if ma is None or (isinstance(ma, float) and math.isnan(ma)):
        return "NA"
    return "Trên" if last_close > ma else "Dưới"


def make_signal(close_last, ma20, ma50, ma200, rsi_last, vol_ann, max_dd, ret_1m) -> Tuple[str, str, str]:
    trend = "SIDEWAYS"
    if all(not math.isnan(v) for v in [ma20, ma50, ma200]):
        if close_last > ma20 > ma50 > ma200:
            trend = "STRONG UPTREND"
        elif close_last > ma50 and ma50 > ma200:
            trend = "UPTREND"
        elif close_last < ma50 and ma50 < ma200:
            trend = "DOWNTREND"
        elif close_last < ma20 < ma50 < ma200:
            trend = "STRONG DOWNTREND"

    flags = []
    if not math.isnan(vol_ann) and vol_ann > 0.35:
        flags.append("Biến động cao (vol năm > 35%)")
    if not math.isnan(max_dd) and max_dd < -0.35:
        flags.append("Sụt giảm lớn (MaxDD < -35%)")
    if not math.isnan(rsi_last) and rsi_last >= 70:
        flags.append("RSI quá mua (>=70)")
    if not math.isnan(ret_1m) and ret_1m < -0.10:
        flags.append("Động lượng 1 tháng yếu (< -10%)")

    risk_notes = "; ".join(flags) if flags else "Không phát hiện cảnh báo lớn theo rule đơn giản."

    signal = "CHỜ"
    if trend in ("STRONG UPTREND", "UPTREND"):
        if (math.isnan(rsi_last) or rsi_last < 70) and (math.isnan(max_dd) or max_dd > -0.45):
            signal = "CÓ THỂ CÂN NHẮC (kèm quản trị rủi ro)"
        else:
            signal = "CHỜ THÊM (rủi ro tăng)"
    elif trend in ("DOWNTREND", "STRONG DOWNTREND"):
        signal = "THẬN TRỌNG (xu hướng giảm)"
    else:
        signal = "CHỜ XÁC NHẬN"

    return trend, signal, risk_notes


# -----------------------------
# LSTM prediction reader
# -----------------------------
@dataclass
class LSTMPred:
    symbol: str
    asof_date: str
    asof_close: float
    pred_label: str
    prob_up: float
    prob_down: float
    confidence: float


def read_lstm_pred_upto(preds_csv: Path, symbol: str, end_date: pd.Timestamp) -> Optional[LSTMPred]:
    if preds_csv is None or not Path(preds_csv).exists():
        return None

    df = pd.read_csv(preds_csv)
    if df.empty:
        return None

    need_cols = {"asof_date", "symbol", "prob_up", "prob_down", "pred_label"}
    if not need_cols.issubset(set(df.columns)):
        return None

    d = df.copy()
    d["symbol"] = d["symbol"].astype(str).str.upper()
    d = d[d["symbol"] == symbol.upper()].copy()
    if d.empty:
        return None

    d["asof_date_dt"] = pd.to_datetime(d["asof_date"], errors="coerce")
    d = d.dropna(subset=["asof_date_dt"]).copy()
    if d.empty:
        return None

    end_dt = pd.Timestamp(end_date)
    d_le = d[d["asof_date_dt"] <= end_dt].sort_values("asof_date_dt")
    if d_le.empty:
        d_le = d.sort_values("asof_date_dt")

    r = d_le.iloc[-1].to_dict()

    prob_up = float(r.get("prob_up", np.nan))
    prob_down = float(r.get("prob_down", np.nan))
    confidence = float(np.nanmax([prob_up, prob_down])) if (not np.isnan(prob_up) and not np.isnan(prob_down)) else float("nan")
    asof_close = float(r.get("asof_close", np.nan)) if "asof_close" in r else float("nan")

    return LSTMPred(
        symbol=symbol.upper(),
        asof_date=str(r.get("asof_date")),
        asof_close=asof_close,
        pred_label=str(r.get("pred_label")),
        prob_up=prob_up,
        prob_down=prob_down,
        confidence=confidence,
    )


# -----------------------------
# PatchTST forecast reader (sidecar JSON)
# -----------------------------
def read_patchtst_forecast(forecast_json: str) -> Optional[Dict]:
    if not forecast_json:
        return None
    p = Path(str(forecast_json))
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        try:
            return json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            return None


# -----------------------------
# Analysis output
# -----------------------------
@dataclass
class AnalysisResult:
    symbol: str
    period_tag: str
    start: str
    end: str
    n: int

    first_close: float
    last_close: float
    total_return: float

    cagr: float
    vol_ann: float
    max_dd: float
    sharpe: float
    win_rate: float

    ret_1w: float
    ret_1m: float
    ret_3m: float

    ma20_last: float
    ma50_last: float
    ma200_last: float
    rsi_last: float

    macd_last: float
    macd_signal_last: float
    macd_hist_last: float

    bb_lower_last: float
    bb_mid_last: float
    bb_upper_last: float
    close_vs_bb: str

    atr14: float
    atr14_pct: float

    vol_ratio_20_60: float
    vol_trend: str
    avg_volume: float
    med_volume: float
    avg_value: float

    hi_52w: float
    lo_52w: float

    trend_label: str
    signal_label: str
    risk_notes: str


def analyze(df_period: pd.DataFrame, df_all: pd.DataFrame, symbol: str, start: pd.Timestamp, end: pd.Timestamp, period_tag: str) -> AnalysisResult:
    d = df_period.sort_values("date").reset_index(drop=True).copy()

    close = d["close"].astype("float64")
    volume = d["volume"].astype("float64")
    daily_ret = close.pct_change()

    all_sorted = df_all.sort_values("date").reset_index(drop=True).copy()
    all_sorted["ma20"] = all_sorted["close"].rolling(20, min_periods=20).mean()
    all_sorted["ma50"] = all_sorted["close"].rolling(50, min_periods=50).mean()
    all_sorted["ma200"] = all_sorted["close"].rolling(200, min_periods=200).mean()
    d = d.merge(all_sorted[["date", "ma20", "ma50", "ma200"]], on="date", how="left")

    ma20_last = float(d["ma20"].iloc[-1]) if pd.notna(d["ma20"].iloc[-1]) else float("nan")
    ma50_last = float(d["ma50"].iloc[-1]) if pd.notna(d["ma50"].iloc[-1]) else float("nan")
    ma200_last = float(d["ma200"].iloc[-1]) if pd.notna(d["ma200"].iloc[-1]) else float("nan")

    rsi14 = rsi(close, 14)
    rsi_last = float(rsi14.iloc[-1]) if pd.notna(rsi14.iloc[-1]) else float("nan")

    macd_line, sig_line, hist = macd(close, 12, 26, 9)
    macd_last = float(macd_line.iloc[-1]) if pd.notna(macd_line.iloc[-1]) else float("nan")
    macd_sig_last = float(sig_line.iloc[-1]) if pd.notna(sig_line.iloc[-1]) else float("nan")
    macd_hist_last = float(hist.iloc[-1]) if pd.notna(hist.iloc[-1]) else float("nan")

    bb_l, bb_m, bb_u = bollinger(close, 20, 2.0)
    bb_lower_last = float(bb_l.iloc[-1]) if pd.notna(bb_l.iloc[-1]) else float("nan")
    bb_mid_last = float(bb_m.iloc[-1]) if pd.notna(bb_m.iloc[-1]) else float("nan")
    bb_upper_last = float(bb_u.iloc[-1]) if pd.notna(bb_u.iloc[-1]) else float("nan")

    last_close = float(close.iloc[-1])
    close_vs_bb = "NA"
    if not math.isnan(bb_lower_last) and not math.isnan(bb_upper_last):
        if last_close > bb_upper_last:
            close_vs_bb = "Trên dải trên"
        elif last_close < bb_lower_last:
            close_vs_bb = "Dưới dải dưới"
        else:
            close_vs_bb = "Trong dải"

    atr14_series = atr(d, 14)
    atr14_last = float(atr14_series.iloc[-1]) if pd.notna(atr14_series.iloc[-1]) else float("nan")
    atr14_pct = float(atr14_last / last_close) if (not math.isnan(atr14_last) and last_close > 0) else float("nan")

    first_close = float(close.iloc[0])
    total_ret = (last_close / first_close - 1.0) if first_close > 0 else float("nan")

    cagr_val = cagr(close)
    vol_ann = annualized_vol(daily_ret)
    mdd = max_drawdown(close)

    ret_1w = compute_recent_return(close, 5)
    ret_1m = compute_recent_return(close, 21)
    ret_3m = compute_recent_return(close, 63)

    sharpe_val = sharpe_approx(daily_ret)
    winrate_val = win_rate(daily_ret)

    vr, vlabel = volume_trend(volume)

    avg_vol = float(volume.dropna().mean()) if volume.dropna().size else float("nan")
    med_vol = float(volume.dropna().median()) if volume.dropna().size else float("nan")
    avg_value = float((close * volume).dropna().mean()) if (close * volume).dropna().size else float("nan")

    hi_52w, lo_52w = hi_lo_rolling(df_all["close"].astype("float64"), 252)
    trend, signal, risks = make_signal(last_close, ma20_last, ma50_last, ma200_last, rsi_last, vol_ann, mdd, ret_1m)

    return AnalysisResult(
        symbol=symbol.upper(),
        period_tag=period_tag,
        start=str(pd.Timestamp(start).date()),
        end=str(pd.Timestamp(end).date()),
        n=len(d),

        first_close=first_close,
        last_close=last_close,
        total_return=total_ret,

        cagr=cagr_val,
        vol_ann=vol_ann,
        max_dd=mdd,
        sharpe=sharpe_val,
        win_rate=winrate_val,

        ret_1w=ret_1w,
        ret_1m=ret_1m,
        ret_3m=ret_3m,

        ma20_last=ma20_last,
        ma50_last=ma50_last,
        ma200_last=ma200_last,
        rsi_last=rsi_last,

        macd_last=macd_last,
        macd_signal_last=macd_sig_last,
        macd_hist_last=macd_hist_last,

        bb_lower_last=bb_lower_last,
        bb_mid_last=bb_mid_last,
        bb_upper_last=bb_upper_last,
        close_vs_bb=close_vs_bb,

        atr14=atr14_last,
        atr14_pct=atr14_pct,

        vol_ratio_20_60=vr,
        vol_trend=vlabel,
        avg_volume=avg_vol,
        med_volume=med_vol,
        avg_value=avg_value,

        hi_52w=hi_52w,
        lo_52w=lo_52w,

        trend_label=trend,
        signal_label=signal,
        risk_notes=risks,
    )


# -----------------------------
# JSON helpers
# -----------------------------
def to_pct(x: float) -> Optional[float]:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return float(x) * 100.0


def to_float(x: float) -> Optional[float]:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return float(x)


def build_report_json(res: AnalysisResult, lstm_pred: Optional[LSTMPred], patchtst_fc: Optional[Dict]) -> Dict:
    trend_map_vi = {
        "STRONG UPTREND": "Xu hướng tăng mạnh",
        "UPTREND": "Xu hướng tăng",
        "SIDEWAYS": "Đi ngang",
        "DOWNTREND": "Xu hướng giảm",
        "STRONG DOWNTREND": "Xu hướng giảm mạnh",
    }

    out = {
        "doc_type": "price_report",
        "symbol": res.symbol,
        "period": {"tag": res.period_tag, "start": res.start, "end": res.end, "n_sessions": res.n},
        "summary": {
            "trend_rule": trend_map_vi.get(res.trend_label, res.trend_label),
            "signal_rule": res.signal_label,
            "total_return_pct": to_pct(res.total_return),
            "vol_ann_pct": to_pct(res.vol_ann),
            "max_drawdown_pct": to_pct(res.max_dd),
            "rsi14": to_float(res.rsi_last),
            "price_vs_ma50": close_position_vs_ma(res.last_close, res.ma50_last),
            "price_vs_ma200": close_position_vs_ma(res.last_close, res.ma200_last),
            "bollinger_position": res.close_vs_bb,
            "risk_notes": res.risk_notes,
            "disclaimer": "Nội dung chỉ mang tính tham khảo/học thuật, không phải khuyến nghị đầu tư.",
        },
        "performance_risk": {
            "first_close": to_float(res.first_close),
            "last_close": to_float(res.last_close),
            "total_return_pct": to_pct(res.total_return),
            "cagr_pct": to_pct(res.cagr),
            "vol_ann_pct": to_pct(res.vol_ann),
            "max_drawdown_pct": to_pct(res.max_dd),
            "sharpe_approx": to_float(res.sharpe),
            "win_rate_pct": to_pct(res.win_rate),
            "ret_1w_pct": to_pct(res.ret_1w),
            "ret_1m_pct": to_pct(res.ret_1m),
            "ret_3m_pct": to_pct(res.ret_3m),
            "hi_52w": to_float(res.hi_52w),
            "lo_52w": to_float(res.lo_52w),
            "atr14": to_float(res.atr14),
            "atr14_pct": to_pct(res.atr14_pct),
        },
        "technical_indicators": {
            "ma20": to_float(res.ma20_last),
            "ma50": to_float(res.ma50_last),
            "ma200": to_float(res.ma200_last),
            "rsi14": to_float(res.rsi_last),
            "macd": to_float(res.macd_last),
            "macd_signal": to_float(res.macd_signal_last),
            "macd_hist": to_float(res.macd_hist_last),
            "bollinger": {
                "lower": to_float(res.bb_lower_last),
                "mid": to_float(res.bb_mid_last),
                "upper": to_float(res.bb_upper_last),
                "position": res.close_vs_bb,
            },
            "volume_trend_20_60": {"label": res.vol_trend, "ratio": to_float(res.vol_ratio_20_60)},
        },
        "patchtst_forecast": None,
        "lstm_directional_forecast": None,
        "notes": [
            "PatchTST_V2 là dự báo lợi suất sau H phiên dựa trên OHLCV + indicators, không phải khuyến nghị đầu tư.",
            "Không nên dùng 1 tín hiệu đơn lẻ để ra quyết định; nên kết hợp quản trị rủi ro và bối cảnh thị trường.",
        ],
    }

    # PatchTST (✅ thêm pred_return + pred_close)
    if patchtst_fc is None:
        out["patchtst_forecast"] = {"found": False, "message": "Không có forecast PatchTST_V2 (thiếu sidecar JSON)."}
    else:
        close_t, pred_return_ratio, pred_close = _pred_close_from_patchtst(patchtst_fc)
        pred_return_pct = (pred_return_ratio * 100.0) if (not math.isnan(pred_return_ratio)) else float("nan")

        out["patchtst_forecast"] = {
            "found": True,
            "asof_date": patchtst_fc.get("asof_date"),
            "horizon": patchtst_fc.get("horizon"),
            "pred_log_return": to_float(_safe_float(patchtst_fc.get("pred_log_return", float("nan")))),
            "pred_return": to_float(pred_return_ratio),
            "pred_return_pct": to_float(pred_return_pct),
            "pred_close": to_float(pred_close),
            "signal": patchtst_fc.get("signal"),
            "close_t": to_float(close_t),
            "model_path": patchtst_fc.get("model_path"),
            "scaler_path": patchtst_fc.get("scaler_path"),
            "disclaimer": "Dự báo từ mô hình chuỗi thời gian (PatchTST). Chỉ mang tính tham khảo/học thuật.",
        }

    # LSTM
    if lstm_pred is None:
        out["lstm_directional_forecast"] = {
            "found": False,
            "message": "Không tìm thấy tín hiệu LSTM phù hợp (thiếu CSV hoặc không có dòng cho mã này).",
        }
    else:
        pred_vi = "Tăng" if str(lstm_pred.pred_label).upper() == "UP" else "Giảm"
        out["lstm_directional_forecast"] = {
            "found": True,
            "asof_date": lstm_pred.asof_date,
            "pred_label": str(lstm_pred.pred_label).upper(),
            "pred_vi": pred_vi,
            "prob_up": to_float(lstm_pred.prob_up),
            "prob_down": to_float(lstm_pred.prob_down),
            "confidence": to_float(lstm_pred.confidence),
            "confidence_pct": to_pct(lstm_pred.confidence),
            "disclaimer": "Đây là xác suất từ mô hình ML, chỉ dùng tham khảo; không nên dùng một mình để quyết định đầu tư.",
        }

    return out


# -----------------------------
# Auto-update OHLCV if missing
# -----------------------------
def ensure_ohlcv_upto(data_dir: Path, symbol: str, need_end: pd.Timestamp, default_start_for_first_time: str = "2020-01-01"):
    """
    Nếu need_end > last_date_in_csv => gọi update_one_symbol để fetch phần thiếu.
    """
    if update_one_symbol is None:
        return  # không import được updater thì thôi

    csv_path = data_dir / f"{symbol.upper()}.csv"
    if not csv_path.exists():
        update_one_symbol(symbol.upper(), csv_path, default_start_for_first_time, need_end.strftime("%Y-%m-%d"), sleep=0.4)
        return

    try:
        df = pd.read_csv(csv_path)
        if df.empty or "date" not in df.columns:
            update_one_symbol(symbol.upper(), csv_path, default_start_for_first_time, need_end.strftime("%Y-%m-%d"), sleep=0.4)
            return
        last = pd.to_datetime(df["date"], errors="coerce").max()
        if pd.isna(last):
            update_one_symbol(symbol.upper(), csv_path, default_start_for_first_time, need_end.strftime("%Y-%m-%d"), sleep=0.4)
            return
        last = pd.Timestamp(last.date())
        if need_end > last:
            update_one_symbol(symbol.upper(), csv_path, default_start_for_first_time, need_end.strftime("%Y-%m-%d"), sleep=0.4)
    except Exception:
        update_one_symbol(symbol.upper(), csv_path, default_start_for_first_time, need_end.strftime("%Y-%m-%d"), sleep=0.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data/price/ohlcv/raw")
    ap.add_argument("--out_dir", type=str, default="data/price/reports")

    # REQUIRED: run by command only
    ap.add_argument("--symbol", type=str, required=True)
    ap.add_argument("--start_date", type=str, required=True)  # DD-MM-YYYY
    ap.add_argument("--end_date", type=str, default="")       # DD-MM-YYYY (optional)

    # fetch behavior
    ap.add_argument("--auto_fetch_missing", type=int, default=1)  # 1=on
    ap.add_argument("--fetch_start_default", type=str, default="2020-01-01")  # khi chưa có file

    # LSTM preds CSV (set "" to disable)
    ap.add_argument("--preds_csv", type=str, default="data/price/preds/lstm_bin_signal_latest.csv")

    # PatchTST forecast sidecar (optional)
    ap.add_argument("--patchtst_forecast_json", type=str, default="", help="Path to PatchTST forecast sidecar JSON")

    ap.add_argument("--title", type=str, default="")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    symbol = args.symbol.strip().upper()

    # start/end: DD-MM-YYYY, end default = today
    target_start = parse_date_dmy(args.start_date)
    target_end = parse_date_dmy(args.end_date) if args.end_date.strip() else today_ts()
    target_end = min(target_end, today_ts())

    if target_start > target_end:
        target_start, target_end = target_end, target_start

    period_tag = f"RANGE_{target_start.date()}_{target_end.date()}"

    # Auto fetch missing OHLCV up to target_end (if enabled)
    if int(args.auto_fetch_missing) == 1:
        ensure_ohlcv_upto(
            data_dir,
            symbol,
            pd.Timestamp(target_end.date()),
            default_start_for_first_time=args.fetch_start_default
        )

    # Load data after potential update
    df_all = load_ohlcv_csv(data_dir, symbol).sort_values("date").reset_index(drop=True)
    if df_all.empty:
        raise RuntimeError(f"Không có dữ liệu cho {symbol}")

    # Filter period
    df_period = filter_period(df_all, target_start, target_end)
    if df_period.empty:
        raise RuntimeError(f"Không có dòng cho {symbol} trong {period_tag}. Hãy chọn giai đoạn khác.")

    start_real = pd.Timestamp(df_period["date"].iloc[0])
    end_real = pd.Timestamp(df_period["date"].iloc[-1])

    # Read PatchTST forecast (sidecar) first (to get H for filename)
    patchtst_fc = read_patchtst_forecast(args.patchtst_forecast_json)
    H = _get_horizon_from_patchtst(patchtst_fc)

    # Analyze
    res = analyze(df_period, df_all, symbol, start_real, end_real, period_tag=period_tag)

    # Read LSTM preds (optional)
    preds_csv = Path(args.preds_csv) if args.preds_csv else None
    lstm_pred = read_lstm_pred_upto(preds_csv, symbol, end_real) if preds_csv else None

    # Build report JSON
    title = args.title.strip() if args.title.strip() else f"Báo cáo giá - {symbol} ({period_tag})"
    report = build_report_json(res, lstm_pred, patchtst_fc)
    report["title"] = title

    # ✅ output filename includes H to avoid collision across horizons
    out_name = f"{symbol}_H{int(H)}_{safe_tag(period_tag)}.json"
    report_path = out_dir / out_name
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nDONE")
    print(f"JSON report: {report_path.resolve()}")
    if args.patchtst_forecast_json:
        print(f"PatchTST forecast JSON: {Path(args.patchtst_forecast_json).resolve() if Path(args.patchtst_forecast_json).exists() else args.patchtst_forecast_json}")
    if preds_csv:
        print(f"LSTM preds CSV: {preds_csv.resolve() if preds_csv.exists() else preds_csv}")


if __name__ == "__main__":
    main()