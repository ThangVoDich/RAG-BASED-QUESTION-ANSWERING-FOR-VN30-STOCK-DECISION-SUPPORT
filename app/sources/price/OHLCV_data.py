# -*- coding: utf-8 -*-
"""
OHLCV_data_vci_only.py

Lấy OHLCV - CHỈ DÙNG VCI (vnstock)
- Có 2 chế độ:
  (1) full   : tải full từ --start tới --end (default hôm nay) và ghi đè file
  (2) update : nếu file đã tồn tại -> chỉ tải phần thiếu (từ last_date+1 tới end) rồi append + dedup
             nếu chưa tồn tại -> tải full

Output:
- CSV per symbol: <outdir>/<SYMBOL>.csv
- Columns (chuẩn hoá): date, open, high, low, close, volume
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, List, Dict, Any

import pandas as pd

# vnstock (VCI)
# pip install vnstock
from vnstock import Vnstock


@dataclass
class FetchConfig:
    symbol: str
    out_csv: Path
    start: str
    end: str
    sleep: float = 0.4


def _today_iso() -> str:
    return date.today().isoformat()


def _parse_date_any(s: str) -> date:
    s = str(s).strip()
    # try ISO first
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except Exception:
        pass
    # try dd-mm-yyyy
    try:
        return datetime.strptime(s, "%d-%m-%Y").date()
    except Exception:
        pass
    raise ValueError(f"Invalid date: {s}. Use YYYY-MM-DD or DD-MM-YYYY.")


def _to_iso(s: str) -> str:
    return _parse_date_any(s).isoformat()


def _normalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize columns to: date, open, high, low, close, volume
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    d = df.copy()
    d.columns = [c.strip().lower() for c in d.columns]

    # common mappings
    col_map = {
        "time": "date",
        "datetime": "date",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
        "vol": "volume",
        "volumn": "volume",
    }
    for k, v in list(col_map.items()):
        if k in d.columns and v not in d.columns:
            d.rename(columns={k: v}, inplace=True)

    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in d.columns]
    if missing:
        # try a more aggressive rename (vnstock sometimes uses 'Open', 'High'...)
        # already lowercased, so ignore.
        raise ValueError(f"Missing required columns after normalize: {missing}. Got columns={list(d.columns)}")

    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["date"]).copy()

    for c in ["open", "high", "low", "close", "volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["open", "high", "low", "close", "volume"]).copy()

    d = d.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    # basic sanity filters
    d = d[(d["close"] > 0) & (d["open"] > 0) & (d["high"] > 0) & (d["low"] > 0)].copy()
    d = d[d["high"] >= d["low"]].copy()
    d = d[d["volume"] >= 0].copy()

    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    return d[required].reset_index(drop=True)


def fetch_ohlcv_vci(symbol: str, start: str, end: str) -> pd.DataFrame:
    """
    Fetch OHLCV using vnstock (VCI).
    """
    sym = symbol.upper().strip()

    # vnstock usage pattern:
    # stock = Vnstock().stock(symbol="FPT", source="VCI")
    # df = stock.quote.history(start="2020-01-01", end="2024-01-01")
    stock = Vnstock().stock(symbol=sym, source="VCI")
    df = stock.quote.history(start=start, end=end)
    return _normalize_ohlcv_df(df)


def save_csv(df: pd.DataFrame, out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")


def load_existing(out_csv: Path) -> pd.DataFrame:
    if not out_csv.exists():
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    df = pd.read_csv(out_csv)
    return _normalize_ohlcv_df(df)


def merge_dedup(existing: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    if existing is None or existing.empty:
        return new_df.copy()
    if new_df is None or new_df.empty:
        return existing.copy()
    d = pd.concat([existing, new_df], axis=0, ignore_index=True)
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["date"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    return d.reset_index(drop=True)[["date", "open", "high", "low", "close", "volume"]]


def update_one_symbol(
    symbol: str,
    out_csv: Path,
    start: str,
    end: str,
    sleep: float = 0.4,
) -> Path:
    """
    Update mode:
      - If out_csv exists: fetch missing from last_date+1 -> end, append + dedup
      - If not exists: fetch full start -> end and save

    NOTE: start/end accept YYYY-MM-DD or DD-MM-YYYY; internally converted to ISO.
    """
    sym = symbol.upper().strip()
    out_csv = Path(out_csv)

    start_iso = _to_iso(start)
    end_iso = _to_iso(end)

    existing = load_existing(out_csv)
    if existing.empty:
        # full fetch
        df = fetch_ohlcv_vci(sym, start_iso, end_iso)
        save_csv(df, out_csv)
        time.sleep(max(0.0, float(sleep)))
        return out_csv

    # determine missing range
    last_date = pd.to_datetime(existing["date"], errors="coerce").max()
    if pd.isna(last_date):
        df = fetch_ohlcv_vci(sym, start_iso, end_iso)
        save_csv(df, out_csv)
        time.sleep(max(0.0, float(sleep)))
        return out_csv

    next_day = (pd.Timestamp(last_date).date() + timedelta(days=1)).isoformat()
    if next_day > end_iso:
        # already up-to-date
        return out_csv

    new_df = fetch_ohlcv_vci(sym, next_day, end_iso)
    merged = merge_dedup(existing, new_df)
    save_csv(merged, out_csv)
    time.sleep(max(0.0, float(sleep)))
    return out_csv


def full_one_symbol(
    symbol: str,
    out_csv: Path,
    start: str,
    end: str,
    sleep: float = 0.4,
) -> Path:
    """
    Full mode: always fetch start->end and overwrite.
    """
    sym = symbol.upper().strip()
    out_csv = Path(out_csv)
    start_iso = _to_iso(start)
    end_iso = _to_iso(end)
    df = fetch_ohlcv_vci(sym, start_iso, end_iso)
    save_csv(df, out_csv)
    time.sleep(max(0.0, float(sleep)))
    return out_csv


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=str, default="FPT", help="comma-separated, for example: FPT,VCB,VIC")
    ap.add_argument("--outdir", type=str, default="data/price/ohlcv/raw")
    ap.add_argument("--start", type=str, default="2019-01-01")
    ap.add_argument("--end", type=str, default="", help="YYYY-MM-DD or DD-MM-YYYY; default=today")
    ap.add_argument("--mode", type=str, default="update", choices=["update", "full"])
    ap.add_argument("--sleep", type=float, default=0.4)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    end = args.end.strip() or _today_iso()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    for sym in symbols:
        out_csv = outdir / f"{sym}.csv"
        if args.mode == "full":
            print(f"[FULL] {sym} {args.start} -> {end} => {out_csv}")
            full_one_symbol(sym, out_csv, args.start, end, sleep=args.sleep)
        else:
            print(f"[UPDATE] {sym} {args.start} -> {end} => {out_csv}")
            update_one_symbol(sym, out_csv, args.start, end, sleep=args.sleep)

    print("DONE")


if __name__ == "__main__":
    cli()