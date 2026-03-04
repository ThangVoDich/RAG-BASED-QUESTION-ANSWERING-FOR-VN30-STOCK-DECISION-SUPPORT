# build_dataset_reg_v2.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd

# ===== Feature list (V2: best 15 features) =====
FEATURE_COLS = [
    "High",
    "Low",
    "Open",
    "Lag_1",
    "MA_5",
    "Lag_2",
    "EMA_12",
    "MA_10",
    "Lag_3",
    "Lag_5",
    "EMA_26",
    "MA_20",
    "Lag_10",
    "MA_50",
    "ATR_14",
]

REQUIRED_BASE = ["date", "open", "high", "low", "close", "volume"]


# ---------------------------
# Utils
# ---------------------------
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def require_cols(df: pd.DataFrame, cols: List[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names to lowercase and map common variants.
    """
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    col_map = {
        "datetime": "date",
        "time": "date",
        "vol": "volume",
        "volumn": "volume",
    }
    for k, v in col_map.items():
        if k in df.columns and v not in df.columns:
            df.rename(columns={k: v}, inplace=True)
    return df


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning:
    - parse date
    - numeric coercion
    - sort by date
    - drop duplicated date (keep last)
    - filter invalid values
    """
    df = df.copy()
    require_cols(df, REQUIRED_BASE)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()

    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "volume"]).copy()

    df = (
        df.sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )

    df = df[(df["close"] > 0) & (df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0)].copy()
    df = df[df["high"] >= df["low"]].copy()
    df = df[df["volume"] >= 0].copy()

    return df.reset_index(drop=True)


def time_split_indices(n: int, split_train: float, split_val: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Time split:
    train: first split_train
    val  : next split_val
    test : remaining
    """
    if not (0 < split_train < 1) or not (0 < split_val < 1):
        raise ValueError("split_train and split_val must be in (0,1).")
    split_test = 1.0 - split_train - split_val
    if split_test <= 0:
        raise ValueError(f"Invalid split: train={split_train}, val={split_val} => test={split_test}")

    n_train = int(n * split_train)
    n_val = int(n * split_val)
    n_test = n - n_train - n_val

    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise ValueError(
            f"Split invalid: n={n}, got train={n_train}, val={n_val}, test={n_test}. "
            f"Adjust split_train/split_val."
        )

    idx = np.arange(n)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


# ---------------------------
# Feature engineering (V2)
# ---------------------------
def add_ohlcv_features_v2(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build feature set V2: only best 15 features.
    """
    df = df.copy()
    require_cols(df, REQUIRED_BASE)
    df = df.sort_values("date").reset_index(drop=True)

    # Base (as feature names)
    df["Open"] = df["open"]
    df["High"] = df["high"]
    df["Low"] = df["low"]

    # Lags on close
    for k in [1, 2, 3, 5, 10]:
        df[f"Lag_{k}"] = df["close"].shift(k)

    # MAs on close
    for w in [5, 10, 20, 50]:
        df[f"MA_{w}"] = df["close"].rolling(window=w, min_periods=w).mean()

    # EMAs on close
    df["EMA_12"] = df["close"].ewm(span=12, adjust=False).mean()
    df["EMA_26"] = df["close"].ewm(span=26, adjust=False).mean()

    # ATR_14 (SMA of True Range)
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["ATR_14"] = tr.rolling(window=14, min_periods=14).mean()

    return df


def build_feature_frame(df_symbol: pd.DataFrame) -> pd.DataFrame:
    """
    Output: date, close, FEATURE_COLS
    """
    df = add_ohlcv_features_v2(df_symbol)

    # remove inf and force float dtype
    df[FEATURE_COLS] = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    df[FEATURE_COLS] = df[FEATURE_COLS].astype(np.float32)

    # drop rows missing any feature
    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    keep = ["date", "close"] + FEATURE_COLS
    return df[keep].copy()


# ---------------------------
# Label: log-return + future close
# ---------------------------
def add_reg_label_log_return(df_feat: pd.DataFrame, H: int) -> pd.DataFrame:
    """
    Create:
      close_t      = close[t]
      future_close = close[t+H]
      y            = log(future_close / close_t)
    """
    df = df_feat.copy()
    df["close_t"] = df["close"]
    df["future_close"] = df["close"].shift(-H)
    df["y"] = np.log(df["future_close"] / df["close_t"])
    df["date_target"] = df["date"].shift(-H)

    df = df.dropna(subset=["y", "future_close", "date_target"]).reset_index(drop=True)
    return df


# ---------------------------
# Scaling (features only)
# ---------------------------
def fit_scaler(X2d: np.ndarray) -> Dict[str, np.ndarray]:
    mean = X2d.mean(axis=0)
    std = X2d.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return {"mean": mean, "std": std}


def apply_scaler(X2d: np.ndarray, scaler: Dict[str, np.ndarray]) -> np.ndarray:
    return (X2d - scaler["mean"]) / scaler["std"]


# ---------------------------
# Windowing
# ---------------------------
def make_windows_reg(df: pd.DataFrame, L: int, symbol: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    X window ends at t (df row index = end)
    y is log-return from close_t -> future_close at t+H (already aligned in df)
    """
    feats = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["y"].to_numpy(dtype=np.float32)

    dates_end = df["date"].to_numpy()
    dates_target = df["date_target"].to_numpy()
    close_t = df["close_t"].to_numpy(dtype=np.float32)
    future_close = df["future_close"].to_numpy(dtype=np.float32)

    X_list, y_list, meta_rows = [], [], []
    for end in range(L - 1, len(df)):
        start = end - (L - 1)
        X_list.append(feats[start:end + 1])
        y_list.append(y[end])
        meta_rows.append(
            {
                "symbol": symbol,
                "date_end": str(dates_end[end]),
                "date_target": str(dates_target[end]),
                "close_t": float(close_t[end]),
                "future_close": float(future_close[end]),
                "y": float(y[end]),
            }
        )

    if not X_list:
        X = np.empty((0, L, len(FEATURE_COLS)), dtype=np.float32)
        y_out = np.empty((0,), dtype=np.float32)
        meta = pd.DataFrame(columns=["symbol", "date_end", "date_target", "close_t", "future_close", "y"])
        return X, y_out, meta

    X = np.stack(X_list, axis=0).astype(np.float32)
    y_out = np.array(y_list, dtype=np.float32)
    meta = pd.DataFrame(meta_rows)
    return X, y_out, meta


# ---------------------------
# Load raw CSVs
# ---------------------------
def load_all_raw_csvs(raw_dir: Path) -> pd.DataFrame:
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV found in {raw_dir}")

    frames = []
    for fp in csv_files:
        df = pd.read_csv(fp)
        df = normalize_columns(df)

        if "symbol" not in df.columns:
            df["symbol"] = fp.stem.upper()
        else:
            df["symbol"] = df["symbol"].astype(str).str.upper()

        require_cols(df, ["symbol"] + REQUIRED_BASE)
        df = df[["symbol"] + REQUIRED_BASE].copy()
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)
    df_all["symbol"] = df_all["symbol"].astype(str).str.upper()

    df_all["date"] = pd.to_datetime(df_all["date"], errors="coerce")
    df_all = df_all.dropna(subset=["date"]).copy()
    df_all = df_all.sort_values(["symbol", "date"]).reset_index(drop=True)

    return df_all


# ---------------------------
# Build per symbol (V2 outputs)
# ---------------------------
def build_for_symbol(
    df_all: pd.DataFrame,
    symbol: str,
    out_dir: Path,
    L: int,
    H: int,
    split_train: float,
    split_val: float,
    min_rows_after_label: int = 400,
) -> None:
    sym_dir = out_dir / symbol
    ensure_dir(sym_dir)

    df_sym = df_all[df_all["symbol"] == symbol].copy()
    df_sym = normalize_columns(df_sym)
    df_sym = clean_ohlcv(df_sym)

    df_feat = build_feature_frame(df_sym)
    df_lab = add_reg_label_log_return(df_feat, H=H)

    n = len(df_lab)
    # V2 mất nhiều rows do MA_50, Lag_10, ATR_14
    if n < max(min_rows_after_label, L + 60):
        print(f"[{symbol}] SKIP: too few rows after features+label (n={n})")
        return

    idx_tr, idx_va, idx_te = time_split_indices(n, split_train, split_val)
    df_tr = df_lab.iloc[idx_tr].reset_index(drop=True)
    df_va = df_lab.iloc[idx_va].reset_index(drop=True)
    df_te = df_lab.iloc[idx_te].reset_index(drop=True)

    # fit scaler on train only (features only)
    Xtr = df_tr[FEATURE_COLS].to_numpy(dtype=np.float32)
    scaler = fit_scaler(Xtr)

    # apply scaler (write back as float32 DataFrame)
    df_tr[FEATURE_COLS] = pd.DataFrame(apply_scaler(Xtr, scaler).astype(np.float32), columns=FEATURE_COLS)

    Xva = df_va[FEATURE_COLS].to_numpy(dtype=np.float32)
    df_va[FEATURE_COLS] = pd.DataFrame(apply_scaler(Xva, scaler).astype(np.float32), columns=FEATURE_COLS)

    Xte = df_te[FEATURE_COLS].to_numpy(dtype=np.float32)
    df_te[FEATURE_COLS] = pd.DataFrame(apply_scaler(Xte, scaler).astype(np.float32), columns=FEATURE_COLS)

    # windowing
    X_tr, y_tr, meta_tr = make_windows_reg(df_tr, L=L, symbol=symbol)
    X_va, y_va, meta_va = make_windows_reg(df_va, L=L, symbol=symbol)
    X_te, y_te, meta_te = make_windows_reg(df_te, L=L, symbol=symbol)

    if len(y_tr) == 0 or len(y_va) == 0 or len(y_te) == 0:
        print(
            f"[{symbol}] SKIP: windowing empty splits "
            f"(train={len(y_tr)}, val={len(y_va)}, test={len(y_te)})"
        )
        return

    # ===== SAVE with _v2 suffix =====
    np.save(sym_dir / f"X_train_L{L}_H{H}_reg_v2.npy", X_tr)
    np.save(sym_dir / f"y_train_L{L}_H{H}_reg_v2.npy", y_tr)
    np.save(sym_dir / f"X_val_L{L}_H{H}_reg_v2.npy", X_va)
    np.save(sym_dir / f"y_val_L{L}_H{H}_reg_v2.npy", y_va)
    np.save(sym_dir / f"X_test_L{L}_H{H}_reg_v2.npy", X_te)
    np.save(sym_dir / f"y_test_L{L}_H{H}_reg_v2.npy", y_te)

    meta_tr.to_csv(sym_dir / f"meta_train_L{L}_H{H}_reg_v2.csv", index=False)
    meta_va.to_csv(sym_dir / f"meta_val_L{L}_H{H}_reg_v2.csv", index=False)
    meta_te.to_csv(sym_dir / f"meta_test_L{L}_H{H}_reg_v2.csv", index=False)

    with open(sym_dir / "scaler_v2.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "v2_best_15_features",
                "symbol": symbol,
                "features": FEATURE_COLS,
                "mean": scaler["mean"].tolist(),
                "std": scaler["std"].tolist(),
                "L": L,
                "H": H,
                "split_train": split_train,
                "split_val": split_val,
                "split_test": 1.0 - split_train - split_val,
                "target": "y = log(future_close / close_t)",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(sym_dir / "feature_list_v2.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(FEATURE_COLS))

    df_lab.to_csv(sym_dir / f"feature_table_with_logreturn_H{H}_v2.csv", index=False)

    print(
        f"[{symbol}] OK (V2) | rows={n} | "
        f"X_train={X_tr.shape}, X_val={X_va.shape}, X_test={X_te.shape}"
    )


# ---------------------------
# Main
# ---------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", type=str, default=str(Path("data") / "price" / "ohlcv" / "raw"))
    # ✅ V2 out dir riêng
    ap.add_argument("--out_dir", type=str, default=str(Path("data") / "price" / "ohlcv" / "dataset_reg_v2"))
    ap.add_argument("--symbol", type=str, default=None, help="Build only one symbol (for example: FPT).")
    ap.add_argument("--L", type=int, default=60)
    ap.add_argument("--H", type=int, default=5)

    # Split 80/10/10
    ap.add_argument("--split_train", type=float, default=0.80)
    ap.add_argument("--split_val", type=float, default=0.10)

    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    split_test = 1.0 - args.split_train - args.split_val
    if split_test <= 0:
        raise ValueError(
            f"Invalid split: train={args.split_train}, val={args.split_val} => test={split_test}"
        )

    df_all = load_all_raw_csvs(raw_dir)
    symbols = [args.symbol.upper()] if args.symbol else sorted(df_all["symbol"].unique().tolist())

    print("=== BUILD DATASET REG V2 (best 15 features) ===")
    print("Raw dir :", raw_dir)
    print("Out dir :", out_dir)
    print(f"Split   : train={args.split_train:.2f}, val={args.split_val:.2f}, test={split_test:.2f}")
    print(f"Config  : L={args.L}, H={args.H}")
    print("Features:", FEATURE_COLS)
    print("Symbols :", symbols)

    for sym in symbols:
        try:
            build_for_symbol(
                df_all=df_all,
                symbol=sym,
                out_dir=out_dir,
                L=args.L,
                H=args.H,
                split_train=args.split_train,
                split_val=args.split_val,
            )
        except Exception as e:
            print(f"[{sym}] ERROR: {e}")


if __name__ == "__main__":
    main()