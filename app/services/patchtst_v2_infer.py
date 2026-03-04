# app/services/patchtst_v2_infer.py
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ===== V2 feature list (must match build_dataset_reg_v2.py & train_v2.py) =====
FEATURE_COLS_V2 = [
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


@dataclass
class PatchTSTForecast:
    symbol: str
    asof_date: str
    horizon: int
    pred_log_return: float      # y = log(future_close/close_t)
    pred_return: float          # r = exp(y) - 1
    signal: str
    model_path: str
    scaler_path: str
    close_t: float


# =========================
# PatchTST (same as train_v2.py)
# =========================
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = x.size(1)  # [B, P, D]
        return x + self.pe[:p, :].unsqueeze(0)


class PatchTSTRegressor(nn.Module):
    """
    Input : [B, L, F]
    Patchify along time axis and do Transformer over patches.
    Output: 1 scalar (normalized log-return if trained with y_norm).
    """
    def __init__(
        self,
        seq_len: int,
        n_features: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 256,
        nhead: int = 4,
        depth: int = 3,
        dropout: float = 0.1,
        dim_ff: int = 512,
        norm_first: bool = True,
    ):
        super().__init__()
        assert patch_len <= seq_len, "patch_len must be <= seq_len"
        self.seq_len = seq_len
        self.n_features = n_features
        self.patch_len = patch_len
        self.stride = stride

        self.num_patches = 1 + (seq_len - patch_len) // stride
        in_dim = patch_len * n_features

        self.patch_proj = nn.Linear(in_dim, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len=max(1024, self.num_patches + 5))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        b, l, f = x.shape
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)  # [B, P, patch_len, F]
        patches = patches.contiguous().view(b, patches.size(1), -1)             # [B, P, patch_len*F]
        return patches

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = self._patchify(x)      # [B, P, patch_len*F]
        z = self.patch_proj(patches)     # [B, P, D]
        z = self.pos(z)
        z = self.encoder(z)              # [B, P, D]
        z = z.mean(dim=1)                # mean pooling
        y = self.head(z).squeeze(-1)     # [B]
        return y


# =========================
# OHLCV + features (V2)
# =========================
REQUIRED_BASE = ["date", "open", "high", "low", "close", "volume"]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    col_map = {"datetime": "date", "time": "date", "vol": "volume", "volumn": "volume"}
    for k, v in col_map.items():
        if k in df.columns and v not in df.columns:
            df.rename(columns={k: v}, inplace=True)
    return df


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    missing = [c for c in REQUIRED_BASE if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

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


def load_ohlcv_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"OHLCV CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df = _normalize_columns(df)
    df = _clean_ohlcv(df)
    return df


def add_ohlcv_features_v2(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values("date").reset_index(drop=True)

    close = df["close"].astype(float)

    df["Open"] = df["open"].astype(np.float32)
    df["High"] = df["high"].astype(np.float32)
    df["Low"] = df["low"].astype(np.float32)

    for k in [1, 2, 3, 5, 10]:
        df[f"Lag_{k}"] = close.shift(k)

    for w in [5, 10, 20, 50]:
        df[f"MA_{w}"] = close.rolling(window=w, min_periods=w).mean()

    df["EMA_12"] = close.ewm(span=12, adjust=False).mean()
    df["EMA_26"] = close.ewm(span=26, adjust=False).mean()

    prev_close = close.shift(1)
    tr1 = (df["high"] - df["low"]).abs()
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["ATR_14"] = tr.rolling(window=14, min_periods=14).mean()

    out = df[["date", "close"] + FEATURE_COLS_V2].replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=FEATURE_COLS_V2).reset_index(drop=True)
    return out


# =========================
# Scaler (input scaling only)
# =========================
def load_scaler_v2(scaler_path: Path) -> Dict[str, Any]:
    if not scaler_path.exists():
        raise FileNotFoundError(f"Missing scaler file: {scaler_path}")
    data = json.loads(scaler_path.read_text(encoding="utf-8"))
    mean = np.array(data["mean"], dtype=np.float32)
    std = np.array(data["std"], dtype=np.float32)
    feats = list(data.get("features") or data.get("feature_cols") or [])
    return {"mean": mean, "std": std, "features": feats, "raw": data}


def apply_scaler(X2d: np.ndarray, scaler: Dict[str, Any]) -> np.ndarray:
    mean = scaler["mean"]
    std = scaler["std"]
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    return ((X2d - mean) / std).astype(np.float32)


# =========================
# Model loader (supports your checkpoint dict)
# =========================
_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}


def load_patchtst_ckpt(model_path: Path) -> Dict[str, Any]:
    """
    Returns dict:
      {
        "model": nn.Module,
        "y_mean": float,
        "y_std": float,
        "ckpt_args": dict
      }
    """
    key = str(model_path.resolve())
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    obj = torch.load(model_path, map_location="cpu")

    # Case 1: checkpoint dict from your train_v2.py
    if isinstance(obj, dict) and ("model_state" in obj):
        ckpt_args = obj.get("args", {}) or {}
        y_mean = float(obj.get("y_mean", 0.0))
        y_std = float(obj.get("y_std", 1.0)) if float(obj.get("y_std", 1.0)) != 0 else 1.0

        seq_len = int(ckpt_args.get("L", ckpt_args.get("seq_len", 60)))
        patch_len = int(ckpt_args.get("patch_len", 16))
        stride = int(ckpt_args.get("stride", 8))
        d_model = int(ckpt_args.get("d_model", 256))
        nhead = int(ckpt_args.get("nhead", 4))
        depth = int(ckpt_args.get("depth", 3))
        dim_ff = int(ckpt_args.get("dim_ff", 512))
        dropout = float(ckpt_args.get("dropout", 0.1))

        # n_features: prefer ckpt feature_cols length, else default 15
        feat_cols = obj.get("feature_cols", FEATURE_COLS_V2)
        n_features = int(len(feat_cols)) if isinstance(feat_cols, list) else len(FEATURE_COLS_V2)

        model = PatchTSTRegressor(
            seq_len=seq_len,
            n_features=n_features,
            patch_len=patch_len,
            stride=stride,
            d_model=d_model,
            nhead=nhead,
            depth=depth,
            dropout=dropout,
            dim_ff=dim_ff,
            norm_first=True,
        )
        model.load_state_dict(obj["model_state"])
        model.eval()

        pack = {"model": model, "y_mean": y_mean, "y_std": y_std, "ckpt_args": ckpt_args}
        _MODEL_CACHE[key] = pack
        return pack

    # Case 2: saved nn.Module (rare)
    if isinstance(obj, nn.Module):
        obj.eval()
        pack = {"model": obj, "y_mean": 0.0, "y_std": 1.0, "ckpt_args": {}}
        _MODEL_CACHE[key] = pack
        return pack

    # Case 3: raw state_dict only (not your current format)
    if isinstance(obj, dict) and all(isinstance(k, str) for k in obj.keys()):
        raise RuntimeError(
            f"Unsupported model format in {model_path}. "
            f"This looks like a raw state_dict; please save a checkpoint with model_state+args+y_mean+y_std, "
            f"or export TorchScript."
        )

    raise RuntimeError(
        f"Unsupported model format in {model_path}. "
        f"Expected checkpoint dict with 'model_state' (from train_v2.py)."
    )


# =========================
# Main predict API
# =========================
@torch.no_grad()
def predict_patchtst_v2(
    *,
    symbol: str,
    ohlcv_csv: Path,
    model_path: Path,
    scaler_path: Path,
    L: int = 60,
    H: int = 5,
    flat_threshold: float = 0.0,
) -> PatchTSTForecast:
    sym = symbol.upper().strip()

    df_raw = load_ohlcv_csv(ohlcv_csv)
    df_feat = add_ohlcv_features_v2(df_raw)

    if len(df_feat) < L:
        raise RuntimeError(f"[{sym}] Not enough feature rows for L={L}. Have={len(df_feat)}")

    window = df_feat.iloc[-L:].copy()
    asof_date = pd.Timestamp(window["date"].iloc[-1]).strftime("%Y-%m-%d")
    close_t = float(window["close"].iloc[-1])

    X = window[FEATURE_COLS_V2].to_numpy(dtype=np.float32)  # [L, F]

    scaler = load_scaler_v2(scaler_path)
    if scaler.get("features"):
        if list(scaler["features"]) != FEATURE_COLS_V2:
            raise RuntimeError(
                f"[{sym}] Feature mismatch between scaler and code.\n"
                f"Scaler features: {scaler['features']}\n"
                f"Code features  : {FEATURE_COLS_V2}\n"
                f"Please regenerate scaler_v2.json with build_dataset_reg_v2.py."
            )

    Xs = apply_scaler(X, scaler)
    xb = torch.from_numpy(Xs).unsqueeze(0).float()  # [1, L, F]

    pack = load_patchtst_ckpt(model_path)
    model = pack["model"]
    y_mean = float(pack["y_mean"])
    y_std = float(pack["y_std"])

    y_norm = model(xb)
    y_norm = float(y_norm.reshape(-1)[0].cpu().item())

    # IMPORTANT: denormalize target (same as train_v2.py)
    y = y_norm * y_std + y_mean

    r = float(np.exp(y) - 1.0)
    if abs(r) <= flat_threshold:
        signal = "FLAT"
    else:
        signal = "UP" if r > 0 else "DOWN"

    return PatchTSTForecast(
        symbol=sym,
        asof_date=asof_date,
        horizon=int(H),
        pred_log_return=float(y),
        pred_return=float(r),
        signal=signal,
        model_path=str(model_path),
        scaler_path=str(scaler_path),
        close_t=close_t,
    )