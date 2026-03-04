# app/tools/price_tool.py
from __future__ import annotations

import json
from logging import root
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# NOTE: predict_patchtst_v2 should exist in your codebase (kept as-is)
from app.services.patchtst_v2_infer import predict_patchtst_v2  # type: ignore


@dataclass
class PriceEnsureResult:
    used_cache: bool
    report_path: Optional[str]
    symbol: str
    start_date: str
    end_date: str
    trace: Dict[str, Any]


def _norm(s: Any) -> str:
    return str(s or "").strip()


def _parse_iso_date(s: str) -> date:
    return datetime.strptime(_norm(s), "%Y-%m-%d").date()


def _today() -> date:
    return date.today()


def _default_range_last_30d() -> Tuple[date, date]:
    today = _today()
    return today - timedelta(days=30), today


def _safe_tag(tag: str) -> str:
    return tag.replace(":", "-").replace("/", "-").replace("\\", "-").replace(" ", "_")


def _report_filename(symbol: str, start_d: date, end_d: date, H: int) -> str:
    # ✅ include horizon in filename to avoid cache collision across different H
    tag = f"H{int(H)}_RANGE_{start_d.isoformat()}_{end_d.isoformat()}"
    return f"{symbol.upper()}_{_safe_tag(tag)}.json"


def _ddmmyyyy(d: date) -> str:
    return d.strftime("%d-%m-%Y")


_FILENAME_RE = re.compile(
    r"^(?P<sym>[A-Z]{3,5})_H(?P<H>\d+)_RANGE_(?P<sd>\d{4}-\d{2}-\d{2})_(?P<ed>\d{4}-\d{2}-\d{2})\.json$"
)


def _parse_range_from_filename(p: Path) -> Optional[Tuple[str, int, date, date]]:
    m = _FILENAME_RE.match(p.name)
    if not m:
        return None
    try:
        sym = m.group("sym").upper()
        H = int(m.group("H"))
        sd = _parse_iso_date(m.group("sd"))
        ed = _parse_iso_date(m.group("ed"))
        return sym, H, sd, ed
    except Exception:
        return None


def _find_best_cached_report(out_dir: Path, symbol: str, sd: date, ed: date, H: int) -> Optional[Path]:
    """
    tolerant cache:
      - same start date
      - same H
      - end date within [ed-2d, ed]
    """
    sym = symbol.upper()
    cands = []
    for p in out_dir.glob(f"{sym}_H{int(H)}_RANGE_*.json"):
        parsed = _parse_range_from_filename(p)
        if not parsed:
            continue
        psym, pH, psd, ped = parsed
        if psym != sym:
            continue
        if pH != int(H):
            continue
        if psd != sd:
            continue
        if ped <= ed and ped >= (ed - timedelta(days=2)):
            cands.append(p)
    if not cands:
        return None
    cands.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return cands[0]


def read_price_report(report_path: str) -> Dict[str, Any]:
    p = Path(report_path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        try:
            return json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            return {}


def _extract_period_from_report(rep: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    if not isinstance(rep, dict):
        return None, None, None
    sym = rep.get("symbol")
    period = rep.get("period") if isinstance(rep.get("period"), dict) else {}
    start = period.get("start")
    end = period.get("end")
    return _norm(sym) or None, _norm(start) or None, _norm(end) or None


def _canonicalize_report_copy(src: Path, out_dir: Path, symbol: str, start_iso: str, end_iso: str, H: int) -> Path:
    try:
        sd = _parse_iso_date(start_iso)
        ed = _parse_iso_date(end_iso)
    except Exception:
        return src
    want = out_dir / _report_filename(symbol, sd, ed, H=H)
    if want.exists():
        return want
    try:
        shutil.copy2(str(src), str(want))
        return want
    except Exception:
        return src


def ensure_price_report(
    *,
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    reports_dir: str = "data/price/reports/price_json",
    # --- OHLCV cache ---
    ohlcv_dir: str = "data/price/ohlcv/raw",
    fetch_start_default: str = "2019-01-01",
    # --- PatchTST V2 (per-symbol) ---
    patchtst_models_dir: str = "models/PatchTST_V2",
    dataset_reg_v2_dir: str = "data/price/ohlcv/dataset_reg_v2",
    L: int = 60,
    H: int = 5,
    flat_threshold: float = 0.0,
    # runtime
    force: bool = False,
    python_exe: Optional[str] = None,
    project_root: str = ".",
    report_script_path: str = "app/sources/price/generate_ohlcv_report.py",
    log_fn=print,
) -> PriceEnsureResult:
    """
    Cache-aware:
      - cache hit: return existing report
      - cache miss: update OHLCV -> PatchTST_V2 predict -> generate report json
    """
    sym = _norm(symbol).upper()
    if not sym:
        raise ValueError("symbol is required")

    if start_date and end_date:
        sd = _parse_iso_date(start_date)
        ed = _parse_iso_date(end_date)
    else:
        sd, ed = _default_range_last_30d()

    if sd > ed:
        sd, ed = ed, sd

    today = _today()
    clamped_future = False
    if ed > today:
        clamped_future = True
        ed = today
        if sd > ed:
            sd = ed

    root = Path(project_root).resolve()
    py = python_exe or sys.executable

    out_dir = (root / reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    want_report = out_dir / _report_filename(sym, sd, ed, H=int(H))

    # --------------------
    # Cache hit
    # --------------------
    if not force:
        if want_report.exists():
            log_fn(f"[PRICE] cache hit: {sym} H={H} ({sd} → {ed}) [exact]")
            rep = read_price_report(str(want_report))
            _, rstart, rend = _extract_period_from_report(rep)
            canon_sd = rstart or sd.isoformat()
            canon_ed = rend or ed.isoformat()
            return PriceEnsureResult(
                used_cache=True,
                report_path=str(want_report),
                symbol=sym,
                start_date=canon_sd,
                end_date=canon_ed,
                trace={
                    "used_cache": True,
                    "cache_mode": "exact",
                    "symbol": sym,
                    "L": int(L),
                    "H": int(H),
                    "start_date": canon_sd,
                    "end_date": canon_ed,
                    "report_path": str(want_report),
                    "clamped_future": clamped_future,
                },
            )

        near = _find_best_cached_report(out_dir, sym, sd, ed, H=int(H))
        if near is not None:
            log_fn(f"[PRICE] cache hit: {sym} H={H} ({sd} → {ed}) [tolerant: {near.name}]")
            rep = read_price_report(str(near))
            _, rstart, rend = _extract_period_from_report(rep)
            canon_sd = rstart or sd.isoformat()
            canon_ed = rend or ed.isoformat()
            return PriceEnsureResult(
                used_cache=True,
                report_path=str(near),
                symbol=sym,
                start_date=canon_sd,
                end_date=canon_ed,
                trace={
                    "used_cache": True,
                    "cache_mode": "tolerant",
                    "symbol": sym,
                    "L": int(L),
                    "H": int(H),
                    "start_date": canon_sd,
                    "end_date": canon_ed,
                    "report_path": str(near),
                    "clamped_future": clamped_future,
                },
            )

    # --------------------
    # Cache miss -> PatchTST V2 inference
    # --------------------
    log_fn(f"[PRICE] cache miss -> PatchTST_V2 infer: {sym} L={L} H={H} ({sd} → {ed})")

    # 1) Ensure OHLCV up-to-date
    try:
        from app.sources.price.OHLCV_data import update_one_symbol  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Cannot import update_one_symbol from app.sources.price.OHLCV_data. "
            "Make sure these exist: app/__init__.py, app/sources/__init__.py, app/sources/price/__init__.py, "
            "and app/sources/price/OHLCV_data.py. "
            f"Original error: {e}"
        )

    ohlcv_dir_abs = root / ohlcv_dir
    ohlcv_dir_abs.mkdir(parents=True, exist_ok=True)
    out_csv = ohlcv_dir_abs / f"{sym}.csv"

    update_one_symbol(
        symbol=sym,
        out_csv=out_csv,
        start=fetch_start_default,
        end=today.isoformat(),
        sleep=0.4,
    )

    # 2) Resolve model + scaler paths
    model_path = root / patchtst_models_dir / sym / f"patchtst_reg_L{L}_H{H}_v2.pt"
    if not model_path.exists():
        raise FileNotFoundError(
            f"[{sym}] PatchTST_V2 model not found: {model_path}\n"
            f"Expected: {patchtst_models_dir}/{sym}/patchtst_reg_L{L}_H{H}_v2.pt"
        )

    scaler_path_1 = root / patchtst_models_dir / sym / "scaler_v2.json"
    scaler_path_2 = root / dataset_reg_v2_dir / sym / "scaler_v2.json"
    scaler_path = scaler_path_1 if scaler_path_1.exists() else scaler_path_2

    if not scaler_path.exists():
        build_script = root / "app" / "sources" / "price" / "build_dataset_reg_v2.py"
        if build_script.exists():
            cmd = [py, str(build_script), "--symbol", sym]
            log_fn("[PRICE] missing scaler -> auto build dataset_reg_v2: " + " ".join(cmd))
            p2 = subprocess.run(
                cmd,
                cwd=str(root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
            )
            if p2.returncode != 0:
                log_fn("[PRICE] build_dataset_reg_v2 failed\nSTDOUT:\n" + p2.stdout + "\nSTDERR:\n" + p2.stderr)

        scaler_path = scaler_path_1 if scaler_path_1.exists() else scaler_path_2

    if not scaler_path.exists():
        raise FileNotFoundError(
            f"[{sym}] Missing scaler_v2.json. Tried: {scaler_path_1} and {scaler_path_2}"
        )

    # 3) Predict PatchTST
    fc = predict_patchtst_v2(
        symbol=sym,
        ohlcv_csv=out_csv,
        model_path=model_path,
        scaler_path=scaler_path,
        L=L,
        H=H,
        flat_threshold=flat_threshold,
    )

    # 4) Write forecast sidecar json for report generator
    cache_dir = root / "data" / "price" / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    forecast_sidecar = cache_dir / f"{sym}_patchtst_forecast_H{int(H)}.json"
    forecast_sidecar.write_text(
        json.dumps(
            {
                "symbol": fc.symbol,
                "asof_date": fc.asof_date,
                "horizon": fc.horizon,
                "pred_log_return": fc.pred_log_return,
                "pred_return": fc.pred_return,  # ratio (0.01 = +1%)
                "signal": fc.signal,
                "close_t": fc.close_t,
                "model_path": fc.model_path,
                "scaler_path": fc.scaler_path,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 5) Generate report JSON
    report_script = root / report_script_path
    if not report_script.exists():
        alt = root / "app" / "sources" / "price" / "generate_ohlcv_report.py"
        if alt.exists():
            report_script = alt
        else:
            raise FileNotFoundError(f"Report script not found: {report_script} (and fallback {alt})")

    cmd = [
        py,
        str(report_script),
        "--data_dir",
        str(ohlcv_dir_abs),
        "--out_dir",
        str(out_dir),
        "--symbol",
        sym,
        "--start_date",
        _ddmmyyyy(sd),
        "--end_date",
        _ddmmyyyy(ed),
        "--auto_fetch_missing",
        "0",
        "--title",
        f"Báo cáo giá - {sym} (H={H}, RANGE_{sd.isoformat()}_{ed.isoformat()})",
        "--preds_csv",
        "",
        "--patchtst_forecast_json",
        str(forecast_sidecar),
    ]

    log_fn("[PRICE] run report: " + " ".join(cmd))

    p = subprocess.run(
        cmd,
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    if p.returncode != 0:
        raise RuntimeError(f"[PRICE] report gen failed\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")

    # After report gen: locate report (exact or tolerant)
    report_path: Optional[Path] = None
    if want_report.exists():
        report_path = want_report
    else:
        report_path = _find_best_cached_report(out_dir, sym, sd, ed, H=int(H))
        if report_path is None:
            cands = sorted(out_dir.glob(f"{sym}_H{int(H)}_RANGE_*.json"), key=lambda x: x.stat().st_mtime, reverse=True)
            report_path = cands[0] if cands else None

    if report_path is None or (not report_path.exists()):
        raise RuntimeError("[PRICE] report generated but report file not found")

    rep = read_price_report(str(report_path))
    _, rstart, rend = _extract_period_from_report(rep)
    canon_sd = rstart or sd.isoformat()
    canon_ed = rend or ed.isoformat()

    # Ensure canonical naming (copy) if needed
    report_path2 = _canonicalize_report_copy(report_path, out_dir, sym, canon_sd, canon_ed, H=int(H))

    return PriceEnsureResult(
        used_cache=False,
        report_path=str(report_path2),
        symbol=sym,
        start_date=canon_sd,
        end_date=canon_ed,
        trace={
            "used_cache": False,
            "cache_mode": "miss",
            "symbol": sym,
            "L": int(L),
            "H": int(H),
            "start_date": canon_sd,
            "end_date": canon_ed,
            "report_path": str(report_path2),
            "forecast_sidecar": str(forecast_sidecar),
            "model_path": str(model_path),
            "scaler_path": str(scaler_path),
            "clamped_future": clamped_future,
        },
    )