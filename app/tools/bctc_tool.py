# -*- coding: utf-8 -*-
"""
app/tools/bctc_tool.py

Auto behavior when year/period not provided:
- First try pick latest cached valid period (skip future years, skip empty folders).
- If no cache at all: choose default period based on current date:
    * default_year = today.year - 1
    * default_period = "FY"
  Example: today 2026-02-07 -> pick 2025 FY

NO_DATA fallback (as requested):
- FY -> 9M -> H1 -> previous year FY
- 9M -> H1 -> previous year FY
- H1 -> previous year FY
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, date
from typing import Any, Dict, Optional, Tuple, List

from app.sources.bctc.vietstock_finance_exporter import export_one, ExportConfig
import app.services.report as report_mod


# ----------------------------
# Basic helpers
# ----------------------------
def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _write_json(path: str, obj: Dict[str, Any]) -> None:
    _ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _mtime(path: str) -> Optional[float]:
    try:
        return os.path.getmtime(path)
    except Exception:
        return None


def _exists_all(*paths: str) -> bool:
    return all(os.path.exists(p) for p in paths)


def _default_data_dir() -> str:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(project_root, "data", "bctc")


def _default_state_path() -> str:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.getenv("VIETSTOCK_STATE_PATH", os.path.join(project_root, "vietstock_state.json"))


def _normalize_symbol(symbol: str) -> str:
    return (symbol or "").strip().upper()


def _normalize_period(period: str) -> str:
    p = (period or "").strip().upper()
    allowed = {"FY", "H1", "9M"}
    if p not in allowed:
        raise ValueError(f"period must be one of {sorted(list(allowed))}, got={period}")
    return p


# ----------------------------
# Auto-pick latest cached (safe)
# ----------------------------
_PERIOD_RANK = {"H1": 1, "9M": 2, "FY": 3}


def _parse_year_period_dirname(name: str) -> Optional[Tuple[int, str]]:
    m = re.match(r"^(\d{4})_(H1|9M|FY)$", (name or "").strip().upper())
    if not m:
        return None
    return int(m.group(1)), m.group(2)


def _has_valid_marker(base_dir: str) -> bool:
    manifest = os.path.join(base_dir, "manifest.json")
    summary = os.path.join(base_dir, "_report", "summary.json")
    return os.path.exists(manifest) or os.path.exists(summary)


def _pick_latest_cached(symbol: str, data_dir: str) -> Optional[Tuple[int, str]]:
    sym = _normalize_symbol(symbol)
    sym_dir = os.path.join(data_dir, sym)
    if not os.path.isdir(sym_dir):
        return None

    current_year = date.today().year
    best_key = None
    best = None

    for name in os.listdir(sym_dir):
        p = os.path.join(sym_dir, name)
        if not os.path.isdir(p):
            continue

        yp = _parse_year_period_dirname(name)
        if not yp:
            continue

        y, per = yp

        # skip future years
        if y > current_year:
            continue

        # skip empty folders
        if not _has_valid_marker(p):
            continue

        key = (y, _PERIOD_RANK.get(per, 0))
        if best_key is None or key > best_key:
            best_key = key
            best = (y, per)

    return best


# ----------------------------
# NO_DATA fallback policy
# ----------------------------
def _fallback_candidates(y: int, per: str) -> List[Tuple[int, str]]:
    per = per.upper()
    out: List[Tuple[int, str]] = []
    if per == "FY":
        out.append((y, "9M"))
        out.append((y, "H1"))
        out.append((y - 1, "FY"))
    elif per == "9M":
        out.append((y, "H1"))
        out.append((y - 1, "FY"))
    elif per == "H1":
        out.append((y - 1, "FY"))
    return out


def _manifest_status(data_dir: str, sym: str, y: int, per: str) -> Tuple[str, str]:
    base_dir = os.path.join(data_dir, sym, f"{y}_{per}")
    manifest_path = os.path.join(base_dir, "manifest.json")
    mf = _read_json(manifest_path)
    if not mf:
        return "missing", manifest_path
    st = (mf.get("status") or "").strip().lower()
    if st == "ok":
        return "ok", manifest_path
    if st == "no_data":
        return "no_data", manifest_path
    return "missing", manifest_path


def _default_period_by_today() -> Tuple[int, str]:
    """
    ✅ Your requirement:
    - today 07/02/2026 -> pick FY 2025
    => default = (today.year - 1, "FY")
    """
    today = date.today()
    return today.year - 1, "FY"


# ----------------------------
# Public API
# ----------------------------
@dataclass
class EnsureBCTCResult:
    used_cache: bool
    base_dir: str
    report_md: Optional[str]
    summary_json: Optional[str]
    manifest_path: str
    trace: Dict[str, Any]


def ensure_bctc(
    symbol: str,
    year: Optional[int] = None,
    period: Optional[str] = None,
    *,
    data_dir: Optional[str] = None,
    state_path: Optional[str] = None,
    headless: bool = True,
    slow_mo: int = 80,
    min_wait_ms: int = 1500,
    skip_lctt_q234: bool = True,
    report_mode: str = "auto",
    force_refresh: bool = False,
    log_fn=print,
    _fallback_guard: int = 0,
) -> EnsureBCTCResult:
    data_dir = data_dir or _default_data_dir()

    # ✅ if missing args: try cached latest else default FY previous year
    if year is None or period is None:
        sym = _normalize_symbol(symbol)
        picked = _pick_latest_cached(sym, data_dir)

        if picked:
            y, per = picked
            trace_pick = {
                "symbol": sym,
                "year": year,
                "period": period,
                "picked_latest": {"value": picked},
                "data_dir": data_dir,
                "force_refresh": force_refresh,
                "auto_policy": "pick_latest_cached",
            }
            res = ensure_bctc(
                symbol=sym,
                year=y,
                period=per,
                data_dir=data_dir,
                state_path=state_path,
                headless=headless,
                slow_mo=slow_mo,
                min_wait_ms=min_wait_ms,
                skip_lctt_q234=skip_lctt_q234,
                report_mode=report_mode,
                force_refresh=force_refresh,
                log_fn=log_fn,
                _fallback_guard=_fallback_guard,
            )
            res.trace.setdefault("auto_pick", trace_pick)
            return res

        # ✅ no cache -> default by today: FY of previous year
        dy, dper = _default_period_by_today()
        trace_pick = {
            "symbol": sym,
            "year": year,
            "period": period,
            "picked_latest": None,
            "data_dir": data_dir,
            "force_refresh": force_refresh,
            "auto_policy": "default_by_today",
            "default": {"year": dy, "period": dper},
        }

        res = ensure_bctc(
            symbol=sym,
            year=dy,
            period=dper,
            data_dir=data_dir,
            state_path=state_path,
            headless=headless,
            slow_mo=slow_mo,
            min_wait_ms=min_wait_ms,
            skip_lctt_q234=skip_lctt_q234,
            report_mode=report_mode,
            force_refresh=force_refresh,
            log_fn=log_fn,
            _fallback_guard=_fallback_guard,
        )
        res.trace.setdefault("auto_pick", trace_pick)
        return res

    # ----------------------------
    # Original flow
    # ----------------------------
    sym = _normalize_symbol(symbol)
    per = _normalize_period(period)
    y = int(year)
    state_path = state_path or _default_state_path()

    base_dir = os.path.join(data_dir, sym, f"{y}_{per}")
    _ensure_dir(base_dir)

    bcdkt_csv = os.path.join(base_dir, f"{sym}_{y}_{per}_BCDKT.csv")
    kqkd_csv = os.path.join(base_dir, f"{sym}_{y}_{per}_KQKD.csv")
    lctt_csv = os.path.join(base_dir, f"{sym}_{y}_{per}_LCTT.csv")

    report_dir = os.path.join(base_dir, "_report")
    report_md = os.path.join(report_dir, "report.md")
    summary_json = os.path.join(report_dir, "summary.json")

    manifest_path = os.path.join(base_dir, "manifest.json")
    manifest = _read_json(manifest_path) or {}

    trace: Dict[str, Any] = {
        "symbol": sym,
        "year": y,
        "period": per,
        "base_dir": base_dir,
        "state_path": state_path,
        "force_refresh": force_refresh,
        "paths": {
            "bcdkt_csv": bcdkt_csv,
            "kqkd_csv": kqkd_csv,
            "lctt_csv": lctt_csv,
            "report_md": report_md,
            "summary_json": summary_json,
            "manifest": manifest_path,
        },
    }

    # ✅ NO_DATA cache hit -> fallback chain
    if manifest.get("status") == "no_data" and not force_refresh:
        log_fn(f"[BCTC] cache hit (NO_DATA): {sym} {y} {per}")

        if _fallback_guard >= 6:
            trace["used_cache"] = True
            trace["no_data"] = True
            trace["no_data_manifest"] = manifest
            trace["fallback_chain"] = {"stopped": True, "reason": "guard_limit"}
            return EnsureBCTCResult(True, base_dir, None, None, manifest_path, trace)

        tried = [(y, per)]
        for (yy, pp) in _fallback_candidates(y, per):
            tried.append((yy, pp))
            st, _ = _manifest_status(data_dir, sym, yy, pp)
            if st == "no_data":
                continue

            res = ensure_bctc(
                symbol=sym,
                year=yy,
                period=pp,
                data_dir=data_dir,
                state_path=state_path,
                headless=headless,
                slow_mo=slow_mo,
                min_wait_ms=min_wait_ms,
                skip_lctt_q234=skip_lctt_q234,
                report_mode=report_mode,
                force_refresh=False,
                log_fn=log_fn,
                _fallback_guard=_fallback_guard + 1,
            )
            res.trace.setdefault("fallback_chain", {"from": (y, per), "tried": tried, "picked": (yy, pp)})
            return res

        trace["used_cache"] = True
        trace["no_data"] = True
        trace["no_data_manifest"] = manifest
        trace["fallback_chain"] = {"from": (y, per), "tried": tried, "picked": None}
        return EnsureBCTCResult(True, base_dir, None, None, manifest_path, trace)

    # Normal cache hit
    cache_ok = _exists_all(report_md, summary_json, bcdkt_csv, kqkd_csv, lctt_csv)
    used_cache = (cache_ok and not force_refresh)
    trace["cache_ok"] = cache_ok
    trace["used_cache"] = used_cache

    if used_cache:
        log_fn(f"[BCTC] cache hit: {sym} {y} {per}")
        trace["mtime"] = {
            "bcdkt_csv": _mtime(bcdkt_csv),
            "kqkd_csv": _mtime(kqkd_csv),
            "lctt_csv": _mtime(lctt_csv),
            "report_md": _mtime(report_md),
            "summary_json": _mtime(summary_json),
            "manifest": _mtime(manifest_path),
        }
        return EnsureBCTCResult(True, base_dir, report_md, summary_json, manifest_path, trace)

    # Cache miss -> crawl
    log_fn(f"[BCTC] cache miss -> crawl {sym} {y} {per}")

    if not os.path.exists(state_path):
        raise FileNotFoundError(
            f"Missing VIETSTOCK_STATE_PATH: {state_path}\n"
            "Please login Vietstock and export storage_state into this file."
        )

    cfg = ExportConfig(
        state_path=state_path,
        out_dir=data_dir,
        headless=bool(headless),
        slow_mo=int(slow_mo),
        min_wait_ms=int(min_wait_ms),
        skip_lctt_q234=bool(skip_lctt_q234),
        generate_report=False,
        report_mode=str(report_mode),
        report_out_subdir="_report",
    )

    export_one(
        symbol=sym,
        year=y,
        period=per,
        tabs=("BCDKT", "KQKD", "LCTT"),
        cfg=cfg,
        log_fn=log_fn,
    )

    bcdkt_ok = os.path.exists(bcdkt_csv)
    kqkd_ok = os.path.exists(kqkd_csv)
    lctt_ok = os.path.exists(lctt_csv)

    if not (bcdkt_ok and kqkd_ok and lctt_ok):
        missing = {"BCDKT": bcdkt_ok, "KQKD": kqkd_ok, "LCTT": lctt_ok}
        log_fn(f"[BCTC] NO_DATA: {sym} {y} {per} -> saved={missing}")

        no_data_manifest = {
            "doc_type": "bctc_bundle",
            "symbol": sym,
            "year": y,
            "period": per,
            "base_dir": base_dir,
            "generated_at": _now_iso(),
            "status": "no_data",
            "saved_flags": missing,
            "source": {"provider": "vietstock", "state_path": state_path},
        }
        _write_json(manifest_path, no_data_manifest)

        trace["no_data"] = True
        trace["saved_flags"] = missing
        trace["used_cache"] = False

        # After crawl NO_DATA -> fallback chain (once)
        if _fallback_guard < 6 and not force_refresh:
            for (yy, pp) in _fallback_candidates(y, per):
                res = ensure_bctc(
                    symbol=sym,
                    year=yy,
                    period=pp,
                    data_dir=data_dir,
                    state_path=state_path,
                    headless=headless,
                    slow_mo=slow_mo,
                    min_wait_ms=min_wait_ms,
                    skip_lctt_q234=skip_lctt_q234,
                    report_mode=report_mode,
                    force_refresh=False,
                    log_fn=log_fn,
                    _fallback_guard=_fallback_guard + 1,
                )
                res.trace.setdefault("fallback_chain", {"from": (y, per), "picked": (yy, pp)})
                return res

        return EnsureBCTCResult(False, base_dir, None, None, manifest_path, trace)

    # Generate report
    _ensure_dir(report_dir)

    if hasattr(report_mod, "generate_report_from_export_dir"):
        report_mod.generate_report_from_export_dir(
            export_dir=base_dir,
            symbol=sym,
            year=y,
            period=per,
            mode=report_mode,
            outdir=report_dir,
        )
    elif hasattr(report_mod, "build_report"):
        data, md = report_mod.build_report(bcdkt_csv, kqkd_csv, lctt_csv, report_mode)
        with open(report_md, "w", encoding="utf-8") as f:
            f.write(md)
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    else:
        raise RuntimeError("report.py must provide generate_report_from_export_dir or build_report().")

    if not _exists_all(report_md, summary_json):
        raise RuntimeError("Report generation failed: missing report.md or summary.json after running report.py")

    manifest_out = {
        "doc_type": "bctc_bundle",
        "symbol": sym,
        "year": y,
        "period": per,
        "base_dir": base_dir,
        "generated_at": _now_iso(),
        "status": "ok",
        "files": {
            "bcdkt_csv": os.path.basename(bcdkt_csv),
            "kqkd_csv": os.path.basename(kqkd_csv),
            "lctt_csv": os.path.basename(lctt_csv),
            "report_md": os.path.join("_report", "report.md"),
            "summary_json": os.path.join("_report", "summary.json"),
        },
        "mtime": {
            "bcdkt_csv": _mtime(bcdkt_csv),
            "kqkd_csv": _mtime(kqkd_csv),
            "lctt_csv": _mtime(lctt_csv),
            "report_md": _mtime(report_md),
            "summary_json": _mtime(summary_json),
        },
        "source": {"provider": "vietstock", "state_path": state_path},
    }
    _write_json(manifest_path, manifest_out)

    trace["mtime"] = manifest_out["mtime"]
    trace["used_cache"] = False
    trace["no_data"] = False

    log_fn(f"[BCTC] done: {sym} {y} {per}")
    log_fn(f"  - summary: {summary_json}")
    log_fn(f"  - report : {report_md}")
    log_fn(f"  - manifest: {manifest_path}")

    return EnsureBCTCResult(False, base_dir, report_md, summary_json, manifest_path, trace)
