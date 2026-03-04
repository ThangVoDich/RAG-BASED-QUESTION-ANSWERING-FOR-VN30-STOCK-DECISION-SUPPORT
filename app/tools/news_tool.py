# app/tools/news_tool.py
from __future__ import annotations

import os, json, shutil
from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional, List, Dict, Any

from app.sources.news.sources_cafef import crawl_news_all_sources
from app.sources.news.sources_vnexpress_market import crawl_vnexpress_market, save_vnexpress_market_jsonl
from app.services.news_fullschema import predict_and_export_fullschema


@dataclass
class NewsEnsureResult:
    symbol: str
    used_cache: bool
    raw_path: str
    fullschema_path: Optional[str]
    trace: Dict[str, Any]  # ✅ add trace for debugging/stock_overview_service


def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _read_json(p: str) -> dict:
    if not os.path.exists(p):
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(p: str, obj: dict):
    _ensure_dir(os.path.dirname(p))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _same_sources(a: List[str], b: List[str]) -> bool:
    return set([x.lower() for x in a]) == set([x.lower() for x in b])


def ensure_news(
    symbol: str,
    data_dir: str = "data/news",
    model_dir: str = "models/phobert_sentiment_v1",
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    sources: Optional[List[str]] = None,
    fetch_content: bool = True,
    max_pages: int = 10,
    headless: bool = True,
    force: bool = False,
    need_fullschema: bool = True,
    log_fn=print,
) -> NewsEnsureResult:
    sym = symbol.upper()
    sources_norm = [s.lower() for s in (sources or (["vnexpress"] if sym == "MARKET" else ["vietstock", "cafef"]))]

    base = os.path.join(data_dir, sym)
    raw_dir = os.path.join(base, "raw")
    proc_dir = os.path.join(base, "processed")
    manifest_path = os.path.join(base, "manifest.json")

    raw_all = os.path.join(raw_dir, "all_sources.jsonl")
    fullschema = os.path.join(proc_dir, "news_fullschema.jsonl")

    _ensure_dir(raw_dir)
    _ensure_dir(proc_dir)

    mf = _read_json(manifest_path)
    cache_ok = (
        (not force)
        and os.path.exists(raw_all)
        and _same_sources(mf.get("sources", []), sources_norm)
        and mf.get("start_date", None) == (start_date.isoformat() if start_date else None)
        and mf.get("end_date", None) == (end_date.isoformat() if end_date else None)
        # ✅ important: nếu user muốn content=True, cache chỉ OK khi manifest cũng True
        and (mf.get("fetch_content", None) == fetch_content or (fetch_content is False and mf.get("fetch_content", None) is True))
    )

    used_cache = False

    if cache_ok:
        used_cache = True
        log_fn(f"[NEWS] cache hit: {sym}")
    else:
        log_fn(f"[NEWS] cache miss -> crawl {sym} sources={sources_norm}")

        if sym == "MARKET":
            recs = crawl_vnexpress_market(
                max_pages=max_pages,
                fetch_content=fetch_content,
                start_date=start_date,
                end_date=end_date,
                log_fn=log_fn,
            )
            save_vnexpress_market_jsonl(raw_dir, recs)

            with open(raw_all, "w", encoding="utf-8", newline="\n") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        else:
            tmp_out = os.path.join(data_dir, "_tmp_raw")
            crawl_news_all_sources(
                symbol=sym,
                outdir=tmp_out,
                max_pages=max_pages,
                fetch_content_flag=fetch_content,
                start_date=start_date,
                end_date=end_date,
                sources=sources_norm,
                headless=headless,
                log_fn=log_fn,
            )

            tmp_sym = os.path.join(tmp_out, sym)
            for fn in ["all_sources.jsonl", "vietstock_all.jsonl", "cafef_all.jsonl", "vietstock_only.jsonl"]:
                src = os.path.join(tmp_sym, fn)
                if os.path.exists(src):
                    shutil.copyfile(src, os.path.join(raw_dir, fn))

        _write_json(manifest_path, {
            "symbol": sym,
            "sources": sources_norm,
            "fetch_content": fetch_content,
            "start_date": start_date.isoformat() if start_date else None,
            "end_date": end_date.isoformat() if end_date else None,
            "max_pages": max_pages,
            "updated_at": datetime.now().isoformat(),
        })

    out_full = None
    if need_fullschema:
        if os.path.exists(fullschema) and os.path.exists(raw_all) and os.path.getmtime(fullschema) >= os.path.getmtime(raw_all):
            log_fn(f"[NEWS] fullschema cache hit: {fullschema}")
            out_full = fullschema
        else:
            log_fn("[NEWS] build fullschema (PhoBERT)...")
            out_full = predict_and_export_fullschema(
                symbol=sym,
                in_path=raw_all,
                out_path=fullschema,
                model_dir=model_dir,
                log_fn=log_fn,
            )

    # ✅ trace (không ảnh hưởng logic chính)
    trace: Dict[str, Any] = {
        "symbol": sym,
        "used_cache": used_cache,
        "cache_ok": cache_ok,
        "force": force,
        "need_fullschema": need_fullschema,
        "fetch_content": fetch_content,
        "sources": sources_norm,
        "start_date": start_date.isoformat() if start_date else None,
        "end_date": end_date.isoformat() if end_date else None,
        "max_pages": max_pages,
        "paths": {
            "base": base,
            "raw_dir": raw_dir,
            "proc_dir": proc_dir,
            "manifest": manifest_path,
            "raw_all": raw_all,
            "fullschema": fullschema,
        },
        "manifest": mf,  # snapshot manifest cũ (nếu có)
    }

    return NewsEnsureResult(
        symbol=sym,
        used_cache=used_cache,
        raw_path=raw_all,
        fullschema_path=out_full,
        trace=trace,
    )
