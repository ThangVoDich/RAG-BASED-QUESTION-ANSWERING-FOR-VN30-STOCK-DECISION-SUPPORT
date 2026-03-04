# app_news_sources_cafef_playwright.py
# CafeF crawler using Playwright click (#aNext) because pagination is JS (LoadNext) / UpdatePanel.
# This avoids reverse-engineering ASP.NET async postbacks.
#
# Sources: Vietstock + CafeF (VnExpress removed)
#
# Output per line (compatible with done.py):
#   {"symbol","date","published_time","title","url","content","author","source"}
#
# Files created per symbol:
#   - vietstock_all.jsonl    (TOTAL: Vietstock + CafeF)  <-- keep name for old pipeline
#   - all_sources.jsonl      (alias for scripts expecting this name)
#   - vietstock_only.jsonl   (only Vietstock)
#   - cafef_all.jsonl        (only CafeF)

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, date, timezone, timedelta
from typing import Optional, List, Dict, Any

import requests

try:
    from bs4 import BeautifulSoup  # type: ignore
except Exception:
    BeautifulSoup = None

from playwright.sync_api import sync_playwright  # pip install playwright; playwright install chromium

from app.sources.news.sources_vietstock import crawl_vietstock_all

TZ_VN = timezone(timedelta(hours=7))

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

HEADERS = {
    "User-Agent": UA,
    "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8",
}

_CAFEF_BASE = "https://cafef.vn"
_CAFEF_START_URL = "https://cafef.vn/du-lieu/tin-doanh-nghiep/{sym}/Event.chn"

def _norm(s: str) -> str:
    return " ".join(str(s or "").strip().split())

def _abs_url(base: str, href: str) -> str:
    if not href:
        return ""
    href = href.strip()
    if href.startswith("http://") or href.startswith("https://"):
        return href
    if href.startswith("//"):
        return "https:" + href
    if href.startswith("/"):
        return base.rstrip("/") + href
    return base.rstrip("/") + "/" + href

def _append_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    if not records:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as fb:
            fb.seek(-1, os.SEEK_END)
            if fb.read(1) != b"\n":
                with open(path, "a", encoding="utf-8") as fa:
                    fa.write("\n")
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

def _write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

def _ensure_source_field(jsonl_path: str, source_name: str) -> None:
    if not os.path.exists(jsonl_path):
        return
    out_lines = []
    changed = False
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if not obj.get("source"):
                obj["source"] = source_name
                changed = True
            out_lines.append(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
    if changed:
        with open(jsonl_path, "w", encoding="utf-8", newline="\n") as f:
            for ln in out_lines:
                f.write(ln + "\n")

def _in_date_range(d: Optional[date], start: Optional[date], end: Optional[date]) -> bool:
    if d is None:
        return True
    if start and d < start:
        return False
    if end and d > end:
        return False
    return True

_date_time_re = re.compile(r"(\d{2}/\d{2}/\d{4})\s+(\d{2}:\d{2})")

def _parse_cafef_list(html: str) -> List[Dict[str, Any]]:
    """Parse list page html -> items {date,time,title,url}."""
    items: List[Dict[str, Any]] = []

    if BeautifulSoup is None:
        # regex fallback
        for m in re.finditer(
            r"(\d{2}/\d{2}/\d{4})\s+(\d{2}:\d{2}).{0,600}href=\"([^\"]+)\"[^>]*>([^<]+)</a>",
            html,
            flags=re.I | re.S,
        ):
            d, t, href, title = m.group(1), m.group(2), m.group(3), _norm(m.group(4))
            if not title or len(title) < 8:
                continue
            items.append({"date": d, "time": t, "url": _abs_url(_CAFEF_BASE, href), "title": title})
        # dedup
        seen = set()
        out = []
        for it in items:
            if it["url"] in seen:
                continue
            seen.add(it["url"])
            out.append(it)
        return out

    soup = BeautifulSoup(html, "html.parser")
    for a in soup.find_all("a", href=True):
        title = _norm(a.get_text(" ", strip=True))
        if not title or len(title) < 8:
            continue
        href = a["href"]
        if "cafef.vn" not in href and not href.startswith("/"):
            continue

        parent_text = _norm(a.parent.get_text(" ", strip=True)) if a.parent else ""
        m = _date_time_re.search(parent_text)
        if not m:
            continue
        d, t = m.group(1), m.group(2)
        items.append({"date": d, "time": t, "url": _abs_url(_CAFEF_BASE, href), "title": title})

    seen = set()
    out = []
    for it in items:
        if it["url"] in seen:
            continue
        seen.add(it["url"])
        out.append(it)
    return out

def _extract_cafef_article_text(html: str) -> str:
    if BeautifulSoup is None:
        txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.I | re.S)
        txt = re.sub(r"<[^>]+>", " ", txt)
        return _norm(txt)

    soup = BeautifulSoup(html, "html.parser")
    selectors = [
        ("div", {"class": re.compile(r"(detail-content|content_detail|article-content|main-content)", re.I)}),
        ("div", {"id": re.compile(r"(mainContent|contentdetail)", re.I)}),
    ]
    for tag, attrs in selectors:
        node = soup.find(tag, attrs=attrs)
        if node:
            for junk in node.find_all(["script", "style", "noscript"]):
                junk.decompose()
            text = node.get_text("\n", strip=True).replace("\xa0", " ")
            text = "\n".join([_norm(x) for x in text.splitlines() if _norm(x)])
            if len(text) > 80:
                return text

    ps = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    ps = [_norm(x) for x in ps if _norm(x)]
    return "\n".join(ps)

def crawl_cafef_news_playwright(
    symbol: str,
    max_pages: int = 20,
    fetch_content_flag: bool = True,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    headless: bool = True,
    log_fn=print,
) -> List[Dict[str, Any]]:
    """
    Use Playwright to click "Sau >>" (#aNext) because CafeF loads next page via JS.
    We still fetch article content via requests.Session for speed.
    """
    sym = symbol.upper()
    sym_l = sym.lower()
    url = _CAFEF_START_URL.format(sym=sym_l)

    sess = requests.Session()
    sess.headers.update(HEADERS)

    seen_urls = set()
    out: List[Dict[str, Any]] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        page = browser.new_page(user_agent=UA, locale="vi-VN")
        page.goto(url, wait_until="domcontentloaded")
        page.wait_for_timeout(1200)

        # Best-effort accept cookies if present
        try:
            for sel in [
                "button:has-text('Đồng ý')",
                "button:has-text('Tôi đồng ý')",
                "button:has-text('Accept')",
            ]:
                btn = page.locator(sel)
                if btn.count() > 0:
                    btn.first.click()
                    page.wait_for_timeout(500)
                    break
        except Exception:
            pass

        prev_first_url = None

        for page_no in range(1, max_pages + 1):
            html = page.content()
            items = _parse_cafef_list(html)
            if not items:
                log_fn(f"[CafeF][PW] No items on page {page_no}, stop.")
                break

            # collect new items
            new_count = 0
            for it in items:
                try:
                    d = datetime.strptime(it["date"], "%d/%m/%Y").date()
                except Exception:
                    continue
                if not _in_date_range(d, start_date, end_date):
                    continue

                news_url = it["url"]
                if not news_url or news_url in seen_urls:
                    continue
                seen_urls.add(news_url)
                new_count += 1

                dt = datetime.strptime(f"{it['date']} {it['time']}", "%d/%m/%Y %H:%M").replace(tzinfo=TZ_VN)
                rec = {
                    "symbol": sym,
                    "date": it["date"],
                    "published_time": dt.isoformat(),
                    "title": it["title"],
                    "url": news_url,
                    "source": "CafeF",
                }

                if fetch_content_flag:
                    try:
                        r = sess.get(news_url, timeout=25)
                        r.raise_for_status()
                        r.encoding = r.apparent_encoding or r.encoding
                        rec["content"] = _extract_cafef_article_text(r.text)
                    except Exception as e:
                        log_fn(f"[CafeF][PW][WARN] fetch content failed: {news_url} | {e}")
                        rec["content"] = ""

                out.append(rec)

            log_fn(f"[CafeF][PW] page {page_no}: new_items={new_count}")

            # Stop if no new items discovered (end)
            if new_count == 0:
                log_fn("[CafeF][PW] No new items discovered -> stop.")
                break

            # Click next
            first_url = items[0]["url"] if items else None
            if prev_first_url is None:
                prev_first_url = first_url

            nxt = page.locator("#aNext")
            if nxt.count() == 0:
                log_fn("[CafeF][PW] No #aNext found -> stop.")
                break

            try:
                nxt.first.click()
            except Exception as e:
                log_fn(f"[CafeF][PW] click #aNext failed: {e}")
                break

            # Wait until the list changes: first link URL changes OR timeout
            changed = False
            for _ in range(30):
                page.wait_for_timeout(250)
                html2 = page.content()
                items2 = _parse_cafef_list(html2)
                if items2:
                    new_first = items2[0]["url"]
                    if new_first and new_first != prev_first_url:
                        changed = True
                        prev_first_url = new_first
                        break
            if not changed:
                log_fn("[CafeF][PW] After click, list did not change -> stop.")
                break

        browser.close()

    log_fn(f"[CafeF][PW] collected={len(out)}")
    return out

def crawl_news_all_sources(
    symbol: str,
    outdir: str,
    max_pages: int,
    fetch_content_flag: bool,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    sources: Optional[List[str]] = None,
    headless: bool = True,
    log_fn=print,
) -> str:
    sym = symbol.upper()
    save_dir = os.path.join(outdir, sym)
    os.makedirs(save_dir, exist_ok=True)

    out_path = os.path.join(save_dir, "vietstock_all.jsonl")  # TOTAL
    all_sources_path = os.path.join(save_dir, "all_sources.jsonl")  # alias
    vs_only_path = os.path.join(save_dir, "vietstock_only.jsonl")
    cafef_only_path = os.path.join(save_dir, "cafef_all.jsonl")

    sources_norm = [s.lower() for s in (sources or ["vietstock", "cafef"])]

    # 1) Vietstock
    if "vietstock" in sources_norm:
        crawl_vietstock_all(
            symbol=sym,
            outdir=outdir,
            max_pages=max_pages,
            fetch_content_flag=fetch_content_flag,
            start_date=start_date,
            end_date=end_date,
            log_fn=log_fn,
        )
        _ensure_source_field(out_path, "Vietstock")
        try:
            import shutil
            shutil.copyfile(out_path, vs_only_path)
            log_fn(f"[Vietstock] saved -> {vs_only_path}")
        except Exception as e:
            log_fn(f"[Vietstock][WARN] save only file failed: {e}")
    else:
        open(out_path, "w", encoding="utf-8").close()

    # 2) CafeF (Playwright)
    if "cafef" in sources_norm:
        cafef_recs = crawl_cafef_news_playwright(
            symbol=sym,
            max_pages=max(1, min(200, max_pages)),
            fetch_content_flag=fetch_content_flag,
            start_date=start_date,
            end_date=end_date,
            headless=headless,
            log_fn=log_fn,
        )
        _write_jsonl(cafef_only_path, cafef_recs)
        log_fn(f"[CafeF] saved -> {cafef_only_path}")
        _append_jsonl(out_path, cafef_recs)

    # alias all_sources.jsonl
    try:
        import shutil
        shutil.copyfile(out_path, all_sources_path)
        log_fn(f"[ALL SOURCES] alias -> {all_sources_path}")
    except Exception as e:
        log_fn(f"[ALL SOURCES][WARN] alias failed: {e}")

    log_fn(f"[ALL SOURCES] saved -> {out_path}")
    return out_path
