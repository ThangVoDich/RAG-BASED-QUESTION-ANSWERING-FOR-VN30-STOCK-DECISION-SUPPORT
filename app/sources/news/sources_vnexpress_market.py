# vnexpress_market_crawler.py  (v2)
# Fix: date-range aware paging
# - When user sets start_date, crawler stops paging once the oldest article on a page is older than start_date.
# - new_items count reflects items actually kept (in range), not just "seen".
#
# VnExpress Stock Market section:
#   https://vnexpress.net/kinh-doanh/chung-khoan
# Pagination: .../chung-khoan-p2, -p3, ...
#
# Output JSONL:
#   {"symbol":"MARKET","date":"dd/mm/YYYY","published_time":"ISO","title","url","source":"VnExpress","author","content"}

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

TZ_VN = timezone(timedelta(hours=7))
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
HEADERS = {"User-Agent": UA, "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8"}

BASE = "https://vnexpress.net"
SECTION = "https://vnexpress.net/kinh-doanh/chung-khoan"


def _norm(s: str) -> str:
    return " ".join(str(s or "").strip().split())


def _safe_get(url: str, timeout: int = 25, retries: int = 3, sleep_s: float = 0.8) -> str:
    last = None
    for k in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            r.encoding = r.apparent_encoding or r.encoding
            return r.text
        except Exception as e:
            last = e
            time.sleep(sleep_s * (k + 1))
    raise RuntimeError(f"GET failed: {url} | {last}")


def _write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def _in_date_range(d: Optional[date], start: Optional[date], end: Optional[date]) -> bool:
    if d is None:
        return True
    if start and d < start:
        return False
    if end and d > end:
        return False
    return True


def _list_url(page: int) -> str:
    if page <= 1:
        return SECTION
    return SECTION + f"-p{page}"


def _parse_list(html: str) -> List[Dict[str, str]]:
    """Returns items: [{"title","url"}]"""
    items: List[Dict[str, str]] = []

    if BeautifulSoup is None:
        for m in re.finditer(r'href="(https://vnexpress\.net/[^"]+-\d+\.html)"[^>]*>([^<]{10,200})</a>', html):
            url = m.group(1)
            title = _norm(m.group(2))
            items.append({"url": url, "title": title})
        seen = set()
        out = []
        for it in items:
            if it["url"] in seen:
                continue
            seen.add(it["url"])
            out.append(it)
        return out

    soup = BeautifulSoup(html, "html.parser")
    for a in soup.select("h3.title-news a[href]"):
        href = (a.get("href") or "").strip()
        title = _norm(a.get_text(" ", strip=True))
        if not href or not title:
            continue
        if not href.startswith("http"):
            href = BASE + href
        if not re.search(r"-\d+\.html$", href):
            continue
        items.append({"url": href, "title": title})

    if not items:
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if not href.startswith("http"):
                href = BASE + href
            if not re.search(r"vnexpress\.net/.+-\d+\.html$", href):
                continue
            title = _norm(a.get_text(" ", strip=True))
            if len(title) < 10:
                continue
            items.append({"url": href, "title": title})

    seen = set()
    out = []
    for it in items:
        if it["url"] in seen:
            continue
        seen.add(it["url"])
        out.append(it)
    return out


def _extract_article(html: str) -> Dict[str, Any]:
    """Extract published_time (ISO), author, content."""
    out: Dict[str, Any] = {"published_time": None, "author": "", "content": ""}

    if BeautifulSoup is None:
        txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.I | re.S)
        txt = re.sub(r"<[^>]+>", " ", txt)
        txt = _norm(txt)
        out["content"] = txt
        m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4}),\s*(\d{1,2}:\d{2})\s*\(GMT\+7\)", txt)
        if m:
            d = f"{int(m.group(1)):02d}/{int(m.group(2)):02d}/{m.group(3)}"
            dt = datetime.strptime(d + " " + m.group(4), "%d/%m/%Y %H:%M").replace(tzinfo=TZ_VN)
            out["published_time"] = dt.isoformat()
        return out

    soup = BeautifulSoup(html, "html.parser")

    meta = soup.find("meta", attrs={"property": "article:published_time"})
    if meta and meta.get("content"):
        out["published_time"] = meta["content"].strip()

    if not out["published_time"]:
        date_text = ""
        for sel in ["span.date", "span.time", "p.date", "div.date"]:
            node = soup.select_one(sel)
            if node:
                date_text = _norm(node.get_text(" ", strip=True))
                break
        if not date_text:
            date_text = _norm(soup.get_text(" ", strip=True))
        m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4}),\s*(\d{1,2}:\d{2})\s*\(GMT\+7\)", date_text)
        if m:
            d = f"{int(m.group(1)):02d}/{int(m.group(2)):02d}/{m.group(3)}"
            dt = datetime.strptime(d + " " + m.group(4), "%d/%m/%Y %H:%M").replace(tzinfo=TZ_VN)
            out["published_time"] = dt.isoformat()

    author = ""
    node = soup.select_one(".author_mail")
    if node:
        author = _norm(node.get_text(" ", strip=True))
    out["author"] = author

    body = None
    for sel in ["article.fck_detail", "div.fck_detail", "div.main_fck_detail", "div#article-content"]:
        body = soup.select_one(sel)
        if body:
            break
    if body:
        for junk in body.select("script,style,noscript"):
            junk.decompose()
        ps = []
        for p in body.find_all(["p", "h2", "h3", "li"]):
            t = _norm(p.get_text(" ", strip=True))
            if t:
                ps.append(t)
        out["content"] = "\n".join(ps).strip()
    else:
        ps = [_norm(p.get_text(" ", strip=True)) for p in soup.find_all("p")]
        ps = [p for p in ps if p]
        out["content"] = "\n".join(ps).strip()

    return out


def crawl_vnexpress_market(
    max_pages: int = 5,
    fetch_content: bool = True,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    sleep_s: float = 0.25,
    log_fn=print,
) -> List[Dict[str, Any]]:
    seen = set()
    records: List[Dict[str, Any]] = []

    for p in range(1, max_pages + 1):
        url = _list_url(p)
        log_fn(f"[VnExpress] GET list p{p}: {url}")
        html = _safe_get(url)
        items = _parse_list(html)
        if not items:
            log_fn(f"[VnExpress] No items p{p}, stop.")
            break

        kept_this_page = 0
        page_dates: List[date] = []

        for it in items:
            if it["url"] in seen:
                continue
            seen.add(it["url"])

            rec = {
                "symbol": "MARKET",
                "date": "",
                "published_time": "",
                "title": it["title"],
                "url": it["url"],
                "source": "VnExpress",
                "author": "",
                "content": "",
            }

            dt_vn: Optional[datetime] = None

            if fetch_content:
                try:
                    art_html = _safe_get(it["url"])
                    extra = _extract_article(art_html)
                    rec["published_time"] = extra.get("published_time") or ""
                    rec["author"] = extra.get("author") or ""
                    rec["content"] = extra.get("content") or ""
                except Exception as e:
                    log_fn(f"[VnExpress][WARN] article fetch failed: {it['url']} | {e}")

            # derive date from published_time (most reliable)
            if rec["published_time"]:
                try:
                    dt = datetime.fromisoformat(rec["published_time"].replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=TZ_VN)
                    dt_vn = dt.astimezone(TZ_VN)
                    rec["date"] = dt_vn.strftime("%d/%m/%Y")
                    page_dates.append(dt_vn.date())
                except Exception:
                    dt_vn = None

            # Apply date range if we have date
            if dt_vn is not None and not _in_date_range(dt_vn.date(), start_date, end_date):
                continue

            records.append(rec)
            kept_this_page += 1
            if sleep_s:
                time.sleep(sleep_s)

        # logging: count kept (in-range) items
        log_fn(f"[VnExpress] p{p}: kept_items={kept_this_page}")

        # date-range aware stopping:
        # If start_date is set and we can see that this page already goes older than start_date,
        # then we stop paging to avoid crawling ancient pages.
        if start_date and page_dates:
            oldest = min(page_dates)
            if oldest < start_date:
                log_fn(f"[VnExpress] oldest_in_page={oldest} < start_date={start_date} -> stop paging.")
                break

        # If nothing kept AND start_date is set, it's very likely we're past the range.
        if start_date and kept_this_page == 0 and page_dates:
            oldest = min(page_dates)
            if oldest < start_date:
                log_fn("[VnExpress] 0 kept and already older than start_date -> stop.")
                break

    log_fn(f"[VnExpress] collected={len(records)}")
    return records


def save_vnexpress_market_jsonl(outdir: str, records: List[Dict[str, Any]]) -> str:
    save_dir = os.path.join(outdir, "MARKET")
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, "vnexpress_all.jsonl")
    _write_jsonl(out_path, records)
    return out_path


if __name__ == "__main__":
    recs = crawl_vnexpress_market(max_pages=3, fetch_content=True)
    path = save_vnexpress_market_jsonl("data/vietstock", recs)
    print("[OK] saved ->", path)
