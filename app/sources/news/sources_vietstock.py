# app_vietstock.py
# Thu thập TOÀN BỘ "Tin mới nhất" Vietstock cho 1 mã (Playwright bấm phân trang)
# + UI Tkinter cho phép chọn mã VN30 và khoảng thời gian
# + Lọc content, bỏ footer / tin khác / chính sách Vietstock
# + Date picker (tkcalendar) & chọn thư mục bằng dialog
#
# FIX 2026-01-19 (timeout/stability):
# - page.goto: tăng timeout + wait_until="domcontentloaded" (đỡ kẹt "load")
# - retry goto (3 lần) + backoff
# - block image/font/media để load nhanh
# - dùng browser.new_context với user_agent/viewport
# - đặt default (navigation) timeout cao hơn

import json
import os
import re
import threading
import time
from datetime import datetime, date
from typing import Optional

import requests
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.scrolledtext import ScrolledText
from tkinter import filedialog

# Thử import tkcalendar (nếu có thì dùng DateEntry, không có thì dùng Entry bình thường)
try:
    from tkcalendar import DateEntry
    HAS_TKCALENDAR = True
except ImportError:
    HAS_TKCALENDAR = False

# -------------------------------------------------------------------
# Cấu hình crawl
# -------------------------------------------------------------------

BASE_URL = "https://finance.vietstock.vn/{symbol}/tin-moi-nhat.htm"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120 Safari/537.36"
    )
}

# Danh sách VN30 để user chọn
VN30_SYMBOLS = [
    "ACB", "BCM", "BID", "BVH", "CTG",
    "FPT", "GAS", "GVR", "HDB", "HPG",
    "MBB", "MSN", "MWG", "PLX", "POW",
    "SAB", "SHB", "SSI", "STB", "TCB",
    "TPB", "VCB", "VHM", "VIB", "VIC",
    "VJC", "VNM", "VPB", "VRE", "VND",
]

# -------------------------------------------------------------------
# Helper: Playwright ổn định hơn (timeout/retry/block)
# -------------------------------------------------------------------

def setup_fast_routes(page):
    """Chặn tải ảnh/font/media để trang nhẹ và giảm timeout."""
    def _route(route):
        req = route.request
        if req.resource_type in ("image", "media", "font"):
            return route.abort()
        return route.continue_()

    page.route("**/*", _route)


def goto_with_retry(page, url: str, retries: int = 3, timeout_ms: int = 120_000, log_fn=print):
    """Goto với retry + domcontentloaded (đỡ dính ads/trackers)."""
    last_err = None
    for k in range(retries):
        try:
            log_fn(f"[INFO] goto attempt {k+1}/{retries}: {url}")
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(1200)
            return
        except PlaywrightTimeoutError as e:
            last_err = e
            log_fn(f"[WARN] goto timeout, retry... ({k+1}/{retries})")
            time.sleep(2 * (k + 1))  # 2s, 4s, 6s
        except Exception as e:
            last_err = e
            log_fn(f"[WARN] goto error: {e}, retry... ({k+1}/{retries})")
            time.sleep(2 * (k + 1))
    raise last_err


# -------------------------------------------------------------------
# Helper cho thời gian & nội dung
# -------------------------------------------------------------------

def parse_vs_date(d: str) -> Optional[datetime]:
    """Parse chuỗi ngày Vietstock (dd/mm/YYYY) sang datetime."""
    d = d.strip()
    try:
        return datetime.strptime(d, "%d/%m/%Y")
    except Exception:
        return None


def parse_input_date_str(s: str) -> Optional[date]:
    """
    Parse input từ UI:
    - ""  -> None (nghĩa là không giới hạn)
    - "31/10/2025" hoặc "2025-10-31"
    """
    s = s.strip()
    if not s:
        return None
    for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except Exception:
            continue
    raise ValueError(f"Không hiểu định dạng ngày: {s}. Dùng dd/mm/yyyy hoặc yyyy-mm-dd.")


def clean_paragraphs(paras_raw):
    """
    Nhận list string (paragraph) và lọc bỏ các đoạn rác:
    - Đoạn rất ngắn chứa 'Vietstock', 'vietstock.vn'
    - Đoạn chứa email, hotline, Hỗ trợ, địa chỉ.
    - Đoạn footer / chính sách / quảng cáo khoá học.
    """
    cleaned = []
    for text in paras_raw:
        t = text.strip()
        if not t:
            continue

        lower = t.lower()

        # Bỏ email / hotline chung Vietstock
        if (
            "vietstock.vn" in lower
            or "data@vietstock.vn" in lower
            or "info@vietstock.vn" in lower
            or "kinhdoanh@vietstock.vn" in lower
        ):
            if len(t) <= 250:
                continue

        # Bỏ các câu chứa từ khóa footer / hỗ trợ / bản quyền / chính sách
        footer_keywords = [
            "hỗ trợ:",
            "liên hệ:",
            "bản quyền thuộc về vietstock",
            "© bản quyền thuộc về vietstock",
            "cổng thông tin tài chính và chứng khoán",
            "chính sách quyền riêng tư",
            "vietstocktrân trọng thông báo",
            "là một phần không thể tách rời của các thỏa thuận",
        ]
        if any(kw in lower for kw in footer_keywords):
            if len(t) <= 400:
                continue

        # Bỏ đoạn chỉ có vài từ + có 'vietstock'
        if "vietstock" in lower and len(t.split()) <= 6:
            continue

        # Bỏ quảng cáo khóa học (Khai giảng..., Thời gian: ...)
        if "khai giảng:" in lower and "thời gian:" in lower:
            continue

        cleaned.append(t)

    return cleaned


def trim_after_main_article(paras):
    """
    Cắt bỏ tất cả những gì xuất hiện sau dòng thời gian kiểu:
      '- 17:06 25/11/2025'
    vì sau đó thường là tin khác, teaser, quảng cáo, footer...
    """
    time_re = re.compile(r"-\s*\d{1,2}:\d{2}\s+\d{2}/\d{2}/\d{4}")
    cut_idx = None

    for i, t in enumerate(paras):
        if time_re.search(t):
            cut_idx = i
            break

    if cut_idx is not None:
        return paras[: cut_idx + 1]
    return paras


def fetch_article_content(url: str) -> str:
    """Lấy full content 1 bài Vietstock + lọc rác, chỉ giữ bài chính."""
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # Ưu tiên một số container hay dùng cho nội dung bài
    candidate_selectors = [
        "div#NewsContent",
        "div.article-body",
        "div.article-content",
        "div.content-detail",
        "div#contentdetail",
    ]

    paras_raw = []

    for sel in candidate_selectors:
        container = soup.select_one(sel)
        if not container:
            continue
        ps = container.find_all("p")
        for p in ps:
            txt = p.get_text(strip=True)
            if txt:
                paras_raw.append(txt)
        if paras_raw:
            break

    # fallback: nếu không tìm được container nào, lấy tất cả <p>
    if not paras_raw:
        for p in soup.find_all("p"):
            txt = p.get_text(strip=True)
            if txt:
                paras_raw.append(txt)

    # 1) lọc rác Vietstock
    paras_clean = clean_paragraphs(paras_raw)

    # 2) cắt phần sau dòng time - hh:mm dd/mm/yyyy (tin khác + footer)
    paras_main = trim_after_main_article(paras_clean)

    return "\n\n".join(paras_main).strip()


def normalize_url(href: str) -> str:
    """Chuẩn hóa href thành URL đầy đủ đúng domain."""
    href = (href or "").strip()
    if not href:
        return href

    # Đã là url đầy đủ rồi
    if href.startswith("http://") or href.startswith("https://"):
        return href

    # //vietstock.vn/...
    if href.startswith("//vietstock.vn"):
        return "https:" + href

    # .../vietstock.vn/2025/11/...
    idx = href.find("/vietstock.vn/")
    if idx != -1:
        path = href[idx + len("/vietstock.vn/"):]
        return "https://vietstock.vn/" + path.lstrip("/")

    # Link tương đối bắt đầu bằng / -> dùng finance.vietstock.vn
    if href.startswith("/"):
        return "https://finance.vietstock.vn" + href

    # Còn lại, cứ coi như path dưới vietstock.vn
    return "https://vietstock.vn/" + href.lstrip("/")


def find_news_table(page):
    """
    Tìm đúng bảng 'Tin mới nhất':
      - Tìm heading có text 'Tin mới nhất'
      - Lấy tất cả table phía sau
      - Chọn table mà ô (row0, col0) có format dd/mm/yyyy
    """
    heading = page.locator("text=Tin mới nhất").first
    tables = heading.locator("xpath=following::table")
    n_tables = tables.count()
    if n_tables == 0:
        return None

    date_re = re.compile(r"\d{2}/\d{2}/\d{4}")

    for t_idx in range(n_tables):
        tbl = tables.nth(t_idx)
        rows = tbl.locator("tbody tr")
        if rows.count() == 0:
            continue
        first_row = rows.nth(0)
        tds = first_row.locator("td")
        if tds.count() == 0:
            continue
        try:
            first_text = tds.nth(0).inner_text(timeout=2000).strip()
        except Exception:
            continue

        if date_re.fullmatch(first_text):
            return tbl

    return None


# -------------------------------------------------------------------
# Core crawler (có filter theo start_date / end_date)
# -------------------------------------------------------------------

def crawl_vietstock_all(
    symbol: str,
    outdir: str,
    max_pages: int,
    fetch_content_flag: bool,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    log_fn=print,
):
    """
    Crawl toàn bộ 'Tin mới nhất' cho 1 mã.

    - symbol: mã cổ phiếu, ví dụ "FPT"
    - outdir: thư mục gốc, ví dụ "data/vietstock"
    - max_pages: số trang tối đa sẽ click
    - fetch_content_flag: có lấy content từng bài hay không
    - start_date, end_date: giới hạn ngày (kiểu datetime.date, có thể None)
    - log_fn: hàm log (mặc định print), UI có thể truyền hàm riêng để log vào text box
    """
    symbol_up = symbol.upper()
    save_dir = os.path.join(outdir, symbol_up)
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, "vietstock_all.jsonl")

    log_fn(f"[INFO] Symbol : {symbol_up}")
    log_fn(f"[INFO] Output : {out_path}")
    if start_date or end_date:
        log_fn(f"[INFO] Filter date: {start_date} → {end_date} (None = không giới hạn)")
    else:
        log_fn("[INFO] Không giới hạn ngày, lấy toàn bộ trong phạm vi max_pages.")

    total_rows = 0
    total_saved = 0
    stop_by_start_date = False

    with open(out_path, "w", encoding="utf-8") as fout, sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
                "--disable-dev-shm-usage",
            ],
        )

        context = browser.new_context(
            user_agent=HEADERS.get("User-Agent"),
            viewport={"width": 1280, "height": 720},
            locale="vi-VN",
        )
        page = context.new_page()

        # timeout mặc định cao hơn
        page.set_default_timeout(120_000)
        page.set_default_navigation_timeout(120_000)

        # block ảnh/font/media
        setup_fast_routes(page)

        url = BASE_URL.format(symbol=symbol_up)
        log_fn(f"[INFO] Mở trang: {url}")

        # ✅ goto retry + domcontentloaded
        goto_with_retry(page, url, retries=3, timeout_ms=120_000, log_fn=log_fn)

        current_page = 1

        while current_page <= max_pages and not stop_by_start_date:
            log_fn(f"[INFO] Đang ở trang {current_page}")

            table = find_news_table(page)
            if table is None:
                log_fn("[WARN] Không tìm được bảng Tin mới nhất, dừng.")
                break

            rows = table.locator("tbody tr")
            n_rows = rows.count()
            log_fn(f"[INFO] Trang {current_page} có {n_rows} dòng")

            if n_rows == 0:
                log_fn("[INFO] Không còn dòng nào, dừng.")
                break

            for i in range(n_rows):
                row = rows.nth(i)
                tds = row.locator("td")
                if tds.count() < 2:
                    continue

                try:
                    date_text = tds.nth(0).inner_text(timeout=5000).strip()
                    link = tds.nth(1).locator("a")
                    href_raw = link.get_attribute("href")
                    if not href_raw:
                        continue
                    title = link.inner_text(timeout=5000).strip()
                except Exception as e:
                    log_fn(f"[WARN] Lỗi đọc dòng {i} trang {current_page}: {e}")
                    continue

                href = normalize_url(href_raw)

                total_rows += 1
                dt = parse_vs_date(date_text)
                d = dt.date() if dt else None

                # Lọc theo start_date / end_date (nếu có)
                if d is not None:
                    # Nếu có start_date và gặp bài cũ hơn -> có thể dừng hẳn (vì list thường sắp xếp mới -> cũ)
                    if start_date and d < start_date:
                        log_fn(f"[INFO] Gặp ngày {date_text} < start_date, dừng crawl các trang sau.")
                        stop_by_start_date = True
                        break

                    # Nếu có end_date và bài mới hơn end_date -> bỏ qua (nhưng không dừng)
                    if end_date and d > end_date:
                        log_fn(f"[INFO] Ngoài khoảng (>{end_date}), bỏ: {date_text}")
                        continue

                published_time = dt.isoformat() if dt else None

                record = {
                    "symbol": symbol_up,
                    "date": date_text,
                    "published_time": published_time,
                    "title": title,
                    "url": href,
                }

                if fetch_content_flag:
                    try:
                        content = fetch_article_content(href)
                    except Exception as e:
                        log_fn(f"[WARN] Lỗi lấy content: {href} | {e}")
                        content = ""
                    record["content"] = content

                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_saved += 1
                log_fn(f"[SAVE] {date_text} | {title} | {href}")

            if stop_by_start_date:
                break

            # ---- sang trang tiếp theo bằng cách click số trang 2,3,4,... ----
            next_page_num = current_page + 1
            next_link = page.locator(f"//a[normalize-space()='{next_page_num}']")
            if next_link.count() == 0:
                log_fn("[INFO] Không tìm thấy nút trang kế tiếp, dừng.")
                break

            try:
                next_link.first.click(timeout=10_000)
                page.wait_for_timeout(1200)
            except PlaywrightTimeoutError as e:
                log_fn(f"[WARN] Timeout khi bấm trang kế tiếp, dừng. {e}")
                break
            except Exception as e:
                log_fn(f"[WARN] Lỗi khi bấm trang kế tiếp, dừng. {e}")
                break

            current_page += 1

        context.close()
        browser.close()

    log_fn(f"[DONE] Tổng dòng đọc : {total_rows}")
    log_fn(f"[DONE] Số bài đã lưu : {total_saved}")
    log_fn(f"[DONE] File          : {out_path}")


# -------------------------------------------------------------------
# UI Tkinter
# -------------------------------------------------------------------

class VietstockCrawlerUI(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("VN30 Vietstock Crawler")
        self.geometry("980x640")

        # ------------- Khung chọn mã VN30 -------------
        frame_left = ttk.Frame(self)
        frame_left.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        ttk.Label(frame_left, text="Chọn mã VN30:", font=("Segoe UI", 10, "bold")).pack(anchor="w")

        self.listbox = tk.Listbox(
            frame_left,
            selectmode=tk.MULTIPLE,
            exportselection=False,
            height=25,
            width=12,
        )
        self.listbox.pack(side=tk.LEFT, fill=tk.Y)

        scrollbar = ttk.Scrollbar(frame_left, orient=tk.VERTICAL, command=self.listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.listbox.config(yscrollcommand=scrollbar.set)

        for sym in VN30_SYMBOLS:
            self.listbox.insert(tk.END, sym)

        # Mặc định chọn FPT
        try:
            idx = VN30_SYMBOLS.index("FPT")
            self.listbox.selection_set(idx)
        except ValueError:
            pass

        # ------------- Khung cấu hình & nút -------------
        frame_top = ttk.Frame(self)
        frame_top.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)

        ttk.Label(frame_top, text="Thư mục lưu dữ liệu:").grid(row=0, column=0, sticky="w")
        self.outdir_var = tk.StringVar(value="data/vietstock")
        ttk.Entry(frame_top, textvariable=self.outdir_var, width=40).grid(row=0, column=1, sticky="w", padx=5)
        ttk.Button(frame_top, text="Chọn thư mục...", command=self.browse_outdir).grid(row=0, column=2, sticky="w", padx=5)

        ttk.Label(frame_top, text="Số trang tối đa mỗi mã:").grid(row=1, column=0, sticky="w", pady=(5, 0))
        self.max_pages_var = tk.IntVar(value=20)
        ttk.Spinbox(frame_top, from_=1, to=100, textvariable=self.max_pages_var, width=5).grid(
            row=1, column=1, sticky="w", padx=5, pady=(5, 0)
        )

        ttk.Label(
            frame_top,
            text="Từ ngày (dd/mm/yyyy hoặc yyyy-mm-dd, để trống = không giới hạn):",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(10, 0))

        self.start_date_var = tk.StringVar(value="")
        if HAS_TKCALENDAR:
            self.start_date_widget = DateEntry(
                frame_top,
                textvariable=self.start_date_var,
                date_pattern="dd/MM/yyyy",
                width=18,
            )
        else:
            self.start_date_widget = ttk.Entry(frame_top, textvariable=self.start_date_var, width=20)
        self.start_date_widget.grid(row=3, column=0, sticky="w")

        ttk.Label(
            frame_top,
            text="Đến ngày (dd/mm/yyyy hoặc yyyy-mm-dd, để trống = không giới hạn):",
        ).grid(row=2, column=2, columnspan=2, sticky="w", padx=(20, 0), pady=(10, 0))

        self.end_date_var = tk.StringVar(value="")
        if HAS_TKCALENDAR:
            self.end_date_widget = DateEntry(
                frame_top,
                textvariable=self.end_date_var,
                date_pattern="dd/MM/yyyy",
                width=18,
            )
        else:
            self.end_date_widget = ttk.Entry(frame_top, textvariable=self.end_date_var, width=20)
        self.end_date_widget.grid(row=3, column=2, sticky="w", padx=(20, 0))

        self.fetch_content_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            frame_top,
            text="Lấy luôn nội dung bài (content)",
            variable=self.fetch_content_var,
        ).grid(row=4, column=0, columnspan=2, sticky="w", pady=(10, 0))

        self.start_button = ttk.Button(frame_top, text="🚀 Start crawl", command=self.on_start)
        self.start_button.grid(row=5, column=0, pady=10, sticky="w")

        # ------------- Khung log -------------
        frame_log = ttk.Frame(self)
        frame_log.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True, padx=10, pady=10)

        ttk.Label(frame_log, text="Log:").pack(anchor="w")

        self.log_text = ScrolledText(frame_log, wrap=tk.WORD, height=20)
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def browse_outdir(self):
        directory = filedialog.askdirectory()
        if directory:
            self.outdir_var.set(directory)

    def log(self, message: str):
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.update_idletasks()

    def on_start(self):
        selected_indices = self.listbox.curselection()
        if not selected_indices:
            messagebox.showwarning("Thiếu chọn mã", "Hãy chọn ít nhất 1 mã VN30.")
            return

        symbols = [self.listbox.get(i) for i in selected_indices]
        outdir = self.outdir_var.get().strip()
        max_pages = self.max_pages_var.get()
        fetch_content = self.fetch_content_var.get()

        if not outdir:
            messagebox.showwarning("Thiếu thư mục", "Hãy nhập thư mục lưu dữ liệu.")
            return

        try:
            start_date = parse_input_date_str(self.start_date_var.get())
            end_date = parse_input_date_str(self.end_date_var.get())
        except ValueError as e:
            messagebox.showerror("Lỗi ngày tháng", str(e))
            return

        self.start_button.config(state=tk.DISABLED)
        self.log_text.delete("1.0", tk.END)
        self.log(f"▶ Bắt đầu crawl {len(symbols)} mã: {', '.join(symbols)}")

        thread = threading.Thread(
            target=self.run_crawl,
            args=(symbols, outdir, max_pages, fetch_content, start_date, end_date),
            daemon=True,
        )
        thread.start()

    def run_crawl(self, symbols, outdir, max_pages, fetch_content, start_date, end_date):
        total = len(symbols)
        for idx, sym in enumerate(symbols, start=1):
            self.log(f"\n=== [{idx}/{total}] Crawl {sym} ===")
            try:
                crawl_vietstock_all(
                    symbol=sym,
                    outdir=outdir,
                    max_pages=max_pages,
                    fetch_content_flag=fetch_content,
                    start_date=start_date,
                    end_date=end_date,
                    log_fn=self.log,
                )
                self.log(f"✅ Hoàn thành {sym}")
            except Exception as e:
                self.log(f"❌ Lỗi khi crawl {sym}: {e}")

        self.log("\n🎉 DONE tất cả mã.")
        self.start_button.config(state=tk.NORMAL)


if __name__ == "__main__":
    app = VietstockCrawlerUI()
    app.mainloop()
