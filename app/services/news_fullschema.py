# app/services/news_fullschema.py
from __future__ import annotations

import os
import re
import json
import hashlib
from datetime import datetime, date, timezone, timedelta
from typing import Optional, List, Dict, Any, Tuple

import pandas as pd

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ======================
# CONFIG
# ======================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 256
BATCH_SIZE = 32

# VN timezone fixed offset +07:00
TZ_VN = timezone(timedelta(hours=7))

INPUT_JSONL_NAME = "all_sources.jsonl"
OUTPUT_NEWS_JSONL_NAME = "news_fullschema.jsonl"

_MODEL_CACHE = {"model": None, "tokenizer": None, "id2label": None, "model_dir": None}


# ======================
# TEXT UTILS
# ======================
def _norm(s: Any) -> str:
    # IMPORTANT: giữ raw, chỉ normalize whitespace
    return " ".join(str(s or "").strip().split())


def write_jsonl_safe(path: str, objects: List[Dict[str, Any]], mode: str = "w"):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # ensure newline when append
    if mode == "a" and os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as fb:
            fb.seek(-1, os.SEEK_END)
            last = fb.read(1)
        if last != b"\n":
            with open(path, "a", encoding="utf-8") as fa:
                fa.write("\n")

    with open(path, mode, encoding="utf-8", newline="\n") as f:
        for obj in objects:
            line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            f.write(line + "\n")
        f.flush()


def _sha1(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8", errors="ignore")).hexdigest()


# ======================
# DATE / TIME -> published_at ISO (+07:00)
# ======================
def _parse_ddmmyyyy(s: str) -> Optional[date]:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return datetime.strptime(s, "%d/%m/%Y").date()
    except Exception:
        return None


def _parse_iso_dt(s: str) -> Optional[datetime]:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def make_published_at(date_text: Any, published_time: Any) -> Optional[str]:
    """
    Accept:
      - published_time can be ISO string (with or without timezone)
      - date_text can be dd/mm/YYYY
    Output:
      - ISO string with timezone (+07:00)
    """
    pt = (published_time or "")
    if isinstance(pt, str) and pt.strip():
        dt = _parse_iso_dt(pt.strip())
        if dt:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=TZ_VN)
            return dt.astimezone(TZ_VN).isoformat()

    d = _parse_ddmmyyyy(str(date_text or ""))
    if d:
        return datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=TZ_VN).isoformat()

    return None


# ======================
# FILTER + DEDUP
# ======================
_NOTICE_KEYWORDS = [
    "thông báo", "nghị quyết", "biên bản", "báo cáo", "giải trình",
    "ngày đăng ký cuối cùng", "chốt danh sách", "đính chính",
]


def filter_notice_report_neu_df(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Nếu title mang tính thông báo/báo cáo và model predict NEU thì bỏ.
    """
    if df.empty:
        return df, 0

    def is_notice(title: str) -> bool:
        t = _norm(title).lower()
        return any(k in t for k in _NOTICE_KEYWORDS)

    mask_notice = df["title"].fillna("").apply(is_notice)
    mask_neu = df["pred_label"].fillna("").astype(str).str.upper().eq("NEU")
    drop_mask = mask_notice & mask_neu

    dropped = int(drop_mask.sum())
    out = df.loc[~drop_mask].copy()
    return out, dropped


def dedup_news_df(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Dedup ưu tiên theo url, fallback theo (title,date,source).
    """
    if df.empty:
        return df, 0

    before = len(df)
    if "url" in df.columns:
        df = df.drop_duplicates(subset=["url"], keep="first")
    df = df.drop_duplicates(subset=["title", "date", "source"], keep="first")
    after = len(df)
    return df, before - after


# ======================
# ID RULES (numeric id from URL)
# ======================
_VIETSTOCK_ID_RE = re.compile(r"-([0-9]{5,})\.htm(l)?(\?.*)?$", re.IGNORECASE)
_CAFEF_ID_RE = re.compile(r"-([0-9]{8,})\.chn(\?.*)?$", re.IGNORECASE)


def extract_vietstock_numeric_id(url: str) -> Optional[str]:
    url = (url or "").strip()
    if not url:
        return None
    m = _VIETSTOCK_ID_RE.search(url)
    return m.group(1) if m else None


def extract_cafef_numeric_id(url: str) -> Optional[str]:
    url = (url or "").strip()
    if not url:
        return None
    m = _CAFEF_ID_RE.search(url)
    return m.group(1) if m else None


def make_ids(title: str, url: str, date_text: str, published_time: str, source: str) -> Tuple[str, str]:
    """
    Return (news_id, doc_id)
    - Vietstock/CafeF: numeric id from URL
    - fallback: sha1(url) else sha1(title|date|source)
    """
    src = (_norm(source) or "").lower()

    if src in ("vietstock", "vs"):
        vs_id = extract_vietstock_numeric_id(url)
        if vs_id:
            return vs_id, f"vietstock_{vs_id}"

    if src in ("cafef", "cafe f"):
        cf_id = extract_cafef_numeric_id(url)
        if cf_id:
            return cf_id, f"cafef_{cf_id}"

    prefix = "news"
    if src.startswith("vietstock"):
        prefix = "vietstock"
    elif src.startswith("cafef"):
        prefix = "cafef"
    elif src:
        prefix = src

    if url:
        hid = _sha1(url)[:20]
        return hid, f"{prefix}_{hid}"

    base = f"{_norm(title)}|{_norm(date_text)}|{_norm(published_time)}|{prefix}"
    hid = _sha1(base)[:20]
    return hid, f"{prefix}_{hid}"


# ======================
# PhoBERT inference (FIX: tokenizer(...) not encode_plus)
# ======================
class InferenceDataset(Dataset):
    def __init__(self, texts: List[str], tokenizer, max_len: int = 256):
        self.texts = list(texts)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        text = str(self.texts[idx])
        enc = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }


def load_model_and_tokenizer(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(DEVICE)
    model.eval()

    id2label = model.config.id2label
    if isinstance(id2label, list):
        id2label = {i: str(x) for i, x in enumerate(id2label)}
    elif isinstance(id2label, dict):
        id2label = {int(k): str(v) for k, v in id2label.items()}
    else:
        id2label = {0: "POS", 1: "NEU", 2: "NEG"}

    return model, tokenizer, id2label


def get_phobert(model_dir: str):
    if _MODEL_CACHE["model"] is not None and _MODEL_CACHE["model_dir"] == model_dir:
        return _MODEL_CACHE["model"], _MODEL_CACHE["tokenizer"], _MODEL_CACHE["id2label"]

    model, tokenizer, id2label = load_model_and_tokenizer(model_dir)
    _MODEL_CACHE.update({"model": model, "tokenizer": tokenizer, "id2label": id2label, "model_dir": model_dir})
    return model, tokenizer, id2label


def predict_batch(texts: List[str], model, tokenizer, id2label: Dict[int, str]):
    dataset = InferenceDataset(texts, tokenizer, max_len=MAX_LEN)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    pred_labels, pred_conf = [], []
    p_pos, p_neu, p_neg = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = F.softmax(logits, dim=-1).detach().cpu().numpy()
            pred_ids = probs.argmax(axis=-1)

            for i, pid in enumerate(pred_ids):
                label = str(id2label.get(int(pid), "NEU")).upper()
                conf = float(probs[i, pid])

                # assumes class order [POS, NEU, NEG]
                pp = float(probs[i, 0]) if probs.shape[1] > 0 else 0.0
                pn = float(probs[i, 1]) if probs.shape[1] > 1 else 0.0
                pg = float(probs[i, 2]) if probs.shape[1] > 2 else 0.0

                pred_labels.append(label)
                pred_conf.append(conf)
                p_pos.append(pp)
                p_neu.append(pn)
                p_neg.append(pg)

    return pred_labels, pred_conf, p_pos, p_neu, p_neg


# ======================
# Fullschema builder (CHATBOT/RAG ready)
# ======================
def to_full_schema_rows(df_pred: pd.DataFrame, primary_symbol: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for _, r in df_pred.iterrows():
        symbol = _norm(r.get("symbol")) or primary_symbol
        source = _norm(r.get("source")) or "Unknown"
        url = _norm(r.get("url"))

        title = _norm(r.get("title"))  # ưu tiên raw
        content = r.get("content")
        content = "" if content is None else str(content)

        date_text = r.get("date")
        published_time = r.get("published_time")
        published_at = make_published_at(date_text, published_time)

        news_id, doc_id = make_ids(title, url, str(date_text or ""), str(published_time or ""), source)

        text = f"{title}\n\n{content}".strip()

        rows.append({
            "doc_type": "news",
            "doc_id": doc_id,
            "news_id": news_id,
            "symbol": symbol,
            "source": source,
            "url": url,
            "title": title,
            "content": content,
            "text": text,
            "author": _norm(r.get("author")) or None,
            "published_at": published_at,
            "sentiment": _norm(r.get("pred_label")).upper(),
            "sentiment_conf": float(r.get("pred_conf")) if r.get("pred_conf") is not None else None,
            "prob_pos": float(r.get("prob_pos")) if r.get("prob_pos") is not None else None,
            "prob_neu": float(r.get("prob_neu")) if r.get("prob_neu") is not None else None,
            "prob_neg": float(r.get("prob_neg")) if r.get("prob_neg") is not None else None,
        })

    return rows


def predict_and_export_fullschema(
    symbol: str,
    in_path: str,
    out_path: str,
    model_dir: str,
    log_fn=print,
) -> Optional[str]:
    """
    Read raw JSONL -> PhoBERT -> filter/dedup -> export FULL schema JSONL
    """
    symbol_up = symbol.upper()

    if not os.path.exists(in_path):
        log_fn(f"[WARN] Missing raw jsonl: {in_path}")
        return None

    model, tokenizer, id2label = get_phobert(model_dir)

    records = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue

            title = _norm(obj.get("title", ""))
            content = obj.get("content", "")
            content = "" if content is None else str(content)
            text_for_pred = title if not _norm(content) else f"{title}. {_norm(content)}"

            records.append({
                "symbol": _norm(obj.get("symbol", symbol_up)).upper() or symbol_up,
                "date": obj.get("date"),
                "published_time": obj.get("published_time"),
                "title": title,
                "url": _norm(obj.get("url")),
                "content": content,
                "author": obj.get("author"),
                "source": obj.get("source", "Unknown"),
                "__text": text_for_pred,
            })

    if not records:
        log_fn(f"[INFO] {symbol_up}: no records in raw.")
        return None

    texts = [r["__text"] for r in records]
    log_fn(f"[INFO] {symbol_up}: predict {len(texts)} items...")

    labels, confs, ppos, pneu, pneg = predict_batch(texts, model, tokenizer, id2label)

    rows = []
    for r, lb, cf, pp, pn, pg in zip(records, labels, confs, ppos, pneu, pneg):
        rows.append({
            "symbol": r["symbol"],
            "date": r["date"],
            "published_time": r["published_time"],
            "title": r["title"],
            "url": r["url"],
            "content": r["content"],
            "author": r.get("author"),
            "source": r.get("source"),
            "pred_label": lb,
            "pred_conf": cf,
            "prob_pos": pp,
            "prob_neu": pn,
            "prob_neg": pg,
        })

    df = pd.DataFrame(rows)

    if symbol_up != "MARKET":
        df, dropped_notice = filter_notice_report_neu_df(df)
    else:
        dropped_notice = 0

    df, dropped_dup = dedup_news_df(df)
    if df.empty:
        log_fn(f"[WARN] {symbol_up}: empty after filter+dedup.")
        return None

    log_fn(f"[INFO] {symbol_up}: after filter+dedup={len(df)} (drop_notice={dropped_notice}, drop_dup={dropped_dup})")

    full_rows = to_full_schema_rows(df_pred=df, primary_symbol=symbol_up)
    write_jsonl_safe(out_path, full_rows, mode="w")
    log_fn(f"[DONE] Saved fullschema: {out_path}")
    return out_path
