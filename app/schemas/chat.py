# app/schemas/chat.py
from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional, Literal


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    # --- general chat style ---
    session_id: Optional[str] = None
    messages: Optional[List[ChatMessage]] = None
    meta: Dict[str, Any] = Field(default_factory=dict)

    # --- tool/chatbot style ---
    user_query: Optional[str] = None
    mode: Literal["news", "bctc", "price", "auto"] = "auto"
    symbol: Optional[str] = None
    sources: Optional[List[str]] = None

    # IMPORTANT DEFAULTS
    fetch_content: bool = True          # ✅ default TRUE
    force_crawl: bool = False
    top_k: int = 10
    max_pages: int = 10

    # optional date filters (YYYY-MM-DD)
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class ChatResponse(BaseModel):
    session_id: Optional[str] = None
    answer: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    tool_traces: List[Dict[str, Any]] = Field(default_factory=list)
