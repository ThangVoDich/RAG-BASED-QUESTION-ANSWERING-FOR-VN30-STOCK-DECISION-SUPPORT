from pydantic import BaseModel
from typing import Optional

class NewsRecord(BaseModel):
    doc_type: str = "news"
    doc_id: str
    symbol: str
    source: str
    url: str
    title: str
    published_at: Optional[str] = None
    content: Optional[str] = None
