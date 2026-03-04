from pydantic import BaseModel
from typing import Any, Dict, Optional

class BCTCRecord(BaseModel):
    doc_type: str = "bctc"
    doc_id: str
    symbol: str
    period_label: str
    source: str
    data: Dict[str, Any] = {}
    url: Optional[str] = None
