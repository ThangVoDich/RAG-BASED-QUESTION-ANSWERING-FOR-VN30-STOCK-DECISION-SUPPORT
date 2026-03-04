from pydantic import BaseModel
from typing import Any, Dict

class RunToolRequest(BaseModel):
    name: str
    args: Dict[str, Any] = {}
