from pydantic import BaseModel
from typing import TypedDict,List,Optional
class Agent_Response(BaseModel):
    response: str
    tool: Optional[str] = "none"
    args: List[str] = []
    score: Optional[str] = ""
    nmberQ: Optional[str] = None

