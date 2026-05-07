from typing import TypedDict,List,Optional,Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages
class AgentState(TypedDict):
    messages:List[BaseMessage]
    memory:dict
    scores:dict
    tool:str   
    args:List[str]
    question:int