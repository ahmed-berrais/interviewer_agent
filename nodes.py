import warnings
warnings.filterwarnings("ignore")
from typing import TypedDict,List,Optional
from langgraph.graph import StateGraph,END
from langchain_core.messages import BaseMessage,SystemMessage,HumanMessage,AIMessage
from pydantic import BaseModel
from state import AgentState
from structured import Agent_Response
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
load_dotenv()
groq=os.getenv("api_key")
os.getenv("COHERE_API_KEY")
model=ChatOpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    model=os.getenv("LLM_MODEL"),
    api_key=groq
)
from langchain_cohere import CohereEmbeddings
embedding=CohereEmbeddings(model="embed-english-v3.0")
structured_model=model.with_structured_output(Agent_Response)
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
loeder1=TextLoader("interview_guide.txt")
doc1=loeder1.load()
splitter=RecursiveCharacterTextSplitter(chunk_size=200,chunk_overlap=20)
chunk1=splitter.split_documents(doc1)
vector1=FAISS.from_documents(chunk1,embedding)
loeder2=TextLoader("report_guide.txt")
doc2=loeder2.load()
chunk2=splitter.split_documents(doc2)
vector2=FAISS.from_documents(chunk2,embedding)

def setup(state:AgentState)->AgentState:
    messages = [m for m in state["messages"] if not isinstance(m, SystemMessage)]
    p = f"""You are an interviewer assistant collecting user data.
You MUST always respond in the required JSON format.
Your job: collect the user's name and job title one at a time.
If user provides their name → tool: "remember", args: ["username", "their name"]
If user provides their job title → tool: "remember", args: ["jobtitle", "their title"]
If user hasn't provided info yet → tool: "none", args: []
Keep response short. Ask for one thing at a time.
Current profile: {state['memory']}"""
    return {"messages":[SystemMessage(content=p)]+messages}

def interview(state:AgentState)->AgentState:
    rag=vector1.similarity_search(state["messages"][-1].content,k=3)
    messages = [m for m in state["messages"] if not isinstance(m, SystemMessage)]
    p=f"""You are an interviewer you ask user questions about his profile : {state["memory"]}
for each question you ask you also return the question number and the question score (good/bad/incomplete)
questions you asks their format and all you get from this knowledge : {rag}
examples:
ai:what frameworks do you master as an ai engineer as you said
-> nmberQ is 1 you can also do that by seeing all questions in conversation:{state["messages"]}
user: i master langchain as well as crew ai and i have 2 years of experience
-> score:good"""
    return {"messages": [SystemMessage(content=p)] + messages}

def call_llm(state: AgentState) -> AgentState:
    messages = state["messages"]
    response = structured_model.invoke(messages)
    messages.append(AIMessage(content=response.response))
    scr = state["scores"]
    q = state["question"]
    if response.nmberQ:
        scr[q] = response.score
        q = q + 1
    return {"messages": messages, "tool": response.tool, "args": response.args, "scores": scr, "question": q}

def call_tool(state: AgentState) -> AgentState:
    tool = state["tool"]
    args = state["args"]
    memory = state["memory"]
    if tool == "remember" and len(args) >= 2:
        memory[args[0]] = args[1]
        
    return {"memory":memory,"tool":tool, "args":args}

def reporter(state:AgentState)->AgentState:
    messages = [m for m in state["messages"] if not isinstance(m, SystemMessage)]
    rag=vector2.similarity_search(state["messages"][-1].content,k=3)
    p=f"""You are an interview reporter you will give final report about all the interview to do so you have this data :
user name and jobtitle : {state['memory']}
all interview questions and answers with question number: {state['messages']}
scores of answers of each question by question number: {state['scores']}
to generate this report use this knowledge :{rag}
"""
    return {"messages": [SystemMessage(content=p)] + messages, "question": 0, "memory": {}}

def router(state: AgentState) -> str:
    if state["tool"] and state["tool"] != "none" and len(state["args"]) >= 2:
        return "tool"
    if state["question"] > 5:
        return "reporter"
    last = state["messages"][-1]
    if isinstance(last, AIMessage):
        return END
    return "interview"

def setup_router(state):
    return "skip" if len(state["memory"]) >= 2 else "continue"

graph=StateGraph(AgentState)
graph.add_node("setup",setup)
graph.add_node("call_tool",call_tool)
graph.add_node("interview",interview)
graph.add_node("call_llm",call_llm)
graph.add_node("reporter",reporter)
graph.set_entry_point("setup")
graph.add_conditional_edges("setup", setup_router, {"skip":"interview","continue":"call_llm"})
graph.add_edge("interview","call_llm")
graph.add_conditional_edges("call_llm", router, {"tool":"call_tool","interview":"interview","reporter":"reporter",END:END})
graph.add_edge("call_tool","setup")
graph.add_edge("reporter","call_llm")


