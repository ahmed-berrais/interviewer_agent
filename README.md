# Interviewer Agent — LangGraph Interview Simulator with Scoring

An AI-powered technical interviewer that conducts structured interviews, scores candidate answers in real time, and generates detailed hiring reports. Built with LangGraph for state machine orchestration, dual RAG knowledge bases for interview methodology, and a Flask API serving a web UI.

The agent adapts its questions based on the candidate's job title, tracks per-answer quality scores, and produces a full report with strengths, weaknesses, and hiring recommendations when the interview is done.

---

## How It Works

The interview runs through three distinct phases, managed by a LangGraph state machine:

### Phase 1 — Setup (Data Collection)
The agent asks for the candidate's name and job title. Each piece of info triggers a `remember` tool call that stores it in the state's memory dict. The agent moves to Phase 2 once it has both fields.

### Phase 2 — Interview (Scoring)
Questions come from a RAG knowledge base (`interview_guide.txt`) containing role-specific question banks for:
- Software Engineers / Developers
- Data Scientists / ML Engineers
- Product Managers
- Marketing Managers
- UI/UX Designers
- General fallback questions for any role

The interview follows a professional structure: warmup questions → technical/core questions → behavioral questions (STAR method) → closing. Each answer gets scored (good / bad / incomplete) and the score is tracked by question number in the state.

After 5+ questions, the agent automatically transitions to Phase 3.

### Phase 3 — Report Generation
The reporter node pulls from a second RAG knowledge base (`report_guide.txt`) that defines the report format:
- Question-by-question breakdown with scores and feedback
- Candidate strengths (referenced to specific answers)
- Areas for improvement (with actionable advice)
- Overall assessment
- Hiring recommendation based on average score (Strong Hire / Hire / Consider / Do Not Hire)

The report is written for a hiring manager — professional tone, no filler, specific references to what the candidate actually said.

---

## Architecture

```
                    ┌──────────┐
                    │  setup   │ ← Collect name + job title
                    └────┬─────┘
                         │
              ┌──────────┴──────────┐
              │ setup_router        │
              │ memory >= 2? skip   │
              │ else: continue      │
              └───┬────────────┬────┘
                  │            │
           ┌──────┘      ┌─────┘
           ▼             ▼
    ┌────────────┐  ┌──────────┐
    │ interview  │  │ call_llm │
    │ (RAG q's)  │  │          │
    └──────┬─────┘  └────┬─────┘
           │             │
           └──────┬──────┘
                  ▼
           ┌──────────┐
           │ call_llm │ ← Structured output (response + tool + score)
           └────┬─────┘
                │
       ┌────────┼────────────┐
       │        │            │
       ▼        ▼            ▼
  ┌─────────┐  END    ┌──────────┐
  │call_tool│         │ reporter │ ← when question > 5
  │(remember)│        │ (RAG     │
  └────┬────┘         │  report) │
       │              └────┬─────┘
       ▼                   │
     setup ←───────────────┘
```

### State Shape

```python
class AgentState(TypedDict):
    messages: List[BaseMessage]
    memory: dict          # {"username": "...", "jobtitle": "..."}
    scores: dict          # {0: "good", 1: "bad", 2: "good", ...}
    tool: str             # current tool to call
    args: List[str]       # tool arguments
    question: int         # question counter
```

### Structured Output

```python
class Agent_Response(BaseModel):
    response: str                    # conversational text
    tool: Optional[str] = "none"     # tool name or "none"
    args: List[str] = []             # tool arguments
    score: Optional[str] = ""        # answer quality
    nmberQ: Optional[str] = None     # question number marker
```

---

## Project Structure

```
interviewer_agent/
├── main.py                # Flask API + session management
├── nodes.py               # LangGraph nodes, RAG setup, routing logic
├── state.py               # AgentState TypedDict
├── structured.py          # Pydantic response schema
├── interview_guide.txt    # RAG source — question banks by role
├── report_guide.txt       # RAG source — report generation template
├── index.html             # Web UI
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Setup

```bash
cd interviewer_agent

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Fill in your Groq and Cohere API keys
```

### Required API Keys
- **Groq** — for LLM inference (model: `openai/gpt-oss-120b`)
- **Cohere** — for embeddings (`embed-english-v3.0`) used in FAISS similarity search

### Running

```bash
python main.py
# Open http://localhost:5000
```

The web UI has a chat interface where you start by providing your name, then your job title, and the interview begins. At the end you get the full report.

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `api_key` | Groq API key |
| `COHERE_API_KEY` | Cohere API key for embeddings |
| `LLM_BASE_URL` | LLM endpoint (default: `https://api.groq.com/openai/v1`) |
| `LLM_MODEL` | Model name (default: `openai/gpt-oss-120b`) |

---

## Tech Stack

| Layer | Tech |
|-------|------|
| Orchestration | LangGraph (StateGraph, conditional edges) |
| LLM | GPT-OSS 120B via Groq |
| Embeddings | Cohere embed-english-v3.0 |
| Vector Store | FAISS |
| Structured Output | Pydantic + `with_structured_output()` |
| API | Flask + Flask-CORS |
| Frontend | Vanilla HTML/CSS/JS |

---

## What I Implemented

- Multi-phase conversational state machine where the agent's behavior fundamentally changes based on accumulated state (setup → interview → report)
- Dual RAG system — two separate FAISS indices loaded at startup, one for interview questions, one for report formatting
- Per-answer scoring tracked in the graph state, used both for routing (question count triggers reporter) and for the final report
- Conditional edge routing based on memory completeness, tool calls, question count, and message type
- Flask session management supporting multiple concurrent interviews
- Full web UI served from the same Flask app
