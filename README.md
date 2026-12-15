# Kurinji Tiffin Service (KTS) — AI Support Agent

Plain-Python tool-calling support agent with BM25 policy search, conversation memory, JSONL tracing, guardrails, evaluation suite, and automated pytest coverage.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Commands
| Command | Purpose |
|---|---|
| `python rag.py "refund for late delivery"` | Search KTS policy markdown documents with BM25 |
| `python agent.py --customer C106 "Where is my order KTS1013?" "It came very late. I want a refund."` | Run multi-turn agent conversation and save `out/trace.jsonl` |
| `python evals.py` | Run the 12 evaluation cases and save `out/eval_report.json` |
| `python -m pytest -v` | Run the full automated test suite |
