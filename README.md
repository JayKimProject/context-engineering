# Context Engineering

A four-layer context-aware AI assistant that treats context as a finite, managed resource.

```
User Query
    │
    ▼
Context Orchestrator
    │
    ├── Memory Layer     (short-term buffer + long-term SQLite + episodic summaries)
    ├── Retrieval Layer  (BM25 + TF-IDF hybrid search + Claude reranking)
    ├── Tools Layer      (calculator, clock, knowledge search, memory store)
    └── State Layer      (session context, task tracking, user preferences)
    │
    ▼
Context Window (budget manager — compresses layers with Claude Haiku if over budget)
    │
    ▼
LLM (Claude) → Answer / Action
```

## Layers

| Layer | Budget | Purpose |
|-------|--------|---------|
| Memory | 20% | Conversation history, stored facts, past session summaries |
| Retrieval | 35% | Relevant chunks from ingested documents (BM25 + TF-IDF) |
| Tools | 5% | Callable utilities manifest |
| State | 10% | Session info, active task, preferences |
| Reserved | 30% | Current user turn + LLM reply |

## Quick Start

```bash
pip install -e .
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY

# Interactive chat
context-eng chat

# Chat with documents pre-loaded
context-eng chat --ingest my_notes.txt --ingest docs/manual.pdf

# Run scripted demo
context-eng demo

# HTTP API server
context-eng serve
# → http://localhost:8000/docs
```

## API

```bash
# Chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the Eiffel Tower?"}'

# Ingest a document
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "paris", "text": "Paris is the capital of France..."}'

# Check context stats
curl http://localhost:8000/context
```

## Built With

- [Anthropic Claude](https://anthropic.com) — LLM + compression + reranking
- BM25 + TF-IDF — local hybrid retrieval (no embedding API needed)
- SQLite — persistent memory store
- FastAPI + uvicorn — HTTP server
- Rich — terminal UI
