"""FastAPI server exposing the Context Orchestrator as an HTTP API."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .orchestrator import ContextOrchestrator

app = FastAPI(
    title="Context Engineering API",
    description="Four-layer context-aware AI assistant (Memory · Retrieval · Tools · State)",
    version="0.1.0",
)

_orch: ContextOrchestrator | None = None


def _get_orch() -> ContextOrchestrator:
    global _orch
    if _orch is None:
        _orch = ContextOrchestrator(
            db_path=os.environ.get("CONTEXT_DB", ":memory:"),
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
        )
    return _orch


# ----------------------------------------------------------------- models

class ChatRequest(BaseModel):
    message: str
    user_id: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str
    context_summary: dict


class IngestRequest(BaseModel):
    doc_id: str
    text: str
    metadata: Optional[dict] = None


class IngestManyRequest(BaseModel):
    docs: list[tuple[str, str]]


# ----------------------------------------------------------------- routes

@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "context-engineering"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    orch = _get_orch()
    if req.user_id:
        orch.set_user(req.user_id)
    reply = await orch.chat(req.message)
    return ChatResponse(reply=reply, context_summary=orch.context_summary())


@app.post("/ingest")
async def ingest(req: IngestRequest) -> dict:
    _get_orch().ingest(req.doc_id, req.text, req.metadata)
    return {"ingested": req.doc_id}


@app.post("/ingest_many")
async def ingest_many(req: IngestManyRequest) -> dict:
    _get_orch().ingest_many(req.docs)
    return {"ingested": len(req.docs)}


@app.get("/context")
async def context_summary() -> dict:
    return _get_orch().context_summary()
