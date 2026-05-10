"""
ContextOrchestrator — the main agent loop.

On each user turn it:
  1. Renders all four layers into a budgeted system prompt (via ContextWindow).
  2. Runs a Claude tool-use loop until stop_reason == "end_turn".
  3. Updates Memory and State with the outcome.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

import anthropic

from .layers import MemoryLayer, RetrievalLayer, StateLayer, ToolLayer
from .window import ContextWindow

logger = logging.getLogger(__name__)

_ROLE_PROMPT = """\
You are a context-aware AI assistant powered by a four-layer context engine:
  Memory    — conversation history, long-term facts, and past session summaries.
  Retrieval — relevant knowledge retrieved from ingested documents.
  Tools     — callable utilities (calculator, clock, memory store, search).
  State     — current session context, task tracking, and user preferences.

The system prompt you receive already contains the assembled context.
Use the provided tools when you need to compute, look up, or remember something.
Always ground your answers in the retrieved context when available.
Be concise, accurate, and helpful."""


class ContextOrchestrator:
    """
    Coordinates the four layers and runs the Claude agentic loop.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        api_key: str | None = None,
        model: str = "claude-sonnet-4-6",
        budgets: dict[str, int] | None = None,
    ) -> None:
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._client = anthropic.AsyncAnthropic(api_key=key)
        self._model = model

        # Layers
        self.memory = MemoryLayer(db_path=db_path)
        self.retrieval = RetrievalLayer(api_key=key)
        self.tools = ToolLayer()
        self.state = StateLayer()

        # Wire layers together so tools can call back into memory/retrieval
        self.tools.wire(memory=self.memory, retrieval=self.retrieval)

        # Budget manager
        self.window = ContextWindow(budgets=budgets, api_key=key)

    # ----------------------------------------------------------------- ingest

    def ingest(self, doc_id: str, text: str, metadata: dict | None = None) -> None:
        """Add a document to the retrieval index."""
        self.retrieval.ingest(doc_id, text, metadata)

    def ingest_many(self, docs: list[tuple[str, str]]) -> None:
        for doc_id, text in docs:
            self.ingest(doc_id, text)

    # ------------------------------------------------------------------ chat

    async def chat(self, user_message: str) -> str:
        """Process one user turn and return the assistant's reply."""
        self.state.increment_turn()
        self.memory.add_message("user", user_message)

        # ---- Assemble context ----
        retrieved_chunks = await self.retrieval.retrieve(user_message, top_k=5, rerank=False)
        retrieval_text = self.retrieval.render(retrieved_chunks)

        assembled = await self.window.assemble(
            memory=self.memory.render(query=user_message),
            retrieval=retrieval_text,
            tools=self.tools.render(),
            state=self.state.render(),
        )
        system_prompt = _ROLE_PROMPT + "\n\n" + assembled.to_system_prompt()

        logger.debug("Context summary: %s", assembled.summary())

        # ---- Agentic loop ----
        messages: list[dict] = [{"role": "user", "content": user_message}]
        tool_schemas = self.tools.get_schemas()

        while True:
            response = await self._client.messages.create(
                model=self._model,
                max_tokens=2048,
                system=system_prompt,
                tools=tool_schemas,
                messages=messages,
            )
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                reply = "\n".join(b.text for b in response.content if hasattr(b, "text"))
                break

            if response.stop_reason == "tool_use":
                results = []
                for block in response.content:
                    if block.type == "tool_use":
                        logger.info("Tool call: %s %s", block.name, block.input)
                        tool_result = await self.tools.execute(block.name, block.input)
                        results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(tool_result),
                        })
                messages.append({"role": "user", "content": results})
            else:
                reply = "No response."
                break

        # ---- Update memory ----
        self.memory.add_message("assistant", reply)
        return reply

    # --------------------------------------------------------------- session

    def set_user(self, user_id: str, name: str | None = None) -> None:
        self.state.set_user(user_id, name)

    def context_summary(self) -> dict:
        return {
            "turns": self.state._turn_count,
            "short_term_messages": len(self.memory._short_term),
            "indexed_docs": len(self.retrieval._docs),
        }
