"""
ContextWindow — the budget manager and assembler.

Treats context as a finite resource split across four layers.
Compresses any layer that exceeds its budget using Claude.
Produces the final system prompt that gets sent to the LLM.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

import anthropic

logger = logging.getLogger(__name__)

# Default token-budget split (approximate; 1 token ≈ 4 chars)
DEFAULT_BUDGETS = {
    "memory":    1600,   # 20% of 8 000-token context
    "retrieval": 2800,   # 35%
    "tools":      400,   #  5%
    "state":      800,   # 10%
    # remaining ~30% is reserved for the current user turn + LLM reply
}

_COMPRESS_PROMPT = """\
Compress the following context to fit within {limit} characters while
preserving all key facts, numbers, and conclusions. Be dense — no filler.

CONTEXT:
{text}

COMPRESSED:"""


@dataclass
class LayerContext:
    name: str
    content: str
    tokens_used: int = 0
    compressed: bool = False


@dataclass
class AssembledContext:
    layers: list[LayerContext] = field(default_factory=list)
    total_chars: int = 0
    budget_chars: int = 0

    def to_system_prompt(self) -> str:
        parts = []
        for lc in self.layers:
            if lc.content.strip():
                tag = f"{'[compressed] ' if lc.compressed else ''}"
                parts.append(f"<{lc.name}>\n{tag}{lc.content.strip()}\n</{lc.name}>")
        return "\n\n".join(parts)

    def summary(self) -> dict:
        return {
            lc.name: {
                "chars": len(lc.content),
                "compressed": lc.compressed,
            }
            for lc in self.layers
        }


class ContextWindow:
    """
    Assembles context from Memory, Retrieval, Tools, and State layers
    into a structured system prompt that fits within the configured budget.
    """

    def __init__(
        self,
        budgets: dict[str, int] | None = None,
        api_key: str | None = None,
    ) -> None:
        self.budgets = budgets or DEFAULT_BUDGETS
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )

    def _char_limit(self, layer: str) -> int:
        return self.budgets.get(layer, 800) * 4  # 1 token ≈ 4 chars

    async def _compress(self, text: str, limit: int) -> tuple[str, bool]:
        """Compress text to fit within limit characters. Returns (text, was_compressed)."""
        if len(text) <= limit:
            return text, False
        prompt = _COMPRESS_PROMPT.format(limit=limit, text=text[:limit * 3])
        response = await self._client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        compressed = response.content[0].text.strip()
        logger.info("Compressed %d → %d chars", len(text), len(compressed))
        return compressed[:limit], True

    async def assemble(
        self,
        memory: str,
        retrieval: str,
        tools: str,
        state: str,
    ) -> AssembledContext:
        """
        Trim/compress each layer to its budget, then pack into AssembledContext.
        Layers with empty content are skipped.
        """
        raw = {
            "memory":    memory,
            "retrieval": retrieval,
            "tools":     tools,
            "state":     state,
        }

        assembled = AssembledContext(
            budget_chars=sum(self._char_limit(k) for k in raw),
        )

        for name, content in raw.items():
            if not content.strip():
                continue
            limit = self._char_limit(name)
            trimmed, was_compressed = await self._compress(content, limit)
            lc = LayerContext(
                name=name,
                content=trimmed,
                tokens_used=len(trimmed) // 4,
                compressed=was_compressed,
            )
            assembled.layers.append(lc)
            assembled.total_chars += len(trimmed)

        return assembled
