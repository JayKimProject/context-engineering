"""
ToolLayer — describes and executes the tools available to the LLM.

Tools are defined once here; the layer renders a compact manifest string
that goes into the "tools" slot of the context budget, and also provides
the actual execution logic used by the orchestrator's tool-use loop.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import time
from datetime import datetime, timezone
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Safe math evaluator (no eval())
# ---------------------------------------------------------------------------

_SAFE_OPS: dict[type, Callable] = {
    ast.Add:  operator.add,
    ast.Sub:  operator.sub,
    ast.Mult: operator.mul,
    ast.Div:  operator.truediv,
    ast.Pow:  operator.pow,
    ast.USub: operator.neg,
    ast.Mod:  operator.mod,
}

_SAFE_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "round": round,
    "floor": math.floor, "ceil": math.ceil, "log": math.log,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "pi": math.pi, "e": math.e,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS:
        return _SAFE_FUNCS[node.id]  # type: ignore[return-value]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn and callable(fn):
            args = [_safe_eval(a) for a in node.args]
            return fn(*args)  # type: ignore[return-value]
    raise ValueError(f"Unsafe expression: {ast.dump(node)}")


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict] = [
    {
        "name": "calculator",
        "description": "Evaluate a safe mathematical expression (no code execution).",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression, e.g. '2 ** 10 + sqrt(144)'"}
            },
            "required": ["expression"],
        },
    },
    {
        "name": "get_current_time",
        "description": "Return the current UTC date and time.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "store_fact",
        "description": "Persist an important fact to long-term memory so it can be recalled later.",
        "input_schema": {
            "type": "object",
            "properties": {
                "fact": {"type": "string", "description": "The fact to remember."},
                "source": {"type": "string", "enum": ["user", "assistant"], "description": "Who provided the fact."},
            },
            "required": ["fact"],
        },
    },
    {
        "name": "search_knowledge",
        "description": "Search the ingested knowledge base for documents relevant to a query.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 3},
                "rerank": {"type": "boolean", "default": False},
            },
            "required": ["query"],
        },
    },
]


# ---------------------------------------------------------------------------
# ToolLayer
# ---------------------------------------------------------------------------

class ToolLayer:
    """
    Holds the tool manifest and dispatches execution.

    The orchestrator passes a reference to MemoryLayer and RetrievalLayer
    after construction so tools like `store_fact` and `search_knowledge`
    can call back into those layers.
    """

    def __init__(self) -> None:
        self._memory = None
        self._retrieval = None

    def wire(self, memory=None, retrieval=None) -> None:
        self._memory = memory
        self._retrieval = retrieval

    # ----------------------------------------------------------------- render

    def render(self) -> str:
        """Compact manifest that fits in the context budget."""
        lines = []
        for t in TOOL_SCHEMAS:
            props = ", ".join(t["input_schema"].get("properties", {}).keys())
            lines.append(f"- {t['name']}({props}): {t['description']}")
        return "\n".join(lines)

    def get_schemas(self) -> list[dict]:
        return TOOL_SCHEMAS

    # ----------------------------------------------------------------- execute

    async def execute(self, name: str, args: dict) -> Any:
        if name == "calculator":
            expr = args.get("expression", "")
            try:
                tree = ast.parse(expr, mode="eval")
                result = _safe_eval(tree)
                return {"result": result, "expression": expr}
            except Exception as exc:
                return {"error": str(exc)}

        if name == "get_current_time":
            now = datetime.now(timezone.utc)
            return {"utc": now.isoformat(), "unix": int(now.timestamp())}

        if name == "store_fact":
            if self._memory:
                fact_id = self._memory.store_fact(
                    args["fact"], source=args.get("source", "assistant")
                )
                return {"stored": True, "id": fact_id}
            return {"stored": False, "error": "Memory layer not wired"}

        if name == "search_knowledge":
            if self._retrieval:
                chunks = await self._retrieval.retrieve(
                    args["query"],
                    top_k=args.get("top_k", 3),
                    rerank=args.get("rerank", False),
                )
                return {"results": [{"id": c.doc_id, "text": c.text, "score": c.score} for c in chunks]}
            return {"results": [], "error": "Retrieval layer not wired"}

        return {"error": f"Unknown tool: {name}"}
