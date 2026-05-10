"""
MemoryLayer — short-term conversation buffer + long-term SQLite store.

Short-term: keeps the last N message pairs in RAM.
Long-term:  persists distilled facts to SQLite; recalled by keyword search.
Episodic:   summary of past sessions, stored and retrieved by topic.
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Message:
    role: str   # "user" | "assistant"
    content: str
    ts: float = field(default_factory=time.time)


@dataclass
class Fact:
    id: int
    content: str
    source: str   # "user" | "assistant" | "episodic"
    ts: float


class MemoryLayer:
    """
    Manages three tiers of memory:
      1. Short-term: in-memory ring buffer of recent messages.
      2. Long-term:  SQLite-backed distilled facts.
      3. Episodic:   SQLite-backed session summaries.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        short_term_limit: int = 20,
    ) -> None:
        self._short_term: list[Message] = []
        self._limit = short_term_limit
        self._db = sqlite3.connect(str(db_path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._init_db()

    # ------------------------------------------------------------------ setup

    def _init_db(self) -> None:
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS long_term (
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT    NOT NULL,
                source  TEXT    NOT NULL DEFAULT 'user',
                ts      REAL    NOT NULL
            );
            CREATE TABLE IF NOT EXISTS episodic (
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                summary TEXT    NOT NULL,
                topics  TEXT    NOT NULL DEFAULT '[]',
                ts      REAL    NOT NULL
            );
        """)
        self._db.commit()

    # ------------------------------------------------------------ short-term

    def add_message(self, role: str, content: str) -> None:
        self._short_term.append(Message(role=role, content=content))
        if len(self._short_term) > self._limit:
            self._short_term = self._short_term[-self._limit:]

    def get_recent(self, n: int = 10) -> list[Message]:
        return self._short_term[-n:]

    def format_short_term(self, n: int = 10) -> str:
        msgs = self.get_recent(n)
        if not msgs:
            return ""
        return "\n".join(f"{m.role.upper()}: {m.content}" for m in msgs)

    # ------------------------------------------------------------- long-term

    def store_fact(self, content: str, source: str = "user") -> int:
        cur = self._db.execute(
            "INSERT INTO long_term(content, source, ts) VALUES (?,?,?)",
            (content, source, time.time()),
        )
        self._db.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def search_facts(self, query: str, limit: int = 5) -> list[Fact]:
        keywords = query.lower().split()
        if not keywords:
            return []
        conditions = " OR ".join("LOWER(content) LIKE ?" for _ in keywords)
        params = [f"%{kw}%" for kw in keywords]
        rows = self._db.execute(
            f"SELECT * FROM long_term WHERE {conditions} ORDER BY ts DESC LIMIT ?",
            params + [limit],
        ).fetchall()
        return [Fact(id=r["id"], content=r["content"], source=r["source"], ts=r["ts"]) for r in rows]

    def format_long_term(self, query: str = "", limit: int = 5) -> str:
        facts = self.search_facts(query, limit) if query else []
        if not facts:
            rows = self._db.execute(
                "SELECT * FROM long_term ORDER BY ts DESC LIMIT ?", (limit,)
            ).fetchall()
            facts = [Fact(id=r["id"], content=r["content"], source=r["source"], ts=r["ts"]) for r in rows]
        if not facts:
            return ""
        return "\n".join(f"- [{f.source}] {f.content}" for f in facts)

    # -------------------------------------------------------------- episodic

    def store_episode(self, summary: str, topics: list[str]) -> int:
        cur = self._db.execute(
            "INSERT INTO episodic(summary, topics, ts) VALUES (?,?,?)",
            (summary, json.dumps(topics), time.time()),
        )
        self._db.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def search_episodes(self, query: str, limit: int = 3) -> list[dict]:
        keywords = query.lower().split()
        if not keywords:
            return []
        conditions = " OR ".join("LOWER(summary) LIKE ? OR LOWER(topics) LIKE ?" for _ in keywords)
        params = [val for kw in keywords for val in (f"%{kw}%", f"%{kw}%")]
        rows = self._db.execute(
            f"SELECT * FROM episodic WHERE {conditions} ORDER BY ts DESC LIMIT ?",
            params + [limit],
        ).fetchall()
        return [{"id": r["id"], "summary": r["summary"], "topics": json.loads(r["topics"])} for r in rows]

    def format_episodic(self, query: str = "", limit: int = 3) -> str:
        episodes = self.search_episodes(query, limit) if query else []
        if not episodes:
            return ""
        return "\n".join(f"- {ep['summary']}" for ep in episodes)

    # ---------------------------------------------------------------- render

    def render(self, query: str = "") -> str:
        """Render all three tiers as a single string for the memory layer."""
        parts: list[str] = []

        episodic = self.format_episodic(query)
        if episodic:
            parts.append(f"[Past Sessions]\n{episodic}")

        long_term = self.format_long_term(query)
        if long_term:
            parts.append(f"[Stored Facts]\n{long_term}")

        short_term = self.format_short_term()
        if short_term:
            parts.append(f"[Recent Conversation]\n{short_term}")

        return "\n\n".join(parts)
