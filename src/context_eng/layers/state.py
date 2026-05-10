"""
StateLayer — tracks current session context, user preferences, and task state.

Everything here is ephemeral to the session (not persisted between runs),
but it feeds the "state" slot of the context budget so the LLM always knows:
  - who it's talking to
  - what the active task is
  - any user preferences set in this session
  - a running scratchpad of intermediate results
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class TaskState:
    name: str
    status: str = "active"   # "active" | "paused" | "done"
    notes: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    def add_note(self, note: str) -> None:
        self.notes.append(note)

    def complete(self) -> None:
        self.status = "done"


class StateLayer:
    """
    Maintains in-session state: user identity, preferences, active task, scratchpad.
    """

    def __init__(self) -> None:
        self._user_id: str | None = None
        self._user_name: str | None = None
        self._preferences: dict[str, Any] = {}
        self._active_task: TaskState | None = None
        self._task_history: list[TaskState] = []
        self._scratchpad: dict[str, Any] = {}
        self._session_start: float = time.time()
        self._turn_count: int = 0

    # --------------------------------------------------------- identity

    def set_user(self, user_id: str, name: str | None = None) -> None:
        self._user_id = user_id
        self._user_name = name

    # --------------------------------------------------------- preferences

    def set_preference(self, key: str, value: Any) -> None:
        self._preferences[key] = value

    def get_preference(self, key: str, default: Any = None) -> Any:
        return self._preferences.get(key, default)

    # --------------------------------------------------------- task tracking

    def start_task(self, name: str) -> TaskState:
        if self._active_task and self._active_task.status == "active":
            self._active_task.status = "paused"
            self._task_history.append(self._active_task)
        task = TaskState(name=name)
        self._active_task = task
        return task

    def complete_task(self, note: str | None = None) -> None:
        if self._active_task:
            if note:
                self._active_task.add_note(note)
            self._active_task.complete()
            self._task_history.append(self._active_task)
            self._active_task = None

    def add_task_note(self, note: str) -> None:
        if self._active_task:
            self._active_task.add_note(note)

    # --------------------------------------------------------- scratchpad

    def set(self, key: str, value: Any) -> None:
        self._scratchpad[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self._scratchpad.get(key, default)

    # --------------------------------------------------------- turn counter

    def increment_turn(self) -> int:
        self._turn_count += 1
        return self._turn_count

    # --------------------------------------------------------- render

    def render(self) -> str:
        """Render current state as a compact string for the context budget."""
        lines: list[str] = []

        # Session info
        elapsed = int(time.time() - self._session_start)
        lines.append(f"session_turn={self._turn_count}  elapsed={elapsed}s")

        # User
        if self._user_id:
            who = self._user_name or self._user_id
            lines.append(f"user={who}")

        # Preferences
        if self._preferences:
            prefs = ", ".join(f"{k}={v}" for k, v in self._preferences.items())
            lines.append(f"preferences: {prefs}")

        # Active task
        if self._active_task and self._active_task.status == "active":
            notes = "; ".join(self._active_task.notes[-3:])
            task_line = f"active_task={self._active_task.name}"
            if notes:
                task_line += f"  notes: {notes}"
            lines.append(task_line)

        # Recent completed tasks
        done = [t for t in self._task_history if t.status == "done"][-3:]
        if done:
            lines.append("recent_tasks: " + ", ".join(t.name for t in done))

        # Scratchpad highlights (most recent 3 items)
        if self._scratchpad:
            items = list(self._scratchpad.items())[-3:]
            scratch = "; ".join(f"{k}={json.dumps(v)[:60]}" for k, v in items)
            lines.append(f"scratchpad: {scratch}")

        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "user_id": self._user_id,
            "user_name": self._user_name,
            "preferences": self._preferences,
            "active_task": self._active_task.name if self._active_task else None,
            "turn_count": self._turn_count,
            "scratchpad": self._scratchpad,
        }
