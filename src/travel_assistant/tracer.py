"""Lightweight per-turn execution trace (Agent observability / trajectory debugging).

Every reply can carry a compact list of decision steps (rule route, NLU fallback,
tool calls with arguments & latency, confirmation guardrail, fallback reasons)
so the UI and tests can inspect *why* the assistant answered the way it did.
"""

from __future__ import annotations

import time
from typing import Any


class TurnTrace:
    """Collects ordered decision steps for a single user turn."""

    def __init__(self, mode: str = "state_machine", model: str = "") -> None:
        self.mode = mode
        self.model = model
        self.steps: list[dict[str, Any]] = []

    def add(self, stage: str, detail: str, **extra: Any) -> None:
        step: dict[str, Any] = {
            "stage": stage,
            "detail": str(detail),
            "at_ms": round(time.time() * 1000),
        }
        for k, v in extra.items():
            if v is not None:
                step[k] = v
        self.steps.append(step)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"mode": self.mode, "steps": self.steps}
        if self.model:
            out["model"] = self.model
        return out
