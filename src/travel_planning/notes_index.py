"""Lightweight in-memory loader for the open travel_public_notes JSONL corpus."""

from __future__ import annotations

import json
from types import SimpleNamespace

from travel_planning.config import ROOT

_INDEX: SimpleNamespace | None = None


def get_public_notes_index() -> SimpleNamespace:
    """Load public notes once per process and expose ``ordered_records``."""
    global _INDEX
    if _INDEX is None:
        path = ROOT / "datasets" / "travel_public_notes" / "public_notes.jsonl"
        records: list[dict] = []
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        _INDEX = SimpleNamespace(ordered_records=records)
    return _INDEX
