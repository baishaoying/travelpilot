"""Force offline runtime settings for unit tests regardless of local UI config.

Local developers may enable a real LLM (and persist it to the gitignored
`config/assistant_llm.local.json`). Unit tests must never read that file or write
dummy test keys into it. Import and call `isolate_offline_runtime()` before
importing `travel_assistant` modules in every test module.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_DONE = False


def isolate_offline_runtime() -> None:
    global _DONE
    if _DONE:
        return
    cfg_dir = Path(tempfile.mkdtemp(prefix="tp_offline_test_cfg_"))
    isolated_cfg = cfg_dir / "isolated_runtime.json"
    os.environ["TP_RUNTIME_CONFIG"] = str(isolated_cfg)
    os.environ.pop("ASSISTANT_LLM_ENABLED", None)
    os.environ.pop("ASSISTANT_AGENT_MODE", None)
    os.environ.pop("ASSISTANT_HYBRID_SEARCH", None)

    # If a runtime singleton was somehow already instantiated, point it at the
    # isolated path and reset its in-memory config to offline defaults.
    if "travel_assistant.runtime" in sys.modules:
        mod = sys.modules["travel_assistant.runtime"]
        store = mod.get_runtime()
        with store._lock:
            store.path = isolated_cfg
            store._cfg = mod.RuntimeConfig()
    _DONE = True
