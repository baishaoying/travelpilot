"""Thread-safe runtime mode settings (LLM on/off + connection entry, web search on/off).

Persisted locally in `config/assistant_llm.local.json` (excluded from git).
API responses never return the raw API key, only a masked preview.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 6:
        return "****"
    return f"{key[:4]}****{key[-3:]}"


def is_local_endpoint(base_url: str) -> bool:
    b = (base_url or "").lower()
    return "127.0.0.1" in b or "localhost" in b


@dataclass
class RuntimeConfig:
    llm_enabled: bool = False
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    search_enabled: bool = False
    search_timeout: float = 10.0
    agent_mode: str = "state_machine"
    hybrid_search_enabled: bool = False


class RuntimeStore:
    def __init__(self, path: Path | None = None) -> None:
        env_path = os.environ.get("TP_RUNTIME_CONFIG", "").strip()
        default_path = (
            Path(env_path) if env_path else (ROOT / "config" / "assistant_llm.local.json")
        )
        self.path = Path(path) if path is not None else default_path
        self._lock = threading.Lock()
        self._cfg = self._load_initial()

    def _load_initial(self) -> RuntimeConfig:
        cfg = RuntimeConfig()
        # Env fallbacks for non-interactive setups
        env_key = os.environ.get("ASSISTANT_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        if env_key:
            cfg.api_key = env_key
        if os.environ.get("ASSISTANT_LLM_BASE_URL"):
            cfg.base_url = os.environ["ASSISTANT_LLM_BASE_URL"]
        if os.environ.get("ASSISTANT_LLM_MODEL"):
            cfg.model = os.environ["ASSISTANT_LLM_MODEL"]
        if os.environ.get("ASSISTANT_LLM_ENABLED", "").lower() in ("1", "true", "yes"):
            cfg.llm_enabled = True
        if os.environ.get("ASSISTANT_SEARCH_ENABLED", "").lower() in ("1", "true", "yes"):
            cfg.search_enabled = True
        env_agent = os.environ.get("ASSISTANT_AGENT_MODE", "").strip().lower()
        if env_agent in ("state_machine", "function_calling"):
            cfg.agent_mode = env_agent
        if os.environ.get("ASSISTANT_HYBRID_SEARCH", "").lower() in ("1", "true", "yes"):
            cfg.hybrid_search_enabled = True

        if self.path.is_file():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                for field in asdict(cfg):
                    if field in saved and saved[field] is not None:
                        setattr(cfg, field, saved[field])
            except (ValueError, TypeError, OSError):
                pass
        return cfg

    def _persist_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(asdict(self._cfg), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp.replace(self.path)

    def snapshot(self) -> RuntimeConfig:
        with self._lock:
            return RuntimeConfig(**asdict(self._cfg))

    def update(
        self,
        *,
        llm_enabled: bool | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        search_enabled: bool | None = None,
        search_timeout: float | None = None,
        agent_mode: str | None = None,
        hybrid_search_enabled: bool | None = None,
        clear_api_key: bool = False,
    ) -> RuntimeConfig:
        with self._lock:
            if llm_enabled is not None:
                self._cfg.llm_enabled = bool(llm_enabled)
            if search_enabled is not None:
                self._cfg.search_enabled = bool(search_enabled)
            if hybrid_search_enabled is not None:
                self._cfg.hybrid_search_enabled = bool(hybrid_search_enabled)
            if agent_mode is not None and agent_mode in ("state_machine", "function_calling"):
                self._cfg.agent_mode = agent_mode
            if clear_api_key:
                self._cfg.api_key = ""
            elif api_key is not None and api_key.strip():
                self._cfg.api_key = api_key.strip()
            if base_url is not None and base_url.strip():
                self._cfg.base_url = base_url.strip().rstrip("/")
            if model is not None and model.strip():
                self._cfg.model = model.strip()
            if search_timeout is not None:
                self._cfg.search_timeout = max(3.0, min(30.0, float(search_timeout)))
            try:
                self._persist_locked()
            except OSError:
                pass  # In-memory settings still apply for this run
            return RuntimeConfig(**asdict(self._cfg))

    def llm_ready(self) -> bool:
        cfg = self.snapshot()
        return cfg.llm_enabled and (bool(cfg.api_key) or is_local_endpoint(cfg.base_url))

    def public_dict(self) -> dict[str, Any]:
        cfg = self.snapshot()
        local = is_local_endpoint(cfg.base_url)
        return {
            "llm_enabled": cfg.llm_enabled,
            "llm_ready": self.llm_ready(),
            "base_url": cfg.base_url,
            "model": cfg.model,
            "has_api_key": bool(cfg.api_key),
            "api_key_masked": _mask_key(cfg.api_key),
            "is_local_endpoint": local,
            "search_enabled": cfg.search_enabled,
            "search_timeout": cfg.search_timeout,
            "agent_mode": cfg.agent_mode,
            "hybrid_search_enabled": cfg.hybrid_search_enabled,
        }


_STORE: RuntimeStore | None = None
_STORE_LOCK = threading.Lock()


def get_runtime() -> RuntimeStore:
    global _STORE
    if _STORE is None:
        with _STORE_LOCK:
            if _STORE is None:
                _STORE = RuntimeStore()
    return _STORE
