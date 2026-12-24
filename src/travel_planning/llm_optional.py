"""Optional, user-injected LLM hook.

The package never calls an external LLM by default. A caller may register a callable
``hook(template_name: str, context: dict) -> dict`` via :func:`set_llm_hook`; when no
hook is registered (or ``demo_mode`` is True), all consumers fall back to deterministic
rules.
"""

from __future__ import annotations

from collections.abc import Callable

_LLM_HOOK: Callable[[str, dict], dict | None] | None = None


def set_llm_hook(hook: Callable[[str, dict], dict | None] | None) -> None:
    global _LLM_HOOK
    _LLM_HOOK = hook


def has_llm_hook() -> bool:
    return _LLM_HOOK is not None


def invoke_json_prompt(template_name: str, context: dict, **_: object) -> tuple[dict | None, bool]:
    if _LLM_HOOK is None:
        return None, False
    try:
        res = _LLM_HOOK(template_name, context)
        return (res, True) if isinstance(res, dict) else (None, False)
    except Exception:
        return None, False
