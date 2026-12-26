"""Optional OpenAI-compatible LLM client.

Explicit parameters from runtime settings take precedence; environment variables
and `config/assistant_llm.env` remain supported as initial fallback values.

Network resilience:
- Reuses a module-level keep-alive `httpx.Client` instead of a new TCP/TLS handshake
  per tool round.
- Splits connect/write/pool/read timeouts (connect is capped at 5s by default so a
  dead local endpoint cannot hang a turn for 45s).
- Retries transient connect/pool failures and HTTP 429/5xx with bounded exponential
  backoff + jitter (never retries deterministic 4xx or read timeouts).
- Per-base circuit breaker trips after consecutive failures and fast-fails for a
  cooldown window; `bypass_circuit=True` lets settings "test connection" still probe.
"""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)

LLM_MAX_RETRIES = 2  # retries after the initial attempt for transient failures only
CIRCUIT_FAILURE_THRESHOLD = 3
CIRCUIT_COOLDOWN_S = 60.0
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})

_SHARED_CLIENT: httpx.Client | None = None
_CLIENT_LOCK = threading.Lock()
_BREAKER_LOCK = threading.Lock()
_BREAKERS: dict[str, dict[str, float]] = {}


def _get_client() -> httpx.Client:
    global _SHARED_CLIENT
    if _SHARED_CLIENT is None:
        with _CLIENT_LOCK:
            if _SHARED_CLIENT is None:
                _SHARED_CLIENT = httpx.Client(
                    limits=httpx.Limits(max_connections=32, max_keepalive_connections=16)
                )
    return _SHARED_CLIENT


def _timeout_config(timeout: float) -> httpx.Timeout:
    connect = min(5.0, max(1.0, float(timeout)))
    write = min(15.0, max(1.0, float(timeout)))
    return httpx.Timeout(float(timeout), connect=connect, write=write, pool=5.0)


def _circuit_remaining(base: str) -> float:
    with _BREAKER_LOCK:
        st = _BREAKERS.get(base)
        if not st:
            return 0.0
        return max(0.0, float(st.get("open_until", 0.0)) - time.monotonic())


def _record_llm_result(base: str, ok: bool) -> None:
    with _BREAKER_LOCK:
        st = _BREAKERS.setdefault(base, {"failures": 0.0, "open_until": 0.0})
        if ok:
            st["failures"] = 0.0
            st["open_until"] = 0.0
            return
        st["failures"] = float(st.get("failures", 0.0)) + 1.0
        if st["failures"] >= CIRCUIT_FAILURE_THRESHOLD:
            newly_open = time.monotonic() >= st.get("open_until", 0.0)
            st["open_until"] = time.monotonic() + CIRCUIT_COOLDOWN_S
            if newly_open:
                logger.warning(
                    "LLM circuit breaker opened for %s (cooldown %.0fs after %d consecutive failures)",
                    base,
                    CIRCUIT_COOLDOWN_S,
                    int(st["failures"]),
                )


def reset_llm_circuit_breakers(base: str | None = None) -> None:
    """Reset circuit breaker state (all bases, or one specific base URL)."""
    with _BREAKER_LOCK:
        if base is None:
            _BREAKERS.clear()
        else:
            _BREAKERS.pop(base, None)


def _retry_after_seconds(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.0, min(5.0, float(raw.strip())))
    except ValueError:
        return None


def _backoff_seconds(attempt: int, retry_after: float | None) -> float:
    if retry_after is not None:
        return retry_after
    return min(4.0, (0.4 * (2**attempt)) + random.uniform(0.05, 0.2))


def _sleep_backoff(seconds: float) -> None:
    time.sleep(seconds)


def _post_nonstream(base: str, body: dict[str, Any], key: str, timeout: float) -> httpx.Response:
    client = _get_client()
    headers = {"Authorization": f"Bearer {key}"}
    url = f"{base}/chat/completions"
    for attempt in range(LLM_MAX_RETRIES + 1):
        try:
            resp = client.post(url, headers=headers, json=body, timeout=_timeout_config(timeout))
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            if attempt >= LLM_MAX_RETRIES:
                raise
            delay = _backoff_seconds(attempt, None)
            logger.info(
                "LLM connect/pool error (%s), retry %d after %.2fs",
                type(exc).__name__,
                attempt + 1,
                delay,
            )
            _sleep_backoff(delay)
            continue
        if resp.status_code in _RETRYABLE_STATUSES and attempt < LLM_MAX_RETRIES:
            delay = _backoff_seconds(attempt, _retry_after_seconds(resp))
            logger.info("LLM HTTP %s, retry %d after %.2fs", resp.status_code, attempt + 1, delay)
            resp.close()
            _sleep_backoff(delay)
            continue
        resp.raise_for_status()
        return resp
    raise RuntimeError("unreachable retry loop exit")


@contextmanager
def _open_stream(
    base: str, body: dict[str, Any], key: str, timeout: float
) -> Iterator[httpx.Response]:
    """Open a streaming POST, retrying only before response headers are accepted."""
    client = _get_client()
    headers = {"Authorization": f"Bearer {key}"}
    url = f"{base}/chat/completions"
    tcfg = _timeout_config(timeout)
    for attempt in range(LLM_MAX_RETRIES + 1):
        cm = client.stream("POST", url, headers=headers, json=body, timeout=tcfg)
        try:
            resp = cm.__enter__()
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            cm.__exit__(None, None, None)
            if attempt >= LLM_MAX_RETRIES:
                raise
            delay = _backoff_seconds(attempt, None)
            logger.info(
                "LLM stream connect error (%s), retry after %.2fs", type(exc).__name__, delay
            )
            _sleep_backoff(delay)
            continue
        if resp.status_code in _RETRYABLE_STATUSES and attempt < LLM_MAX_RETRIES:
            delay = _backoff_seconds(attempt, _retry_after_seconds(resp))
            cm.__exit__(None, None, None)
            _sleep_backoff(delay)
            continue
        try:
            resp.raise_for_status()
            yield resp
        except BaseException as exc:
            cm.__exit__(type(exc), exc, exc.__traceback__)
            raise
        else:
            cm.__exit__(None, None, None)
        return


def _resolve_credentials(
    api_key: str | None, base_url: str | None, model: str | None
) -> tuple[str, str, str]:
    env_key, env_base, env_model = llm_settings()
    key = (api_key if api_key is not None else env_key).strip()
    base = (base_url if base_url else env_base).strip().rstrip("/")
    mdl = (model if model else env_model).strip()
    if not key and ("127.0.0.1" in base or "localhost" in base):
        key = "ollama-local"
    return key, base, mdl


def _load_env_file() -> None:
    env_file = ROOT / "config" / "assistant_llm.env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def llm_settings() -> tuple[str, str, str]:
    _load_env_file()
    key = (
        os.environ.get("ASSISTANT_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    ).strip()
    base = (
        (
            os.environ.get("ASSISTANT_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        )
        .strip()
        .rstrip("/")
    )
    model = os.environ.get("ASSISTANT_LLM_MODEL") or "gpt-4o-mini"
    return key, base, model


def llm_available() -> bool:
    return bool(llm_settings()[0])


def chat_completion(
    system_prompt: str,
    user_prompt: str,
    timeout: float = 45.0,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    bypass_circuit: bool = False,
) -> str | None:
    key, base, mdl = _resolve_credentials(api_key, base_url, model)
    if not key:
        return None
    if not bypass_circuit and _circuit_remaining(base) > 0:
        logger.info("LLM circuit open for %s, fast-fallback without network call", base)
        return None
    body: dict[str, Any] = {
        "model": mdl,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if temperature is not None:
        body["temperature"] = temperature
    try:
        resp = _post_nonstream(base, body, key, timeout)
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        _record_llm_result(base, True)
        return str(content).strip() if content else None
    except Exception as exc:
        _record_llm_result(base, False)
        logger.warning("LLM chat_completion failed (%s/%s): %s", base, mdl, type(exc).__name__)
        return None


def chat_completion_stream(
    system_prompt: str,
    user_prompt: str,
    timeout: float = 45.0,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    bypass_circuit: bool = False,
) -> Iterator[str]:
    """Yield text deltas from an OpenAI-compatible streaming endpoint.

    Silently yields nothing on connection errors. If the upstream ignores
    `stream=True` and returns a normal JSON body, the full content is yielded once.
    """
    key, base, mdl = _resolve_credentials(api_key, base_url, model)
    if not key:
        return
    if not bypass_circuit and _circuit_remaining(base) > 0:
        logger.info("LLM circuit open for %s, skip stream call", base)
        return
    body: dict[str, Any] = {
        "model": mdl,
        "stream": True,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if temperature is not None:
        body["temperature"] = temperature
    chunks = 0
    stream_ok = False
    try:
        with _open_stream(base, body, key, timeout) as resp:
            ctype = (resp.headers.get("content-type") or "").lower()
            if "text/event-stream" not in ctype:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                if content:
                    chunks += 1
                    yield str(content)
                stream_ok = True
                return
            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                    choices = obj.get("choices") or []
                    if choices:
                        piece = (choices[0].get("delta") or {}).get("content")
                        if piece:
                            chunks += 1
                            yield str(piece)
                except (ValueError, KeyError, TypeError):
                    continue
            stream_ok = True
    except Exception as exc:
        logger.warning(
            "LLM chat_completion_stream failed after %d chunks (%s): %s",
            chunks,
            base,
            type(exc).__name__,
        )
    finally:
        # Mid-stream drops with partial output are incomplete upstream responses;
        # do not trip breaker on clean completion only.
        _record_llm_result(base, stream_ok or chunks > 0)


def chat_completion_tools(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    timeout: float = 45.0,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    bypass_circuit: bool = False,
) -> dict[str, Any] | None:
    """Call an OpenAI-compatible endpoint with native `tools` (Function Calling).

    Returns {"content": str, "tool_calls": [...]} or None on network errors / endpoints
    that reject the `tools` parameter (HTTP 400 etc.).
    Never sends `temperature` so strict reasoning/Kimi models remain compatible.
    """
    key, base, mdl = _resolve_credentials(api_key, base_url, model)
    if not key:
        return None
    if not bypass_circuit and _circuit_remaining(base) > 0:
        logger.info("LLM circuit open for %s, skip FC call", base)
        return None
    body = {
        "model": mdl,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
    }
    try:
        resp = _post_nonstream(base, body, key, timeout)
        msg = resp.json()["choices"][0]["message"]
        calls: list[dict[str, Any]] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except (ValueError, TypeError):
                args = {}
            if not isinstance(args, dict):
                args = {}
            calls.append(
                {
                    "id": str(tc.get("id") or f"call_{len(calls)}"),
                    "name": str(fn.get("name") or ""),
                    "arguments": args,
                    "raw_arguments": (
                        raw_args
                        if isinstance(raw_args, str)
                        else json.dumps(raw_args, ensure_ascii=False)
                    ),
                }
            )
        content = msg.get("content")
        _record_llm_result(base, True)
        return {"content": str(content) if content else "", "tool_calls": calls}
    except Exception as exc:
        _record_llm_result(base, False)
        logger.warning(
            "LLM chat_completion_tools failed (%s/%s): %s", base, mdl, type(exc).__name__
        )
        return None


def chat_completion_messages_stream(
    messages: list[dict[str, Any]],
    timeout: float = 45.0,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    bypass_circuit: bool = False,
) -> Iterator[str]:
    """Stream a chat completion from a full multi-turn `messages` list (incl. tool outputs)."""
    key, base, mdl = _resolve_credentials(api_key, base_url, model)
    if not key:
        return
    if not bypass_circuit and _circuit_remaining(base) > 0:
        logger.info("LLM circuit open for %s, skip messages stream", base)
        return
    body = {"model": mdl, "messages": messages, "stream": True}
    chunks = 0
    stream_ok = False
    try:
        with _open_stream(base, body, key, timeout) as resp:
            ctype = (resp.headers.get("content-type") or "").lower()
            if "text/event-stream" not in ctype:
                content = resp.json()["choices"][0]["message"].get("content")
                if content:
                    chunks += 1
                    yield str(content)
                stream_ok = True
                return
            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                    choices = obj.get("choices") or []
                    if choices:
                        piece = (choices[0].get("delta") or {}).get("content")
                        if piece:
                            chunks += 1
                            yield str(piece)
                except (ValueError, KeyError, TypeError):
                    continue
            stream_ok = True
    except Exception as exc:
        logger.warning(
            "LLM chat_completion_messages_stream interrupted after %d chunks (%s): %s",
            chunks,
            base,
            type(exc).__name__,
        )
    finally:
        _record_llm_result(base, stream_ok or chunks > 0)
