"""Optional OpenAI-compatible LLM client.

Explicit parameters from runtime settings take precedence; environment variables
and `config/assistant_llm.env` remain supported as initial fallback values.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]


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
) -> str | None:
    env_key, env_base, env_model = llm_settings()
    key = (api_key if api_key is not None else env_key).strip()
    base = (base_url if base_url else env_base).strip().rstrip("/")
    mdl = (model if model else env_model).strip()
    # Local Ollama-compatible endpoints do not require a real API key
    if not key and ("127.0.0.1" in base or "localhost" in base):
        key = "ollama-local"
    if not key:
        return None
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": mdl,
                    **({"temperature": temperature} if temperature is not None else {}),
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return str(content).strip() if content else None
    except Exception:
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
) -> Iterator[str]:
    """Yield text deltas from an OpenAI-compatible streaming endpoint.

    Silently yields nothing on connection errors. If the upstream ignores
    `stream=True` and returns a normal JSON body, the full content is yielded once.
    """
    env_key, env_base, env_model = llm_settings()
    key = (api_key if api_key is not None else env_key).strip()
    base = (base_url if base_url else env_base).strip().rstrip("/")
    mdl = (model if model else env_model).strip()
    if not key and ("127.0.0.1" in base or "localhost" in base):
        key = "ollama-local"
    if not key:
        return
    try:
        with (
            httpx.Client(timeout=timeout) as client,
            client.stream(
                "POST",
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": mdl,
                    **({"temperature": temperature} if temperature is not None else {}),
                    "stream": True,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            ) as resp,
        ):
            resp.raise_for_status()
            ctype = (resp.headers.get("content-type") or "").lower()
            if "text/event-stream" not in ctype:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                if content:
                    yield str(content)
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
                            yield str(piece)
                except (ValueError, KeyError, TypeError):
                    continue
    except Exception:
        return
