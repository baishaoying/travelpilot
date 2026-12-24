"""Standalone configuration for the travel_planning package (no external app required)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _find_root() -> Path:
    override = (os.environ.get("TP_ROOT") or "").strip()
    if override:
        return Path(override).resolve()
    # Editable/source checkout: src/travel_planning/config.py -> repo root is parents[2]
    p = Path(__file__).resolve()
    for parent in p.parents:
        if (parent / "datasets" / "travel_cities").is_dir():
            return parent
    return Path.cwd()


ROOT = _find_root()


@dataclass
class Settings:
    """Environment-overridable settings; defaults are offline-friendly and keyless."""

    demo_mode: bool = os.environ.get("TP_DEMO_MODE", "true").lower() != "false"
    weather_http_timeout: float = float(os.environ.get("TP_WEATHER_TIMEOUT", "8.0"))
    weather_cache_db: str = os.environ.get("TP_CACHE_DB", ".cache/travelpilot_cache.db")
    database_url: str = ""
    qweather_api_host: str = os.environ.get("QWEATHER_API_HOST", "")
    qweather_jwt: str = os.environ.get("QWEATHER_JWT", "")
    qweather_key: str = os.environ.get("QWEATHER_KEY", "")
    tmap_web_key: str = os.environ.get("TMAP_WEB_KEY", "")
    llm_model: str = os.environ.get("LLM_MODEL", "")

    def llm_ready(self) -> bool:
        from travel_planning.llm_optional import has_llm_hook

        return (not self.demo_mode) and has_llm_hook()


settings = Settings()
