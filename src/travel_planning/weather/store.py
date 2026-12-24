"""SQLite persistence for weather TTL cache, seasonal tips and LLM advice cache."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from travel_planning.config import ROOT, settings


def resolve_sqlite_path() -> Path:
    if settings.weather_cache_db:
        path = Path(settings.weather_cache_db)
        return path if path.is_absolute() else ROOT / path
    url = settings.database_url
    marker = "sqlite+aiosqlite:///"
    if url.startswith(marker):
        raw = url[len(marker) :]
        if raw == ":memory:":
            return Path(":memory:")
        path = Path(raw)
        return path if path.is_absolute() else ROOT / path
    return ROOT / "travelpilot-demo.db"


@contextmanager
def open_conn():
    path = resolve_sqlite_path()
    if str(path) == ":memory:":
        conn = sqlite3.connect(":memory:", timeout=15)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_store_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS weather_cache (
            cache_key TEXT PRIMARY KEY,
            provider TEXT NOT NULL,
            kind TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            meta_json TEXT NOT NULL,
            fetched_at REAL NOT NULL,
            expires_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS seasonal_tips (
            tip_id TEXT PRIMARY KEY,
            cities_json TEXT NOT NULL,
            provinces_json TEXT NOT NULL,
            months_json TEXT NOT NULL,
            theme TEXT NOT NULL,
            category TEXT NOT NULL,
            title TEXT NOT NULL,
            advice_text TEXT NOT NULL,
            food_hint TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL,
            license TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS llm_advice_cache (
            cache_key TEXT PRIMARY KEY,
            city_name TEXT NOT NULL,
            advice_type TEXT NOT NULL,
            data_origin TEXT NOT NULL DEFAULT 'llm_experience_advice',
            payload_json TEXT NOT NULL,
            model TEXT NOT NULL,
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL
        );
        """
    )


class WeatherStore:
    def __init__(self) -> None:
        with open_conn() as conn:
            init_store_tables(conn)

    def get_cache(self, key: str, allow_stale: bool = False):
        now = time.time()
        with open_conn() as conn:
            row = conn.execute(
                "SELECT payload_json, meta_json, fetched_at, expires_at FROM weather_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if not row:
            return None
        is_stale = float(row["expires_at"]) <= now
        if is_stale and not allow_stale:
            return None
        meta = json.loads(row["meta_json"])
        meta.update(
            {
                "fetched_at_epoch": row["fetched_at"],
                "expires_at_epoch": row["expires_at"],
                "is_stale": is_stale,
            }
        )
        return json.loads(row["payload_json"]), meta

    def put_cache(
        self,
        key: str,
        provider: str,
        kind: str,
        payload: dict,
        meta: dict | None = None,
        ttl_seconds: float = 3 * 3600,
    ) -> None:
        now = time.time()
        with open_conn() as conn:
            init_store_tables(conn)
            conn.execute(
                "INSERT OR REPLACE INTO weather_cache "
                "(cache_key, provider, kind, payload_json, meta_json, fetched_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    provider,
                    kind,
                    json.dumps(payload, ensure_ascii=False),
                    json.dumps(meta or {}, ensure_ascii=False),
                    now,
                    now + ttl_seconds,
                ),
            )

    def sync_seasonal_tips(self, rows: list[dict]) -> None:
        with open_conn() as conn:
            init_store_tables(conn)
            conn.execute("DELETE FROM seasonal_tips")
            conn.executemany(
                "INSERT OR REPLACE INTO seasonal_tips "
                "(tip_id, cities_json, provinces_json, months_json, theme, category, title, advice_text, food_hint, source, license) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        r["tip_id"],
                        json.dumps(r.get("cities") or [], ensure_ascii=False),
                        json.dumps(r.get("provinces") or [], ensure_ascii=False),
                        json.dumps(r.get("months") or [], ensure_ascii=False),
                        r["theme"],
                        r.get("category") or "时令玩法",
                        r["title"],
                        r["advice_text"],
                        r.get("food_hint") or "",
                        r.get("source") or "TravelPilot 原创时令建议",
                        r.get("license") or "CC0-1.0",
                    )
                    for r in rows
                ],
            )

    def query_seasonal(
        self, city_name: str, province: str | None, months: list[int], limit: int = 8
    ) -> list[dict]:
        with open_conn() as conn:
            init_store_tables(conn)
            rows = conn.execute("SELECT * FROM seasonal_tips").fetchall()
        matched = []
        month_set = set(months)
        for row in rows:
            cities = json.loads(row["cities_json"])
            provinces = json.loads(row["provinces_json"])
            tip_months = set(json.loads(row["months_json"]))
            if not (tip_months & month_set):
                continue
            if cities and city_name not in cities:
                continue
            if provinces and province not in provinces:
                continue
            score = (
                (3 if cities else 0) + (1 if provinces else 0) + len(tip_months & month_set) * 0.2
            )
            matched.append(
                (
                    score,
                    {
                        "tip_id": row["tip_id"],
                        "title": row["title"],
                        "theme": row["theme"],
                        "category": row["category"],
                        "advice": row["advice_text"],
                        "food_hint": row["food_hint"],
                        "months": sorted(tip_months),
                        "source": row["source"],
                        "license": row["license"],
                    },
                )
            )
        matched.sort(key=lambda pair: (-pair[0], pair[1]["tip_id"]))
        return [item for _, item in matched[:limit]]

    def get_llm_advice(self, key: str) -> dict | None:
        with open_conn() as conn:
            init_store_tables(conn)
            row = conn.execute(
                "SELECT payload_json, expires_at FROM llm_advice_cache WHERE cache_key = ?", (key,)
            ).fetchone()
        if not row or float(row["expires_at"]) <= time.time():
            return None
        return json.loads(row["payload_json"])

    def put_llm_advice(
        self,
        key: str,
        city_name: str,
        advice_type: str,
        payload: dict,
        model: str,
        ttl_seconds: float,
    ) -> None:
        now = time.time()
        data = {**payload, "data_origin": "llm_experience_advice", "is_verified_fact": False}
        with open_conn() as conn:
            init_store_tables(conn)
            conn.execute(
                "INSERT OR REPLACE INTO llm_advice_cache "
                "(cache_key, city_name, advice_type, data_origin, payload_json, model, created_at, expires_at) "
                "VALUES (?, ?, ?, 'llm_experience_advice', ?, ?, ?, ?)",
                (
                    key,
                    city_name,
                    advice_type,
                    json.dumps(data, ensure_ascii=False),
                    model,
                    now,
                    now + ttl_seconds,
                ),
            )
