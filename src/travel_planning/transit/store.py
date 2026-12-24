"""SQLite persistence for public transit lines/stops (separate from weather TTL cache)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager

from travel_planning.weather.store import (
    open_conn,
)  # shared SQLite resolution (weather_cache_db or database_url)


@contextmanager
def transit_conn():
    with open_conn() as conn:
        init_transit_tables(conn)
        yield conn


def init_transit_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS transit_lines (
            line_id TEXT PRIMARY KEY,
            city TEXT NOT NULL,
            line_name TEXT NOT NULL,
            mode TEXT NOT NULL,
            direction TEXT,
            first_time TEXT,
            last_time TEXT,
            fare_text TEXT,
            fare_min_cny REAL,
            station_count INTEGER NOT NULL DEFAULT 0,
            source TEXT,
            license TEXT,
            payload_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_transit_lines_city ON transit_lines(city, mode);
        CREATE TABLE IF NOT EXISTS transit_stops (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            line_id TEXT NOT NULL,
            city TEXT NOT NULL,
            mode TEXT NOT NULL,
            seq INTEGER NOT NULL,
            name TEXT NOT NULL,
            lat REAL,
            lng REAL,
            first_time TEXT,
            last_time TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_transit_stops_city_name ON transit_stops(city, name);
        CREATE INDEX IF NOT EXISTS idx_transit_stops_line ON transit_stops(line_id, seq);
        """
    )


def sync_transit_rows(lines: list[dict], stops: list[dict]) -> dict:
    """Full-sync JSONL snapshot into SQLite tables (idempotent, replaces snapshot)."""
    with open_conn() as conn:
        init_transit_tables(conn)
        conn.execute("DELETE FROM transit_stops")
        conn.execute("DELETE FROM transit_lines")
        conn.executemany(
            "INSERT OR REPLACE INTO transit_lines "
            "(line_id, city, line_name, mode, direction, first_time, last_time, fare_text, fare_min_cny, station_count, source, license, payload_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    r["line_id"],
                    r["city"],
                    r["line_name"],
                    r["mode"],
                    r.get("direction"),
                    r.get("first_time"),
                    r.get("last_time"),
                    r.get("fare_text"),
                    r.get("fare_min_cny"),
                    int(r.get("station_count") or 0),
                    r.get("source"),
                    r.get("license"),
                    json.dumps(r, ensure_ascii=False),
                )
                for r in lines
            ],
        )
        conn.executemany(
            "INSERT INTO transit_stops "
            "(line_id, city, mode, seq, name, lat, lng, first_time, last_time) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    r["line_id"],
                    r["city"],
                    r["mode"],
                    int(r.get("seq") or 0),
                    r["name"],
                    r.get("lat"),
                    r.get("lng"),
                    r.get("first_time"),
                    r.get("last_time"),
                )
                for r in stops
            ],
        )
    return {"lines": len(lines), "stops": len(stops)}
