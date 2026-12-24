#!/usr/bin/env python3
"""Validate dataset integrity, line counts and license/attribution fields (stdlib only)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            assert isinstance(obj, dict), f"{path.name}:{lineno} is not a JSON object"
            rows.append(obj)
    assert rows, f"{path} is empty"
    return rows


def main() -> None:
    # 1. travel_cities
    dc = ROOT / "datasets" / "travel_cities"
    rep_c = json.loads((dc / "build_report.json").read_text(encoding="utf-8"))
    for key, fn in [
        ("cities_sha256", "cities.jsonl"),
        ("pois_sha256", "destinations_poi.jsonl"),
        ("climate_sha256", "city_monthly_climate.jsonl"),
        ("nearby_index_sha256", "city_nearby_spots.json"),
    ]:
        assert rep_c[key] == sha256_file(dc / fn), f"SHA-256 mismatch for {fn}"

    cities = load_jsonl(dc / "cities.jsonl")
    pois = load_jsonl(dc / "destinations_poi.jsonl")
    assert len(cities) == 3230, f"unexpected city count: {len(cities)}"
    assert {r.get("country") for r in cities} == {"中国"}
    for r in pois:
        if r.get("match_method") == "curated_local_catalog":
            refs = r.get("source_refs") or []
            assert refs and "CC0" in refs[0].get("license", ""), f"missing curated license: {r.get('name')}"

    # 2. travel_public_notes
    dn = ROOT / "datasets" / "travel_public_notes"
    notes = load_jsonl(dn / "public_notes.jsonl")
    rep_n = json.loads((dn / "build_report.json").read_text(encoding="utf-8"))
    assert rep_n["sha256"] == sha256_file(dn / "public_notes.jsonl")
    assert len(notes) == rep_n["total_records"]
    for r in notes:
        assert r.get("url"), "note missing url"
        if r.get("source_type") == "wikivoyage":
            assert r.get("license") == "CC BY-SA 4.0"
            assert r.get("attribution_text") and r.get("license_url")
        elif r.get("source_type") == "news_rss_meta":
            # News metadata only: must not contain article body field
            assert "body" not in r and "article_text" not in r

    # 3. travel_transit
    dt = ROOT / "datasets" / "travel_transit"
    lines = load_jsonl(dt / "transit_lines.jsonl")
    stops = load_jsonl(dt / "transit_stops.jsonl")
    rep_t = json.loads((dt / "build_report.json").read_text(encoding="utf-8"))
    assert rep_t["lines_sha256"] == sha256_file(dt / "transit_lines.jsonl")
    assert rep_t["stops_sha256"] == sha256_file(dt / "transit_stops.jsonl")
    assert len(lines) == rep_t["line_records"] and len(stops) == rep_t["stop_records"]
    for r in lines:
        assert r.get("license"), f"transit line missing license: {r.get('line_id')}"
        if r.get("license") == "CC BY-SA 4.0":
            assert r.get("source_url") and r.get("attribution_text")

    # 4. travel_weather
    tips = load_jsonl(ROOT / "datasets" / "travel_weather" / "seasonal_tips.jsonl")
    assert len(tips) == 51

    # 5. ChinaTravel subset
    ct = ROOT / "open_corpus" / "ChinaTravel"
    for fn, expected in [("easy.csv", 300), ("medium.csv", 150), ("human.csv", 154)]:
        with (ct / fn).open(encoding="utf-8") as f:
            count = sum(1 for _ in csv.DictReader(f))
        assert count == expected, f"{fn}: expected {expected} rows, got {count}"

    print("All dataset checks passed.")


if __name__ == "__main__":
    main()
