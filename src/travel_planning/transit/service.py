"""Public transit lookup, trip-leg hints, LLM gap advice and on-demand route proxy."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from collections import defaultdict
from functools import lru_cache

import httpx

from travel_planning.config import ROOT, settings
from travel_planning.planning.dataset import get_dataset
from travel_planning.transit.store import sync_transit_rows, transit_conn
from travel_planning.weather.store import WeatherStore

logger = logging.getLogger("travel_planning.transit.service")

LINES_JSONL = ROOT / "datasets" / "travel_transit" / "transit_lines.jsonl"
STOPS_JSONL = ROOT / "datasets" / "travel_transit" / "transit_stops.jsonl"
REPORT_JSON = ROOT / "datasets" / "travel_transit" / "build_report.json"

_SYNC_DONE = False
_ON_DEMAND_CACHE: dict[str, tuple[float, dict]] = {}  # 15-min in-memory only (never persisted)

_TMAP_PLACEHOLDERS = {"", "YOUR_TMAP_WEB_KEY", "请填写你的腾讯位置服务Key"}


@lru_cache(maxsize=1)
def load_transit_snapshot() -> tuple[tuple[dict, ...], tuple[dict, ...], dict]:
    lines = []
    stops = []
    if LINES_JSONL.exists():
        lines = [
            json.loads(line)
            for line in LINES_JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if STOPS_JSONL.exists():
        stops = [
            json.loads(line)
            for line in STOPS_JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    report = {}
    if REPORT_JSON.exists():
        try:
            report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
        except ValueError:
            report = {}
    return tuple(lines), tuple(stops), report


def ensure_sqlite_synced(force: bool = False) -> dict:
    """Sync JSONL snapshot into SQLite once per process (or on demand)."""
    global _SYNC_DONE
    lines, stops, report = load_transit_snapshot()
    if _SYNC_DONE and not force:
        with transit_conn() as conn:
            n = conn.execute("SELECT COUNT(*) FROM transit_lines").fetchone()[0]
        if n == len(lines):
            return {"synced": False, "lines": n, "stops": len(stops)}
    res = sync_transit_rows(list(lines), list(stops))
    _SYNC_DONE = True
    return {"synced": True, **res, "cities": report.get("city_count")}


@lru_cache(maxsize=1)
def _index_by_city() -> dict[str, list[dict]]:
    lines, _, _ = load_transit_snapshot()
    idx: dict[str, list[dict]] = defaultdict(list)
    for line in lines:
        idx[line["city"]].append(line)
    return dict(idx)


@lru_cache(maxsize=64)
def _coord_grid_for_city(city: str) -> tuple[dict[tuple[int, int], list[tuple]], int]:
    """Grid bucket (0.02 deg) of (lat, lng, stop_name, line_dict, seq) for nearby lookup."""
    grid: dict[tuple[int, int], list[tuple]] = defaultdict(list)
    count = 0
    for line in _index_by_city().get(city, []):
        for st in line.get("stations") or []:
            lat, lng = st.get("lat"), st.get("lng")
            if lat is None or lng is None:
                continue
            key = (int(lat / 0.02), int(lng / 0.02))
            grid[key].append(
                (float(lat), float(lng), st["name"], line["line_id"], int(st.get("seq") or 1))
            )
            count += 1
    return dict(grid), count


def _haversine_km(a_lat: float, a_lng: float, b_lat: float, b_lng: float) -> float:
    rad = math.pi / 180.0
    dlat, dlng = (b_lat - a_lat) * rad, (b_lng - a_lng) * rad
    x = (
        math.sin(dlat / 2) ** 2
        + math.cos(a_lat * rad) * math.cos(b_lat * rad) * math.sin(dlng / 2) ** 2
    )
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(x)))


def _resolve_city(city_name: str) -> tuple[str, bool]:
    ds = get_dataset()
    canonical = ds.resolve_name(city_name) or city_name
    idx = _index_by_city()
    if canonical in idx:
        return canonical, True
    bare = re.sub(r"(市|地区|自治州)$", "", canonical or "")
    if bare in idx:
        return bare, True
    return canonical, False


def city_transit_summary(city_name: str, sample_limit: int = 8) -> dict:
    canonical, covered = _resolve_city(city_name)
    _, _, report = load_transit_snapshot()
    summary = {
        "city": canonical,
        "covered_static": covered,
        "supported_city_count": report.get("city_count", 0),
        "cities_with_static_lines": report.get("cities_covered") or [],
        "on_demand_map_supported": True,
        "on_demand_engine": "腾讯地图 TMap.service.Transit（前端按需查询、不永久落库）",
        "coordinate_system": "GCJ-02",
        "sources": [
            {
                "text": "北京市交通委员会出行数据下载（政府开放数据，无条件开放）",
                "url": "https://service.jtw.beijing.gov.cn/cxsjxz/",
            },
            {
                "text": "Wikidata 线站关系（CC0-1.0，经 QLever 查询）",
                "url": "https://www.wikidata.org/",
            },
            {
                "text": "中文维基百科轨道交通条目（CC BY-SA 4.0，按记录署名与链接）",
                "url": "https://zh.wikipedia.org/",
            },
        ],
        "fare_policy_links": [
            "https://fgw.beijing.gov.cn/fgwzwgk/2024zcwj/bwqtwj/201912/t20191226_3725389.htm",
            "https://www.beijing.gov.cn/fwcj/jiage/jtfw1/65c1e87611a82834a8639630.html",
        ],
    }
    if not covered:
        summary.update(
            {
                "bus_line_records": 0,
                "metro_line_records": 0,
                "first_last_time_records": 0,
                "fare_text_records": 0,
                "sample_metro_lines": [],
                "summary_text": (
                    f"「{canonical}」不在静态公交线库 {report.get('city_count', 29)} 个重点城市内，"
                    "未编造本地公交线表；可在下方「公共交通参考」卡片中点击「换乘查询与筛选」按需查询方案（含首末班、票价与经停站）。"
                ),
            }
        )
        return summary

    city_lines = _index_by_city()[canonical]
    bus = [ln for ln in city_lines if ln["mode"] == "bus"]
    metro = [ln for ln in city_lines if ln["mode"] == "metro"]
    # Deduplicate metro lines by (line_name, direction) keeping richest stop list.
    best_metro: dict[str, dict] = {}
    for m in sorted(metro, key=lambda x: -int(x.get("station_count") or 0)):
        key = f"{m['line_name']}|{m.get('direction')}"
        best_metro.setdefault(key, m)
    uniq_metro = list(best_metro.values())
    metro_names = list(dict.fromkeys(m["line_name"] for m in uniq_metro))
    fare_policies = []
    for ln in city_lines:
        if ln.get("fare_text") and ln["fare_text"] not in fare_policies:
            fare_policies.append(ln["fare_text"])
    sample_metro = []
    for m in uniq_metro[:sample_limit]:
        sample_metro.append(
            {
                "line_id": m["line_id"],
                "line_name": m["line_name"],
                "direction": m.get("direction"),
                "first_time": m.get("first_time"),
                "last_time": m.get("last_time"),
                "origin_first_time": m.get("origin_first_time"),
                "station_count": m.get("station_count"),
                "first_stops": (m.get("stops") or [])[:6],
                "fare_text": m.get("fare_text"),
                "source_url": m.get("source_url"),
                "license": m.get("license"),
                "attribution_text": m.get("attribution_text"),
            }
        )
    n_time = sum(1 for ln in city_lines if ln.get("first_time"))
    summary.update(
        {
            "bus_line_records": len(bus),
            "metro_line_records": len(uniq_metro),
            "metro_line_names": metro_names[:30],
            "first_last_time_records": n_time,
            "fare_text_records": sum(1 for ln in city_lines if ln.get("fare_text")),
            "fare_policies": fare_policies,
            "sample_metro_lines": sample_metro,
            "coord_stops_available": _coord_grid_for_city(canonical)[1],
            "licenses_present": sorted(
                {ln.get("license") for ln in city_lines if ln.get("license")}
            ),
            "attribution_examples": [
                {
                    "text": ln.get("attribution_text") or ln.get("source"),
                    "url": ln.get("source_url"),
                    "license": ln.get("license"),
                }
                for ln in city_lines[:3]
            ],
            "summary_text": (
                f"已收录「{canonical}」静态公共交通线路记录 {len(city_lines)} 条"
                f"（公交方向记录 {len(bus)} 条、地铁线路方向记录 {len(uniq_metro)} 条，涉及 {len(metro_names)} 条地铁线名）；"
                + (
                    f"其中 {n_time} 条含官方首末班时刻。"
                    if n_time
                    else "该来源不含逐线首末班时刻，已用 null 如实标记。"
                )
            ),
            "timetable_limitations": [
                "静态库仅含公开开放字段；未公开的首末班或票价保持 null，由地图按需换乘补全。",
                "北京公交官方开放表只有线路与有序站点，无首末班与坐标字段。",
                "地铁首末班可能因节假日/延时运营调整，出行当日请核对车站公告。",
            ],
        }
    )
    return summary


def transit_hint_for_location(city_name: str, lat: float, lng: float, max_km: float = 2.5) -> dict:
    canonical, covered = _resolve_city(city_name)
    if not covered:
        return {
            "available": False,
            "note": "该城市不在静态线库中；可在下方「公共交通参考」卡片内使用按需公交换乘查询。",
        }
    grid, total_coords = _coord_grid_for_city(canonical)
    if not total_coords:
        return {
            "available": False,
            "note": "该城市公开线表不含站点坐标；建议在地图上选中上下车点后用按需换乘查询。",
        }
    gx, gy = int(lat / 0.02), int(lng / 0.02)
    candidates = []
    radius = max(1, int(math.ceil(max_km / 2.2)))
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for row in grid.get((gx + dx, gy + dy), []):
                s_lat, s_lng, s_name, line_id, seq = row
                d = _haversine_km(lat, lng, s_lat, s_lng)
                if d <= max_km:
                    candidates.append((d, s_name, line_id, seq))
    candidates.sort(key=lambda x: (x[0], x[2], x[3]))
    by_line: dict[str, tuple[float, str, int]] = {}
    station_min_d: dict[str, float] = {}
    for d, s_name, line_id, seq in candidates:
        station_min_d[s_name] = min(station_min_d.get(s_name, 999.0), d)
        if line_id not in by_line or d < by_line[line_id][0]:
            by_line[line_id] = (d, s_name, seq)
    if not by_line:
        return {
            "available": False,
            "note": f"周边 {max_km}km 内未匹配到带公开坐标的地铁站点，可步行至主干路公交或使用地图按需换乘。",
        }
    line_map = {ln["line_id"]: ln for ln in _index_by_city()[canonical]}
    lines_out = []
    for line_id, (d, s_name, seq) in sorted(by_line.items(), key=lambda kv: kv[1][0])[:3]:
        ln = line_map[line_id]
        sts = ln.get("stations") or []
        nearby_names = []
        for st in sts[max(0, seq - 2) : min(len(sts), seq + 1)]:
            if st.get("lat") is not None:
                sd = _haversine_km(lat, lng, st["lat"], st["lng"])
                if sd <= 2.5 and st["name"] not in nearby_names:
                    nearby_names.append(st["name"])
        lines_out.append(
            {
                "line_id": line_id,
                "line_name": ln["line_name"],
                "mode": ln["mode"],
                "direction": ln.get("direction"),
                "nearest_station": s_name,
                "station_distance_km": round(d, 2),
                "nearby_stations": nearby_names[:4],
                "first_time": ln.get("first_time"),
                "last_time": ln.get("last_time"),
                "fare_text": ln.get("fare_text"),
                "timetable_note": ln.get("timetable_note"),
                "license": ln.get("license"),
                "source_url": ln.get("source_url"),
            }
        )
    nearest = lines_out[0]
    return {
        "available": True,
        "nearest_station": nearest["nearest_station"],
        "nearest_distance_km": nearest["station_distance_km"],
        "nearby_stations": sorted(
            [s for s, dd in station_min_d.items() if dd <= max_km], key=lambda s: station_min_d[s]
        )[:6],
        "candidate_lines": lines_out,
        "tip_text": (
            f"步行约 {nearest['station_distance_km']:.1f}km 可达「{nearest['nearest_station']}」一带站点"
            f"（{lines_out[0]['line_name']} 等 {len(lines_out)} 条线路方向可选）；具体换乘与票价请结合地图按需公交方案确认。"
        ),
        "source_note": "站点坐标来自 Wikidata（CC0-1.0，WGS-84 已转 GCJ-02），静态参考非导航路径；维基百科来源站点因无公开坐标不纳入距离推算。",
    }


def attach_transit_to_plan(plan: dict, allow_network: bool = False) -> dict:
    """Attach public transit summary, per-item hints and leg notes without network calls."""
    city = (plan.get("request") or {}).get("target_city") or ""
    summary = city_transit_summary(city)
    plan["public_transit"] = summary
    summary_city = summary.get("city") or city
    for day in plan.get("days") or []:
        for item in day.get("items") or []:
            if item.get("lat") is None or item.get("lng") is None:
                continue
            item["transit_hint"] = transit_hint_for_location(summary_city, item["lat"], item["lng"])
        for leg in day.get("legs") or []:
            km = float(leg.get("distance_km") or 0)
            if km <= 1.2:
                leg["transit_suggestion"] = "短途距离较近，天气晴好可步行或骑行接驳。"
            else:
                leg["transit_suggestion"] = (
                    "建议优先查询地铁/公交接驳（可在下方「公共交通参考」卡片内按需查询首末班与票价）。"
                )
    return plan


def llm_transit_gap_advice(
    city_name: str, use_llm: bool = True, store: WeatherStore | None = None
) -> dict:
    """Get LLM experience advice for transit data gaps; stored ONLY in llm_advice_cache."""
    canonical, covered = _resolve_city(city_name)
    summary = city_transit_summary(canonical)
    base = {
        "city": canonical,
        "data_origin": "llm_experience_advice",
        "is_verified_fact": False,
        "badge": "AI 出行经验参考（非公开静态事实，非实时到站信息）",
        "covered_static": covered,
        "llm_used": False,
        "from_cache": False,
        "advice_text": "优先使用地铁主干线串联景点；早晚高峰（7:30–9:30、17:30–19:00）核心商圈换乘拥挤，留出 20–30 分钟余量。",
        "query_tips": [
            "在地图公共交通模式直接输入起点与终点查询换乘方案",
            "核对首末班车时间以免错过末班车",
        ],
        "fare_habit_note": "多数城市公交支持交通联合卡、NFC 或乘车码，票价以当地官方与地图查询为准。",
        "last_bus_reminder": "晚间游览建议 21:00 前开始返程，偏远景区末班车可能较早收班。",
    }
    if not use_llm or settings.demo_mode or not settings.llm_ready():
        return base
    store = store or WeatherStore()
    cov_key_src = f"{summary.get('bus_line_records')}:{summary.get('metro_line_records')}:{summary.get('first_last_time_records')}"
    key = "transit_gap:" + hashlib.sha1(f"{canonical}:{cov_key_src}:v1".encode()).hexdigest()
    cached = store.get_llm_advice(key)
    if cached is not None:
        return {**base, **cached, "from_cache": True, "llm_used": True}

    from travel_planning.llm_optional import invoke_json_prompt

    cov_payload = {
        "city": canonical,
        "bus_line_records": summary.get("bus_line_records"),
        "metro_line_records": summary.get("metro_line_records"),
        "first_last_time_records": summary.get("first_last_time_records"),
        "fare_text_records": summary.get("fare_text_records"),
        "timetable_limitations": summary.get("timetable_limitations")
        or summary.get("summary_text"),
    }
    res, used = invoke_json_prompt(
        "transit_gap_advice",
        {"city": canonical, "coverage_json": json.dumps(cov_payload, ensure_ascii=False)},
    )
    if not (used and isinstance(res, dict)):
        return base
    text = str(res.get("advice_text") or "").strip()
    # Guardrail: reject strings asserting exact bus schedule times (never presented as verified fact).
    text = re.sub(
        r"[^。！？\n]*(?:\d+\s*路|\d+\s*号线)[^。！？\n]*\d{1,2}:\d{2}[^。！？\n]*[。！？]?",
        "",
        text,
    ).strip()
    if not text:
        text = base["advice_text"]
    payload = {
        "advice_text": text[:360],
        "query_tips": [s for s in (res.get("query_tips") or []) if isinstance(s, str)][:4]
        or base["query_tips"],
        "fare_habit_note": str(res.get("fare_habit_note") or base["fare_habit_note"])[:180],
        "last_bus_reminder": str(res.get("last_bus_reminder") or base["last_bus_reminder"])[:160],
    }
    store.put_llm_advice(
        key, canonical, "transit_gap", payload, settings.llm_model, ttl_seconds=7 * 24 * 3600
    )
    return {**base, **payload, "llm_used": True, "from_cache": False}


def extract_transit_from_public_text(
    city: str, source_url: str, source_text: str, use_llm: bool = True
) -> dict:
    """Extract transit facts from public text with strict verbatim evidence verification.

    Verified items are returned to caller; they are NEVER auto-written to the static
    ``transit_lines.jsonl`` snapshot by this runtime function.
    """
    from travel_planning.llm_optional import invoke_json_prompt

    extracted = None
    llm_used = False
    if use_llm and settings.llm_ready() and not settings.demo_mode:
        extracted, llm_used = invoke_json_prompt(
            "transit_public_extract",
            {"city": city, "source_url": source_url, "source_text": source_text[:6000]},
        )
    items = []
    dropped = 0
    raw_lines = (extracted or {}).get("lines") if isinstance(extracted, dict) else None
    if isinstance(raw_lines, list):
        for row in raw_lines:
            if not isinstance(row, dict):
                dropped += 1
                continue
            lname = str(row.get("line_name") or "").strip()
            if not lname or lname not in source_text:
                dropped += 1
                continue
            ft, lt = row.get("first_time"), row.get("last_time")
            if ft and str(ft) not in source_text:
                dropped += 1
                continue
            if lt and str(lt) not in source_text:
                dropped += 1
                continue
            stops_in = [str(s).strip() for s in (row.get("stops") or []) if isinstance(s, str)]
            stops_ok = [s for s in stops_in if s in source_text]
            if stops_in and not stops_ok:
                dropped += 1
                continue
            items.append(
                {
                    "line_name": lname,
                    "mode": row.get("mode") or "bus",
                    "direction": row.get("direction"),
                    "first_time": ft if ft and str(ft) in source_text else None,
                    "last_time": lt if lt and str(lt) in source_text else None,
                    "fare_text": row.get("fare_text")
                    if row.get("fare_text") and str(row.get("fare_text")) in source_text
                    else None,
                    "stops": stops_ok,
                    "source_url": source_url,
                    "evidence_verified": True,
                }
            )
    return {
        "city": city,
        "source_url": source_url,
        "llm_used": llm_used,
        "verified_lines": items,
        "dropped_unverified": dropped,
        "note": "所有时间、票价文本与站名均须逐字出现在公开原文中；未通过回查的字段已丢弃或置 null。",
    }


def backend_transit_route(
    from_lat: float, from_lng: float, to_lat: float, to_lng: float, city: str = ""
) -> dict:
    """On-demand transit route proxy using Tencent WebService (only when Key configured).

    Responses are cached ONLY in a 15-minute process memory dict (never written to
    datasets or SQLite permanent tables) in compliance with Tencent LBS terms.
    """
    key = (settings.tmap_web_key or "").strip()
    if settings.demo_mode or key in _TMAP_PLACEHOLDERS:
        return {
            "source": "proxy_only",
            "on_demand_available": False,
            "use_frontend_tmap_service": True,
            "message": "后端未配置 TMAP_WEB_KEY（演示模式仅走前端 _TMapSecurityConfig 代理）。请使用页面地图的「公共交通」按需换乘面板。",
        }
    cache_key = f"{from_lat:.4f},{from_lng:.4f}->{to_lat:.4f},{to_lng:.4f}:{city}"
    now = time.time()
    if cache_key in _ON_DEMAND_CACHE:
        exp, val = _ON_DEMAND_CACHE[cache_key]
        if exp > now:
            return {**val, "cached_in_memory": True}
    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(
                "https://apis.map.qq.com/ws/direction/v1/transit/",
                params={
                    "from": f"{from_lat:.6f},{from_lng:.6f}",
                    "to": f"{to_lat:.6f},{to_lng:.6f}",
                    "policy": "LEAST_TIME",
                    "output": "json",
                    "key": key,
                },
            )
            data = resp.json()
        if data.get("status") != 0:
            raise RuntimeError(f"TMap status={data.get('status')}: {data.get('message')}")
        routes = []
        for route in (data.get("result") or {}).get("routes", [])[:4]:
            steps_summary = []
            for step in route.get("steps", [])[:8]:
                step_type = step.get("type")
                line = (
                    ((step.get("lines") or [{}])[0])
                    if isinstance(step.get("lines"), list) and step["lines"]
                    else {}
                )
                st = line.get("start_time")
                en = line.get("end_time")
                steps_summary.append(
                    {
                        "type": "公交/地铁"
                        if step_type in (1, 2, 3) or line
                        else ("步行" if step_type == 0 else str(step_type)),
                        "line": line.get("title"),
                        "start_time": st,
                        "end_time": en,
                        "station_count": step.get("station_count")
                        or (step.get("stations") and len(step["stations"])),
                        "geton": (step.get("geton") or {}).get("title")
                        if isinstance(step.get("geton"), dict)
                        else step.get("geton"),
                        "getoff": (step.get("getoff") or {}).get("title")
                        if isinstance(step.get("getoff"), dict)
                        else step.get("getoff"),
                    }
                )
            routes.append(
                {
                    "duration_min": round(float(route.get("duration") or 0) / 60),
                    "distance_km": round(float(route.get("distance") or 0) / 1000, 2),
                    "price_cny": (
                        round(float(route["price"]) / 100, 1)
                        if route.get("price") is not None
                        else None
                    ),
                    "walking_distance_m": route.get("walking_distance"),
                    "steps": steps_summary,
                }
            )
        result = {
            "source": "tmap_webservice_ondemand",
            "on_demand_available": True,
            "use_frontend_tmap_service": True,
            "cached_in_memory": False,
            "retention_note": "按需结果仅内存缓存 15 分钟，不写入永久数据集（遵守腾讯位置服务条款）。",
            "routes": routes,
        }
        _ON_DEMAND_CACHE[cache_key] = (now + 900, result)
        return result
    except Exception as exc:
        logger.warning("Backend on-demand transit failed: %s", exc)
        return {
            "source": "error_fallback",
            "on_demand_available": False,
            "use_frontend_tmap_service": True,
            "message": f"后端按需公交查询暂不可用（{type(exc).__name__}），请使用地图前端 TMap.service.Transit 或参考静态线路。",
        }
