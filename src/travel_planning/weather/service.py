"""High-level trip weather & seasonal advice assembly with honest fallback."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

from travel_planning.config import ROOT, settings
from travel_planning.llm_optional import invoke_json_prompt
from travel_planning.planning.dataset import get_dataset
from travel_planning.weather.providers import OpenMeteoProvider, QWeatherProvider
from travel_planning.weather.rules import (
    climate_normal_day,
    clothing_advice,
    safety_notes_for_day,
    umbrella_advice,
)
from travel_planning.weather.store import WeatherStore

logger = logging.getLogger("travel_planning.weather.service")
SEASONAL_JSONL = ROOT / "datasets" / "travel_weather" / "seasonal_tips.jsonl"
_STORE: WeatherStore | None = None


def get_store() -> WeatherStore:
    global _STORE
    if _STORE is None:
        store = WeatherStore()
        rows = load_seasonal_rows()
        if rows:
            try:
                store.sync_seasonal_tips(rows)
            except Exception as exc:  # Read-only FS still serves tips in memory.
                logger.warning("seasonal tips DB sync skipped: %s", exc)
        _STORE = store
    return _STORE


@lru_cache(maxsize=1)
def load_seasonal_rows() -> list[dict]:
    if not SEASONAL_JSONL.exists():
        return []
    rows = []
    for line in SEASONAL_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def today_cn() -> date:
    try:
        return datetime.now(ZoneInfo("Asia/Shanghai")).date()
    except Exception:
        return date.today()


def _build_day_advice(day_weather: dict, elevation_m: float | None = None) -> dict:
    if day_weather.get("basis") == "climate_normal":
        day_weather["safety_notes"] = []
        if elevation_m and elevation_m >= 2000:
            day_weather["safety_notes"] = [
                f"目的地海拔约 {elevation_m:.0f}m，高原昼夜温差与紫外线强于平原，注意防晒与循序渐进适应"
            ]
        return day_weather
    tmin = day_weather.get("temp_min")
    tmax = day_weather.get("temp_max")
    clothing = clothing_advice(
        tmin if tmin is not None else 15.0,
        tmax if tmax is not None else 20.0,
        day_weather.get("feels_min"),
        day_weather.get("feels_max"),
        day_weather.get("wind_max_kmh"),
        day_weather.get("precip_sum_mm"),
        day_weather.get("uv_max"),
        snow=(int(day_weather.get("weather_code") or 0) in {71, 73, 75, 77, 85, 86}),
    )
    umbrella = umbrella_advice(
        day_weather.get("pop_max"),
        day_weather.get("precip_sum_mm"),
        day_weather.get("weather_code"),
    )
    notes = safety_notes_for_day(
        day_weather.get("weather_code"),
        tmax,
        tmin,
        day_weather.get("wind_max_kmh"),
        day_weather.get("uv_max"),
        day_weather.get("pop_max"),
    )
    if elevation_m and elevation_m >= 2000:
        notes = (notes + [f"海拔约 {elevation_m:.0f}m，注意防高反并加强紫外线防护"])[:4]
    day_weather["clothing"] = clothing
    day_weather["umbrella"] = umbrella
    day_weather["safety_notes"] = notes
    life_notes = day_weather.get("life_index_notes") or []
    extra = f"；生活指数参考：{life_notes[0][:60]}" if life_notes else ""
    day_weather["advice_summary"] = (
        f"{day_weather.get('weather_text', '')}，{tmin if tmin is not None else '-'}~"
        f"{tmax if tmax is not None else '-'}°C（体感约 {day_weather.get('feels_min') if day_weather.get('feels_min') is not None else tmin}-"
        f"{day_weather.get('feels_max') if day_weather.get('feels_max') is not None else tmax}°C）；"
        f"{umbrella['text']}。穿衣：{clothing['text']}{extra}"
    )
    return day_weather


def build_trip_weather(
    city_name: str,
    start_date: date | None,
    days: int,
    allow_network: bool = False,
    store: WeatherStore | None = None,
) -> dict:
    dataset = get_dataset()
    canonical = dataset.resolve_name(city_name) or city_name
    record = dataset.by_name.get(canonical) or {}
    province = record.get("province")
    city_id = record.get("city_id") or canonical
    lat = float(record.get("lat_gcj02") or record.get("lat") or 30.0)
    lon = float(record.get("lon_gcj02") or record.get("lon") or 110.0)
    climate_record = dataset.monthly_climate_for(canonical) or {}
    months_map = {int(m["month"]): m for m in climate_record.get("months") or [] if m.get("month")}
    try:
        elevation_m = float((record.get("elevation_m") or 0) or 0) or None
    except (TypeError, ValueError):
        elevation_m = None

    store = store or get_store()
    today = today_cn()
    target_dates = [
        (start_date + timedelta(days=i)) if start_date else (today + timedelta(days=i))
        for i in range(days)
    ]

    by_date: dict[str, dict] = {}
    current_alerts: list[dict] = []
    alert_attributions: list[str] = []
    attributions: list[dict] = []
    llm_used = False

    in_window = bool(
        start_date
        and start_date <= today + timedelta(days=15)
        and target_dates[-1] >= today
        and days >= 1
    )
    if in_window:
        win_start = max(today, start_date)
        win_end = min(today + timedelta(days=15), target_dates[-1])
        cache_key = f"forecast_bundle:{city_id}:{win_start.isoformat()}:{win_end.isoformat()}"
        cached = store.get_cache(cache_key, allow_stale=True)
        fetched_ok = False
        source_kind = ""
        if cached is not None and not cached[1].get("is_stale"):
            by_date = cached[0].get("days") or {}
            source_kind = cached[0].get("provider") or "open-meteo"
            fetched_ok = True
        elif allow_network:
            om = OpenMeteoProvider()
            try:
                om_result = om.fetch_window(canonical, lat, lon)
                all_days = om_result["days"]
                sliced = {
                    iso: d
                    for iso, d in all_days.items()
                    if win_start.isoformat() <= iso <= win_end.isoformat()
                }
                by_date = sliced
                source_kind = "open-meteo"
                attributions.append(om_result["attribution"])
                store.put_cache(
                    cache_key,
                    om.name,
                    "forecast",
                    {"days": sliced, "provider": "open-meteo"},
                    meta={"city": canonical},
                    ttl_seconds=om.ttl_seconds,
                )
                fetched_ok = True
            except Exception as exc:
                logger.warning("Open-Meteo forecast failed for %s: %s", canonical, exc)

            qw = QWeatherProvider()
            if qw.configured():
                try:
                    qres = qw.fetch_forecast_and_extras(canonical, lat, lon)
                    # QWeather extras (official alerts + life indices) enrich Open-Meteo days.
                    if qres.get("alerts"):
                        current_alerts = qres["alerts"]
                        alert_attributions = qres.get("alert_attributions") or []
                    for iso, qday in (qres.get("days") or {}).items():
                        if iso in by_date and qday.get("life_index_notes"):
                            by_date[iso]["life_index_notes"] = qday["life_index_notes"]
                        elif (
                            iso not in by_date
                            and win_start.isoformat() <= iso <= win_end.isoformat()
                        ):
                            by_date[iso] = qday
                    if not fetched_ok and qres.get("days"):
                        by_date.update(
                            {
                                iso: d
                                for iso, d in qres["days"].items()
                                if win_start.isoformat() <= iso <= win_end.isoformat()
                            }
                        )
                        attributions.append(qres["attribution"])
                        source_kind = "qweather"
                        fetched_ok = True
                except Exception as exc:
                    logger.warning("QWeather enrichment failed for %s: %s", canonical, exc)
        if not fetched_ok and cached is not None:
            # Offline / network failure fallback: use stale cache but mark clearly.
            by_date = cached[0].get("days") or {}
            source_kind = (cached[0].get("provider") or "open-meteo") + ":stale_cache"
            for iso, d in by_date.items():
                d["is_stale"] = True
                d["basis_label"] = "过期预报缓存（网络刷新失败，仅供参考）"
        if source_kind.startswith("open-meteo") and not attributions:
            attributions.append(
                {
                    "text": "Weather data by Open-Meteo.com（CC BY 4.0）",
                    "url": "https://open-meteo.com/",
                    "license": "CC BY 4.0",
                }
            )

    out_days: list[dict] = []
    for idx, d in enumerate(target_dates):
        day_info = by_date.get(d.isoformat()) if (in_window and d >= today) else None
        if day_info is not None:
            day_info = _build_day_advice(dict(day_info), elevation_m)
        else:
            day_info = _build_day_advice(
                climate_normal_day(months_map.get(d.month), d.month, d.isoformat()), elevation_m
            )
            day_info["calendar_date_for_month"] = d.isoformat() if start_date else None
        # Seasonal tips per month (city-specific first, then national).
        seasonal_day = store.query_seasonal(canonical, province, [d.month], limit=2)
        out_days.append({"day_index": idx + 1, "weather": day_info, "seasonal_tips": seasonal_day})

    n_forecast = sum(
        1 for d in out_days if d["weather"]["is_forecast"] and not d["weather"].get("is_stale")
    )
    n_stale = sum(1 for d in out_days if d["weather"].get("is_stale"))
    if n_forecast == len(out_days):
        basis = "forecast"
    elif n_forecast > 0:
        basis = "mixed"
    else:
        basis = "climate_normal"

    forecast_days = [d["weather"] for d in out_days if d["weather"]["is_forecast"]]
    if forecast_days:
        tmin_vals = [d["temp_min"] for d in forecast_days if d.get("temp_min") is not None]
        tmax_vals = [d["temp_max"] for d in forecast_days if d.get("temp_max") is not None]
        umbrella_yes = [
            d["date"][5:] for d in forecast_days if d["umbrella"]["should_bring_umbrella"]
        ]
        clothing_overview = forecast_days[0]["clothing"]["text"]
        umbrella_overview = (
            f"{('、'.join(umbrella_yes[:5]))} 等日期建议带伞（共 {len(umbrella_yes)} 天）；其余日期按预报降水概率灵活安排。"
            if umbrella_yes
            else "行程预报期内整体降水概率不高，一般无需专门带雨具。"
        )
        span = (
            f"{min(tmin_vals):.0f}–{max(tmax_vals):.0f}°C"
            if tmin_vals and tmax_vals
            else "以当日预报为准"
        )
        summary_text = f"出行日期进入预报窗口：预报气温区间约 {span}。{umbrella_overview}"
    else:
        clothing_overview = out_days[0]["weather"]["clothing"]["text"] if out_days else ""
        umbrella_overview = (
            out_days[0]["weather"]["umbrella"]["text"] if out_days else "请结合季节准备雨具。"
        )
        reason = "未指定出发日期" if not start_date else "出行日期超出约 16 天预报窗口"
        summary_text = (
            f"{reason}，以下为 Meteostat 2010–2024 历史同期气候参考（非天气预报）："
            f"常年均温参考 {out_days[0]['weather'].get('temp_mean_c', '-')}°C 起，具体月份逐日见下。"
        )
    if n_stale:
        summary_text += f"（提示：有 {n_stale} 天使用了过期缓存预报，请联网后刷新。）"

    if "meteostat" not in {a.get("url", "").split("/")[2] for a in attributions if a.get("url")}:
        if basis != "forecast":
            attributions.append(
                {
                    "text": "气候均值：Meteostat（2010–2024，CC BY 4.0）",
                    "url": "https://meteostat.net/",
                    "license": "CC BY 4.0",
                }
            )

    months_needed = sorted({d.month for d in target_dates})
    seasonal_overview = store.query_seasonal(canonical, province, months_needed, limit=6)
    packing: list[str] = []
    for entry in out_days:
        for item in entry["weather"]["clothing"]["items"]:
            if item not in packing:
                packing.append(item)
    if any(d["weather"]["umbrella"]["should_bring_umbrella"] for d in out_days):
        packing = ["折叠伞/便携雨衣"] + [p for p in packing if p != "折叠伞/便携雨衣"]
    packing = packing[:8]

    # Optional LLM phrasing enhancement for non-core extras only (never overwrites facts).
    llm_extras = None
    if allow_network and settings.llm_ready() and not settings.demo_mode:
        try:
            compact = [
                {
                    "date": d["weather"]["date"],
                    "basis": d["weather"]["basis"],
                    "temp_min": d["weather"].get("temp_min"),
                    "temp_max": d["weather"].get("temp_max"),
                    "pop_max": d["weather"].get("pop_max"),
                    "wind_max": d["weather"].get("wind_max_kmh"),
                    "uv_max": d["weather"].get("uv_max"),
                }
                for d in out_days
            ]
            res, used = invoke_json_prompt(
                "weather_advice_llm",
                {
                    "city": canonical,
                    "basis_label": "逐日预报与历史气候参考混合" if basis == "mixed" else basis,
                    "weather_json": json.dumps(compact, ensure_ascii=False),
                },
            )
            if used and isinstance(res, dict):
                extras = [
                    s
                    for s in (res.get("packing_extra") or [])
                    if isinstance(s, str) and 1 < len(s) <= 16 and "°" not in s and "℃" not in s
                ][:4]
                llm_extras = {
                    "packing_extra": extras,
                    "safety_notes": [
                        s for s in (res.get("safety_notes") or []) if isinstance(s, str)
                    ][:3],
                    "data_origin": "llm_advice_from_public_weather",
                }
                for item in extras:
                    if item not in packing:
                        packing.append(item)
                llm_used = True
        except Exception:
            pass

    return {
        "basis": basis,
        "start_date": start_date.isoformat() if start_date else None,
        "days_until_start": (start_date - today).days if start_date else None,
        "summary_text": summary_text,
        "clothing_overview": clothing_overview,
        "umbrella_overview": umbrella_overview,
        "packing_list": packing[:10],
        "best_months": record.get("best_months") or [],
        "seasonal_overview": seasonal_overview,
        "days": out_days,
        "current_alerts": current_alerts[:5],
        "current_alert_attributions": alert_attributions,
        "attributions": attributions,
        "llm_used": llm_used,
        "llm_extras": llm_extras,
        "not_official_warning": True,
        "disclaimer": (
            "天气预报来自第三方数值预报，不含官方气象预警效力；出行安全请以中国气象局及当地气象台官方预警为准。"
            if basis != "climate_normal"
            else "当前展示为历史同期气候均值参考，非天气预报；出发前 15 天内建议再次查询实时天气预报。"
        ),
    }
