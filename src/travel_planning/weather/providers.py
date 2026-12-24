"""Forecast providers: zero-key Open-Meteo (default) and optional QWeather adapter.

Coordinates are passed directly from our existing city dataset so GeoAPI (which
QWeather forbids caching) is never queried.
"""

from __future__ import annotations

import httpx

from travel_planning.config import settings
from travel_planning.weather.rules import wmo_label


class OpenMeteoProvider:
    name = "open-meteo"
    url = "https://api.open-meteo.com/v1/forecast"
    ttl_seconds = 3 * 3600

    def fetch_window(self, city_name: str, lat: float, lon: float) -> dict:
        params = {
            "latitude": round(lat, 4),
            "longitude": round(lon, 4),
            "daily": (
                "weather_code,temperature_2m_max,temperature_2m_min,"
                "apparent_temperature_max,apparent_temperature_min,"
                "precipitation_sum,precipitation_probability_max,"
                "wind_speed_10m_max,uv_index_max"
            ),
            "hourly": "temperature_2m,precipitation_probability,precipitation,weather_code",
            "timezone": "Asia/Shanghai",
            "forecast_days": 16,
        }
        with httpx.Client(timeout=settings.weather_http_timeout) as client:
            resp = client.get(self.url, params=params)
            resp.raise_for_status()
            data = resp.json()
        daily = data.get("daily") or {}
        hourly = data.get("hourly") or {}
        times = daily.get("time") or []
        h_times = hourly.get("time") or []
        h_pop = hourly.get("precipitation_probability") or []
        out: dict[str, dict] = {}
        for idx, day_iso in enumerate(times):
            code = (daily.get("weather_code") or [None] * len(times))[idx]
            pop_max = (daily.get("precipitation_probability_max") or [None] * len(times))[idx]
            precip = (daily.get("precipitation_sum") or [None] * len(times))[idx]
            wet_hours = []
            peak_hours = []
            h_scores = []
            for h_idx, h_iso in enumerate(h_times):
                if not h_iso.startswith(day_iso):
                    continue
                hour = int(h_iso[11:13])
                if 8 <= hour <= 20 and h_idx < len(h_pop) and h_pop[h_idx] is not None:
                    prob = float(h_pop[h_idx])
                    h_scores.append((prob, hour))
                    if prob >= 55:
                        wet_hours.append(hour)
            h_scores.sort(key=lambda pair: (-pair[0], pair[1]))
            peak_hours = sorted(h for _, h in h_scores[:4] if h >= 10) or [14]
            tmin = (daily.get("temperature_2m_min") or [None])[idx]
            tmax = (daily.get("temperature_2m_max") or [None])[idx]
            fmin = (daily.get("apparent_temperature_min") or [None])[idx]
            fmax = (daily.get("apparent_temperature_max") or [None])[idx]
            wind = (daily.get("wind_speed_10m_max") or [None])[idx]
            uv = (daily.get("uv_index_max") or [None])[idx]
            out[day_iso] = {
                "date": day_iso,
                "basis": "forecast",
                "is_forecast": True,
                "is_stale": False,
                "weather_code": code,
                "weather_text": wmo_label(code),
                "temp_min": tmin,
                "temp_max": tmax,
                "feels_min": fmin,
                "feels_max": fmax,
                "precip_sum_mm": precip,
                "pop_max": pop_max,
                "wind_max_kmh": wind,
                "uv_max": uv,
                "wet_hours": wet_hours[:12],
                "peak_rain_hours": peak_hours,
                "source_provider": self.name,
                "attribution_text": "Weather data by Open-Meteo.com",
                "attribution_url": "https://open-meteo.com/",
                "license": "CC BY 4.0",
                "basis_label": "天气预报（由 Open-Meteo 数值预报提供）",
            }
        return {
            "days": out,
            "attribution": {
                "text": "Weather data by Open-Meteo.com（CC BY 4.0）",
                "url": "https://open-meteo.com/",
                "license": "CC BY 4.0",
            },
        }


def _num(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("value")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class QWeatherProvider:
    """Optional adapter for QWeather daily forecast, life indices and official alerts.

    Requires QWEATHER_API_HOST and QWEATHER_JWT or QWEATHER_KEY. Never calls GeoAPI
    because GeoAPI responses are contractually forbidden to cache.
    """

    name = "qweather"
    ttl_seconds = 2 * 3600

    def __init__(self) -> None:
        host = (settings.qweather_api_host or "").strip().rstrip("/")
        if host and not host.startswith("http"):
            host = "https://" + host
        self.host = host
        self.jwt = (settings.qweather_jwt or "").strip()
        self.api_key = (settings.qweather_key or "").strip()

    def configured(self) -> bool:
        return bool(self.host and (self.jwt or self.api_key))

    def _get(
        self,
        path: str,
        params: dict | None = None,
        ttl: float | None = None,
        kind: str = "forecast",
    ):
        headers = {}
        token = self.jwt or self.api_key
        headers["Authorization"] = f"Bearer {token}"
        if self.api_key and not self.jwt:
            headers["X-QW-Api-Key"] = self.api_key
        with httpx.Client(timeout=settings.weather_http_timeout) as client:
            resp = client.get(self.host + path, params=params or {}, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        if isinstance(data, dict) and "code" in data and str(data.get("code")) != "200":
            raise RuntimeError(f"QWeather returned code={data.get('code')} for {path}")
        return data

    def fetch_forecast_and_extras(self, city_name: str, lat: float, lon: float) -> dict:
        la, lo = round(lat, 2), round(lon, 2)
        daily_data = self._get(f"/weather/v1/daily/{la}/{lo}", params={"days": 16})
        days: dict[str, dict] = {}
        attrs = ((daily_data.get("metadata") or {}).get("attributions")) or []
        for row in daily_data.get("days") or []:
            start_iso = row.get("forecastStartTime") or ""
            if len(start_iso) < 10:
                continue
            day_iso = start_iso[:10]
            day_t = row.get("daytime") or {}
            night_t = row.get("nighttime") or {}
            tmax = _num(row.get("temperatureMax"))
            tmin = _num(row.get("temperatureMin"))
            code_raw = ((day_t.get("condition") or {}).get("code")) or 0
            try:
                code = int(code_raw)
            except (TypeError, ValueError):
                code = 0
            pop_d = _num((day_t.get("precipitation") or {}).get("probability"))
            pop_n = _num((night_t.get("precipitation") or {}).get("probability"))
            prob_max = (
                None if pop_d is None and pop_n is None else max(pop_d or 0, pop_n or 0) * 100
            )
            rain_mm = (_num((day_t.get("precipitation") or {}).get("amount")) or 0.0) + (
                _num((night_t.get("precipitation") or {}).get("amount")) or 0.0
            )
            wind_scale = _num(((day_t.get("wind") or {}).get("scale")))
            wind_kmh = (wind_scale or 3) * 12.0  # rough Beaufort midpoint km/h
            cond_text = ((day_t.get("condition") or {}).get("text")) or wmo_label(code)
            days[day_iso] = {
                "date": day_iso,
                "basis": "forecast",
                "is_forecast": True,
                "is_stale": False,
                "weather_code": code,
                "weather_text": cond_text,
                "temp_min": tmin,
                "temp_max": tmax,
                "feels_min": None,
                "feels_max": None,
                "precip_sum_mm": rain_mm,
                "pop_max": round(prob_max, 1) if prob_max is not None else None,
                "wind_max_kmh": wind_kmh,
                "uv_max": _num(row.get("uvIndexMax")),
                "wet_hours": [14, 15, 16] if (prob_max or 0) >= 50 else [],
                "peak_rain_hours": [14, 15, 16],
                "source_provider": self.name,
                "attribution_text": "和风天气 / QWeather",
                "attribution_url": "https://www.qweather.com/",
                "attributions": attrs,
                "license": "QWeather Developers License",
                "basis_label": "天气预报（和风天气提供）",
            }

        # Life indices: type=3 clothing, 5 UV, 6 travel (China only), 16 sunscreen.
        life_indices: dict[str, list[str]] = {}
        try:
            idx_data = self._get(
                "/v7/indices/1d",
                params={"type": "3,5,6,16", "location": f"{lo},{la}"},
                kind="indices",
            )
            for entry in idx_data.get("daily") or []:
                date_str = entry.get("date")
                text = f"{entry.get('name', '')}：{entry.get('category', '')}（{entry.get('text', '')}）"
                life_indices.setdefault(date_str, []).append(text)
            idx_attrs = (idx_data.get("metadata") or {}).get("attributions") or []
            for a in idx_attrs:
                if a not in attrs:
                    attrs.append(a)
        except Exception:
            pass  # Indices are optional enhancements; forecast still works.

        for date_str, notes in life_indices.items():
            if date_str in days:
                days[date_str]["life_index_notes"] = notes[:3]

        alerts: list[dict] = []
        alert_attrs: list[str] = []
        try:
            alert_data = self._get(f"/weatheralert/v1/current/{la}/{lo}", kind="alerts")
            alert_attrs = (alert_data.get("metadata") or {}).get("attributions") or []
            for a in alert_data.get("alerts") or []:
                ev = a.get("eventType") or {}
                color = (a.get("color") or {}).get("code") or a.get("severity") or ""
                alerts.append(
                    {
                        "sender_name": a.get("senderName") or "气象部门",
                        "title": f"{ev.get('name', '气象')}{color}预警"
                        if color
                        else ev.get("name", "气象预警"),
                        "severity": a.get("severity"),
                        "color": color,
                        "text": (a.get("instruction") or a.get("description") or "")[:240],
                        "issued_time": a.get("issuedTime"),
                    }
                )
        except Exception:
            pass
        return {
            "days": days,
            "alerts": alerts,
            "alert_attributions": alert_attrs,
            "attribution": {
                "text": "和风天气 / QWeather（" + "；".join(attrs) + "）"
                if attrs
                else "和风天气 / QWeather",
                "url": "https://www.qweather.com/",
                "license": "QWeather Developers License",
            },
        }
