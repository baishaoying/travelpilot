"""Itinerary helpers: date/weather updates, rainy-day indoor swap, Markdown & ICS export.

Purely original code built on top of the MIT-licensed `travel_planning` package.
All weather network access is gated by `allow_network` (controlled by the user's
network-search switch in the assistant runtime).
"""

from __future__ import annotations

import copy
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

from travel_planning import TripRequest, plan_trip
from travel_planning.planning.engine import (
    _budget_model,
    _build_timeline,
    _candidate_pool,
    _day_window,
    _is_excluded,
    _score_spot,
    _spot_from_timeline_item,
    latlng,
)
from travel_planning.transit.service import attach_transit_to_plan


def weather_mode_label(plan: dict) -> str:
    basis = ((plan.get("weather") or {}).get("basis")) or "climate_normal"
    if basis == "forecast":
        return "Open-Meteo 实时天气预报"
    if basis == "mixed":
        return "实时预报 + 历史气候均值混合"
    return "Meteostat 2010–2024 历史同期气候均值（非实时预报）"


def set_plan_date(plan: dict, start_date: str, allow_network: bool = False) -> dict:
    """Rebuild the itinerary for a new departure date (preserving locked spots)."""
    if not plan or plan.get("status") != "ok":
        raise ValueError("当前还没有可调整的行程，请先生成行程。")
    try:
        d = date.fromisoformat(start_date.strip())
    except ValueError as exc:
        raise ValueError("出发日期格式应为 YYYY-MM-DD（如 2027-03-20）") from exc
    req = dict(plan.get("request") or {})
    req["start_date"] = d.isoformat()
    return plan_trip(TripRequest.model_validate(req), allow_network=allow_network)


def refresh_plan_weather(plan: dict, allow_network: bool = False) -> dict:
    """Re-run planner so weather data & weather-aware ordering are refreshed."""
    if not plan or plan.get("status") != "ok":
        raise ValueError("当前还没有可刷新天气的行程，请先生成行程。")
    req = TripRequest.model_validate(plan.get("request") or {})
    return plan_trip(req, allow_network=allow_network)


def _finalize_plan(plan: dict, request: TripRequest) -> dict:
    level = (plan.get("budget_detail") or {}).get("hotel_level") or "comfort"
    if level not in {"economy", "comfort", "premium"}:
        level = "comfort"
    mode_code = ((plan.get("budget_detail") or {}).get("intercity") or {}).get("mode_code")
    mode = mode_code if mode_code in {"auto", "train", "flight"} else request.transport
    final_spots = [
        _spot_from_timeline_item(it, d.get("base_city") or request.target_city)
        for d in plan["days"]
        for it in d["items"]
        if it.get("type") == "spot"
    ]
    budget = _budget_model(request, final_spots, level, mode, plan["days"])
    map_points = []
    for d in plan["days"]:
        for idx, it in enumerate(d["items"]):
            if it.get("type") != "spot":
                continue
            it["booking_note"] = (
                "免费/街区类；博物馆或旺季仍需提前预约确认。"
                if it.get("ticket_estimate", 0) == 0
                else "门票为估算参考，需核对开放时间与预约规则。"
            )
            map_points.append(
                {
                    "poi_id": it.get("poi_id") or "",
                    "name": it["name"],
                    "day": d["day"],
                    "order": len(map_points) + 1,
                    "type": "scenic",
                    "city": it.get("hub") or d["day"],
                    "lat": it["lat"],
                    "lng": it["lng"],
                    "address": it.get("area") or "",
                    "summary": f"{it.get('start', '')}–{it.get('end', '')}",
                    "is_nearby": it.get("is_nearby", False),
                    "spot_owner_city": it.get("spot_owner_city") or it.get("hub", ""),
                }
            )
            map_points[-1]["order"] = sum(1 for m in map_points if m["day"] == d["day"])
    locked_set = set(request.locked_spots)
    scheduled_names = {m["name"] for m in map_points}
    feasible = budget["total"] <= request.budget
    plan["request"] = request.model_dump(mode="json")
    plan["map_points"] = map_points
    plan["budget_detail"] = budget
    plan["summary"].update(
        {
            "spot_count": len(map_points),
            "estimated_total": budget["total"],
            "budget_used_ratio": round(budget["total"] / request.budget, 3),
            "budget_feasible": feasible,
        }
    )
    plan["constraints"].update(
        {
            "no_duplicate_spots": len(scheduled_names) == len(map_points),
            "locked_spots_kept": all(n in scheduled_names for n in locked_set),
            "budget_feasible": feasible,
        }
    )
    return attach_transit_to_plan(plan, allow_network=False)


def rainy_indoor_swap(current_plan: dict, day_number: int | None = None) -> tuple[dict, list[dict]]:
    """Manually swap unlocked outdoor spots with unused indoor spots in the same city.

    Protects locked spots, avoids duplicate attractions, respects daily time window
    and never increases total estimated budget beyond the previous total.
    Returns (new_plan, swapped_list).
    """
    if not current_plan or current_plan.get("status") != "ok":
        raise ValueError("当前没有可调整的行程，请先生成行程。")
    request = TripRequest.model_validate(current_plan.get("request") or {})
    plan = copy.deepcopy(current_plan)
    locked_set = set(request.locked_spots)
    target_days = [d["day"] for d in plan["days"]]
    if day_number is not None:
        if day_number not in target_days:
            raise ValueError(f"天数超出范围（当前行程共 {len(target_days)} 天）")
        target_days = [day_number]

    pool = [
        s
        for s in _candidate_pool(request)
        if s.indoor and not _is_excluded(s.name, request.exclude)
    ]
    swapped: list[dict] = []
    old_total = float((plan.get("budget_detail") or {}).get("total") or 0)
    budget_feasible = bool(plan.get("summary", {}).get("budget_feasible", True))
    level = (plan.get("budget_detail") or {}).get("hotel_level") or "comfort"
    mode_code = ((plan.get("budget_detail") or {}).get("intercity") or {}).get("mode_code")
    mode = mode_code if mode_code in {"auto", "train", "flight"} else request.transport

    for d in plan["days"]:
        if d["day"] not in target_days:
            continue
        hub = d.get("base_city") or request.target_city
        anchor = latlng(hub)
        start_clock, latest_end = _day_window(request, d["day"] - 1)
        for pos, orig_item in enumerate(list(d["items"])):
            name = orig_item.get("name")
            if orig_item.get("type") != "spot" or orig_item.get("indoor"):
                continue
            if name in locked_set:
                continue
            used_names = {
                it["name"]
                for dd in plan["days"]
                for it in dd["items"]
                if not (dd["day"] == d["day"] and it.get("name") == name)
            }
            candidates = [s for s in pool if s.name not in used_names and s.hub == hub]
            candidates.sort(
                key=lambda s: (
                    1 if re.search(r"购物中心|商场|百货|奥特莱斯", s.name) else 0,
                    -_score_spot(s, request.interests),
                    round(abs(s.ticket - orig_item.get("ticket_estimate", 0)) / 30, 1),
                    s.name,
                )
            )
            for cand in candidates[:12]:
                trial = [_spot_from_timeline_item(it, hub) for it in d["items"]]
                trial[pos] = cand
                end_clock, daily_transit, legs, timeline = _build_timeline(
                    trial, anchor, start_clock, hub
                )
                if end_clock > latest_end:
                    continue
                budget_days = [
                    ({"legs": legs} if dd["day"] == d["day"] else {"legs": dd.get("legs") or []})
                    for dd in plan["days"]
                ]
                all_spots = [
                    _spot_from_timeline_item(it, dd.get("base_city") or hub)
                    for dd in plan["days"]
                    for it in (timeline if dd["day"] == d["day"] else dd["items"])
                    if it.get("type") == "spot"
                ]
                cand_budget = _budget_model(request, all_spots, level, mode, budget_days)
                if budget_feasible and cand_budget["total"] > request.budget:
                    continue
                if cand_budget["total"] > old_total + 1:
                    continue
                d["items"] = timeline
                d["legs"] = legs
                d["transit_minutes"] = daily_transit
                d["finish_time"] = f"{divmod(end_clock, 60)[0]:02d}:{divmod(end_clock, 60)[1]:02d}"
                d["weather_tip"] = (
                    (d.get("weather_tip") or "")
                    + f" 雨天预案：「{name}」（户外）已手动换为室内「{cand.name}」。"
                ).strip()
                old_total = float(cand_budget["total"])
                swapped.append({"day": d["day"], "from": name, "to": cand.name})
                break

    if not swapped:
        return plan, []
    plan = _finalize_plan(plan, request)
    plan["last_edit"] = {
        "type": "rainy_indoor",
        "swaps": swapped,
        "to": swapped[0]["to"],
    }
    note = (
        "雨天调整："
        + "、".join(f"第{s['day']}天「{s['from']}」→「{s['to']}」" for s in swapped)
        + "。"
    )
    plan["warnings"] = [note] + list(plan.get("warnings") or [])
    return plan, swapped


# ---------------------------------------------------------------------------
# Export: Markdown & iCalendar (RFC 5545)
# ---------------------------------------------------------------------------


def render_markdown(plan: dict) -> str:
    req = plan.get("request") or {}
    summary = plan.get("summary") or {}
    bd = plan.get("budget_detail") or {}
    lines = [
        f"# {summary.get('title', '行程单')}",
        "",
        f"> 导出时间：{datetime.now().strftime('%Y-%m-%d %H:%M')} · TravelPilot 原创行程规划",
        "",
        "## 基本信息",
        "",
        f"- 出发城市 → 目的地：{req.get('start_city', '')} → {req.get('target_city', '')}",
        f"- 出行日期：{req.get('start_date') or '未指定（气候均值参考）'} · 共 {req.get('days', 0)} 天",
        f"- 人数与节奏：{req.get('travelers', 2)} 人 · {summary.get('pace_label', '')}",
        f"- 住宿档位：{summary.get('hotel_label', '')}",
        f"- 预算上限：¥{req.get('budget', 0):,.0f} · 估算总花费：**¥{bd.get('total', summary.get('estimated_total', 0)):,.0f}**（预算内：{'是' if summary.get('budget_feasible') else '否'}）",
        "",
        f"## 天气与穿衣（{weather_mode_label(plan)}）",
        "",
        (plan.get("weather") or {}).get("summary_text", ""),
        f"- 穿衣建议：{(plan.get('weather') or {}).get('clothing_overview', '按目的地温差分层穿搭')}",
        f"- 雨具建议：{(plan.get('weather') or {}).get('umbrella_overview', '备折叠伞')}",
        "",
        "## 每日安排",
        "",
    ]
    for d in plan.get("days") or []:
        wx = d.get("weather") or {}
        wx_desc = ""
        if wx.get("temp_min") is not None and wx.get("temp_max") is not None:
            wx_desc = f"温度 {wx['temp_min']:.0f}–{wx['temp_max']:.0f}°C"
        if wx.get("pop_max") is not None:
            wx_desc += f"，降水概率约 {wx['pop_max']:.0f}%"
        if not wx_desc:
            wx_desc = wx.get("weather_text") or wx.get("advice_summary") or ""
        lines += [
            f"### 第 {d['day']} 天（{d.get('date') or '日期待定'}）｜{d.get('theme') or d.get('title', '')}",
            "",
            f"- 天气参考：{wx_desc or '见上方气候参考'} · 预计 {d.get('finish_time', '')} 结束",
        ]
        for it in d.get("items") or []:
            if it.get("type") != "spot":
                continue
            tag = "室内" if it.get("indoor") else "户外"
            fee = (
                f"门票估算 ¥{it['ticket_estimate']:.0f}"
                if it.get("ticket_estimate")
                else "免费开放参考"
            )
            lines.append(
                f"- **{it.get('start')}–{it.get('end')}** {it['name']}（{tag} · {it.get('duration_min')} 分钟 · {fee}）"
            )
        if d.get("weather_tip"):
            lines.append(f"- 当日提示：{d['weather_tip']}")
        lines.append("")

    locked = req.get("locked_spots") or []
    if locked:
        lines += ["## 已锁定点位", "", "、".join(locked), ""]
    if plan.get("warnings"):
        lines += ["## 备注与提示", ""] + [f"- {w}" for w in plan["warnings"][:8]] + [""]
    lines.append("---")
    lines.append(plan.get("disclaimer") or "行程与费用均为估算参考，请以官方最新公告为准。")
    lines.append("")
    return "\n".join(lines)


def _ics_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\r\n", "\n")
        .replace("\n", "\\n")
    )


def _fold_ics_line(line: str) -> list[str]:
    """Fold content lines to <=74 UTF-8 bytes without splitting multibyte chars."""
    out: list[str] = []
    cur = ""
    cur_bytes = 0
    limit = 73
    for ch in line:
        b = len(ch.encode("utf-8"))
        if cur_bytes + b > limit and cur:
            out.append(cur)
            cur = " "
            cur_bytes = 1
        cur += ch
        cur_bytes += b
    if cur:
        out.append(cur)
    return out


def render_ics(plan: dict) -> str:
    """Generate a standard iCalendar (.ics) file with Asia/Shanghai timezone."""
    req = plan.get("request") or {}
    days_in = plan.get("days") or []
    first_date = next((d.get("date") for d in days_in if d.get("date")), None)
    if not first_date and not req.get("start_date"):
        raise ValueError(
            "导出日历 (.ics) 需要先设置出发日期：请在右侧看板选择「出发日期」后再导出。"
        )
    base = date.fromisoformat(str(first_date or req.get("start_date"))[:10])
    tz = "Asia/Shanghai"
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//TravelPilot//Original Travel Assistant//ZH-CN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        f"X-WR-TIMEZONE:{tz}",
        "X-WR-CALNAME:TravelPilot 行程日历",
    ]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for idx, d in enumerate(days_in):
        d_date = date.fromisoformat(
            str(d.get("date") or (base + timedelta(days=idx)).isoformat())[:10]
        )
        spots = [it for it in (d.get("items") or []) if it.get("type") == "spot"]
        for si, it in enumerate(spots):
            sh, sm = (int(x) for x in str(it.get("start", "09:00")).split(":")[:2])
            eh, em = (int(x) for x in str(it.get("end", "11:00")).split(":")[:2])
            dt_s = datetime(d_date.year, d_date.month, d_date.day, sh, sm)
            dt_e = datetime(d_date.year, d_date.month, d_date.day, eh, em)
            if dt_e <= dt_s:
                dt_e += timedelta(hours=2)
            uid = f"tp-{d_date.isoformat()}-{d['day']}-{si}-{abs(hash(it['name'])) % 99999}@travelpilot.local"
            loc = f"{req.get('target_city', '')} {it.get('area') or ''}".strip()
            desc = (
                f"{it['name']} · 建议游览 {it.get('duration_min')} 分钟 · "
                f"{'室内' if it.get('indoor') else '户外'} · "
                + (
                    f"门票估算 ¥{it['ticket_estimate']:.0f}"
                    if it.get("ticket_estimate")
                    else "免费参考"
                )
            )
            summary_txt = "Day{} · {}".format(d["day"], it["name"])
            ev = [
                "BEGIN:VEVENT",
                f"UID:{uid}",
                f"DTSTAMP:{stamp}",
                f"DTSTART;TZID={tz}:{dt_s.strftime('%Y%m%dT%H%M%S')}",
                f"DTEND;TZID={tz}:{dt_e.strftime('%Y%m%dT%H%M%S')}",
                f"SUMMARY:{_ics_escape(summary_txt)}",
                f"LOCATION:{_ics_escape(loc)}",
                f"DESCRIPTION:{_ics_escape(desc)}",
                "END:VEVENT",
            ]
            for field_line in ev:
                lines.extend(_fold_ics_line(field_line))
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


def export_response_meta(plan: dict, fmt: str) -> tuple[str, str, str]:
    """Return (filename, media_type, content) for a download response."""
    title_city = (plan.get("request") or {}).get("target_city") or "行程"
    fname_base = f"TravelPilot_{title_city}行程"
    if fmt == "md":
        return f"{fname_base}.md", "text/markdown; charset=utf-8", render_markdown(plan)
    if fmt == "ics":
        return f"{fname_base}.ics", "text/calendar; charset=utf-8", render_ics(plan)
    raise ValueError("不支持的导出格式（仅支持 md / ics）")


def content_disposition(filename: str) -> str:
    ascii_fallback = "travelpilot_itinerary" + Path(filename).suffix
    return f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{quote(filename)}"
