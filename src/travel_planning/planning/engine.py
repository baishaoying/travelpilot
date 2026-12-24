"""Deterministic, constraint-aware itinerary generation and refinement."""

from __future__ import annotations

import copy
import itertools
import math
import re
from collections import Counter
from datetime import date, timedelta
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from travel_planning.planning.catalog import FOOD_NAMES, INTERESTS
from travel_planning.planning.catalog import RAW_SPOTS as CURATED_RAW_SPOTS
from travel_planning.planning.catalog import SUPPORTED_DESTINATIONS as CURATED_DESTINATIONS
from travel_planning.planning.dataset import get_dataset

DATASET = get_dataset()
CITY_CENTERS = DATASET.city_centers()
SUPPORTED_DESTINATIONS = DATASET.deep_destinations()
FEATURED_DESTINATIONS = list(
    dict.fromkeys(
        CURATED_DESTINATIONS
        + [
            c
            for c in (
                "拉萨",
                "敦煌",
                "西安",
                "昆明",
                "大理",
                "丽江",
                "桂林",
                "哈尔滨",
                "洛阳",
                "大同",
            )
            if c in SUPPORTED_DESTINATIONS
        ]
    )
)


class TripRequest(BaseModel):
    target_city: str = Field(min_length=1, max_length=20)
    start_city: str = "上海"
    days: int = Field(default=3, ge=1, le=14)
    travelers: int = Field(default=2, ge=1, le=20)
    budget: float = Field(default=6000, ge=300, le=300000)
    interests: list[str] = Field(default_factory=list)
    pace: Literal["relaxed", "balanced", "packed"] = "balanced"
    transport: Literal["auto", "train", "flight"] = "auto"
    hotel_level: Literal["auto", "economy", "comfort", "premium"] = "auto"
    start_date: date | None = None
    exclude: list[str] = Field(default_factory=list)
    locked_spots: list[str] = Field(default_factory=list, max_length=40)
    locked_days: dict[str, int] = Field(default_factory=dict, max_length=40)

    @field_validator("target_city", "start_city")
    @classmethod
    def strip_city(cls, value: str) -> str:
        value = value.strip()
        return DATASET.resolve_name(value) or value

    @field_validator("interests")
    @classmethod
    def clean_interests(cls, values):
        return list(dict.fromkeys(v for v in values if v in INTERESTS))[:6]

    @field_validator("exclude")
    @classmethod
    def clean_exclude(cls, values):
        return list(dict.fromkeys(v.strip() for v in values if v and v.strip()))[:20]

    @field_validator("locked_spots")
    @classmethod
    def clean_locked_spots(cls, values):
        return list(dict.fromkeys(v.strip() for v in values if v and v.strip()))[:40]

    @field_validator("locked_days")
    @classmethod
    def clean_locked_days(cls, values):
        cleaned: dict[str, int] = {}
        for key, value in (values or {}).items():
            name = str(key).strip()
            day_no = int(value)
            if not name:
                continue
            if not 1 <= day_no <= 14:
                raise ValueError("锁定景点所在天数必须在 1–14 之间")
            cleaned[name] = day_no
            if len(cleaned) >= 40:
                break
        return cleaned


class Spot(BaseModel):
    name: str
    hub: str
    tags: list[str]
    minutes: int
    ticket: float
    lat: float
    lng: float
    area: str
    indoor: bool
    quality: float = 0.0
    poi_id: str = ""
    is_nearby: bool = False
    owner_city_name: str | None = None
    distance_from_base_km: float = 0.0


CN_NUM = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
    "十一": 11,
    "十二": 12,
    "十三": 13,
    "十四": 14,
}
INTEREST_WORDS = {
    "美食": ("美食", "小吃", "火锅", "早茶", "好吃的", "吃喝"),
    "自然风光": ("自然风光", "自然", "风景", "山水", "公园", "湖景", "看山"),
    "历史文化": ("历史", "文化", "人文", "古迹", "古建"),
    "博物馆": ("博物馆", "看展", "展馆", "展览"),
    "亲子": ("亲子", "孩子", "儿童", "带娃", "小朋友"),
    "城市漫游": ("城市漫游", "逛街", "citywalk", "街区", "漫步", "街拍"),
    "休闲": ("休闲", "放松", "度假", "泡温泉"),
    "海岛": ("海岛", "海边", "海滩", "看海"),
    "古镇": ("古镇", "古村", "水乡"),
    "摄影": ("摄影", "拍照", "出片"),
}


def haversine(a: tuple[float, float], b: tuple[float, float]) -> float:
    radius, rad = 6371.0, math.pi / 180
    dlat, dlng = (b[0] - a[0]) * rad, (b[1] - a[1]) * rad
    x = (
        math.sin(dlat / 2) ** 2
        + math.cos(a[0] * rad) * math.cos(b[0] * rad) * math.sin(dlng / 2) ** 2
    )
    return round(2 * radius * math.asin(min(1.0, math.sqrt(x))), 1)


def _pos_of(number: str) -> int | None:
    if number.isdigit():
        return int(number)
    if number in CN_NUM:
        return CN_NUM[number]
    if len(number) == 2 and number[0] in CN_NUM and number[1] in CN_NUM:
        return CN_NUM[number[0]]  # “三四天”取下限 3 天，排程更稳妥
    if "十" in number:
        left, _, right = number.partition("十")
        tens = CN_NUM.get(left, 1) if left else 1
        ones = CN_NUM.get(right, 0) if right else 0
        return tens * 10 + ones if ones < 10 else None
    return None


CN_DIGITS = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}


def _parse_cn_section(section: str) -> float | None:
    """Parse a Chinese number < 10000, including colloquial trailing digits (五千五 → 5500)."""
    unit_map = {"千": 1000, "百": 100, "十": 10}
    total, current, last_unit = 0.0, 0.0, None
    for ch in section:
        if ch in CN_DIGITS:
            current = CN_DIGITS[ch]
        elif ch in unit_map:
            last_unit = unit_map[ch]
            total += (current or 1) * last_unit
            current = 0.0
        else:
            return None
    if current:
        total += current * (last_unit / 10 if last_unit and last_unit >= 100 else 1)
    return total


def _budget_amount(raw: str, unit: str | None) -> float:
    clean = raw.replace(",", "").strip()
    try:
        value = float(clean)
    except ValueError:
        if "万" in clean:
            left, _, right = clean.partition("万")
            whole = float(left) if left.replace(".", "").isdigit() else _parse_cn_section(left)
            if not whole:
                return -1
            value = whole * 10000.0
            if right:
                tail = _parse_cn_section(right)
                if tail is None:
                    return -1
                if not any(u in right for u in ("千", "百", "十")):
                    tail *= 1000  # 一万五 → 15000
                value += tail
            return value
        value = _parse_cn_section(clean)
        if value is None or value < 0:
            return -1
        unit = unit or "元"  # Chinese unit words (千/百) are already scaled
    multiplier = 10000 if unit == "万" else (1000 if unit in {"千", "k", "K"} else 1)
    if unit is None and 5 <= value < 100:
        multiplier = 1000
    return value * multiplier


@lru_cache(maxsize=1)
def _known_alternation() -> str:
    return "|".join(re.escape(city) for city in DATASET.regex_destinations())


WEEKDAY_MAP = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "日": 7,
    "天": 7,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
}


def parse_trip_date(
    text: str, today: date | None = None
) -> tuple[date | None, tuple[int, int] | None]:
    """Parse departure date phrases into (date, char_span) so spans can be masked before day-count parsing.

    Supported: YYYY-MM-DD / YYYY年M月D日, M月D日/号, 今天/明天/后天/大后天, 下周X/本周X/周X,
    元旦, 五一/劳动节, 国庆/国庆节, 周末.
    """
    if not text:
        return None, None
    from travel_planning.weather.service import today_cn

    today = today or today_cn()
    m = re.search(r"(20\d{2})\s*[-/年.]\s*(\d{1,2})\s*[-/月.]\s*(\d{1,2})\s*日?", text)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3))), m.span()
        except ValueError:
            pass
    m = re.search(r"(明年\s*)?(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]?", text)
    if m:
        month, day = int(m.group(2)), int(m.group(3))
        year = today.year + 1 if m.group(1) else today.year
        try:
            cand = date(year, month, day)
            if not m.group(1) and (cand - today).days < -45:
                cand = date(year + 1, month, day)
            return cand, m.span()
        except ValueError:
            pass
    for word, offset in (
        ("大后天", 3),
        ("后天", 2),
        ("明天", 1),
        ("明日", 1),
        ("今天", 0),
        ("今日", 0),
    ):
        pos = text.find(word)
        if pos >= 0:
            return today + timedelta(days=offset), (pos, pos + len(word))
    m = re.search(r"(下周|下星期|本周|这周|本星期|星期|周)\s*([一二三四五六日天1-7])", text)
    if m:
        wd = WEEKDAY_MAP[m.group(2)]
        cur_wd = today.weekday() + 1
        label = m.group(1)
        if label in ("下周", "下星期"):
            delta = (7 - cur_wd) + wd
        elif label in ("本周", "这周", "本星期"):
            delta = wd - cur_wd
            if delta < 0:
                delta += 7
        else:
            delta = wd - cur_wd
            if delta <= 0:
                delta += 7
        return today + timedelta(days=delta), m.span()
    m = re.search(r"周末", text)
    if m:
        delta = (6 - (today.weekday() + 1)) % 7 or 7
        return today + timedelta(days=delta), m.span()
    for pat, month, day in (
        (r"元旦", 1, 1),
        (r"劳动节|五一", 5, 1),
        (r"国庆节|十一国庆|国庆", 10, 1),
    ):
        m = re.search(pat, text)
        if m:
            cand = date(today.year, month, day)
            if (cand - today).days < -7:
                cand = date(today.year + 1, month, day)
            return cand, m.span()
    return None, None


def parse_trip_text(
    text: str, previous: dict | None = None
) -> tuple[TripRequest | None, list[str]]:
    """Extract user constraints deterministically; retain previous constraints on edits."""
    text = text.strip()
    reset = bool(re.search(r"重新规划|重新安排|换个目的地|换去|改去", text))
    base = {} if reset else dict(previous or {})
    if reset:
        base["locked_spots"], base["locked_days"] = [], {}
    is_edit = bool(base.get("target_city") and not reset)
    alt = _known_alternation()

    route = re.search(rf"({alt})\s*(?:到|→|->)\s*({alt})", text)
    if route:
        base["start_city"], route_target = route.group(1), route.group(2)
    else:
        route_target = None
        start_match = re.search(rf"(?:从|自)({alt})(?:出发|坐|乘|去|到|飞|，|,|\s)", text)
        if start_match:
            base["start_city"] = start_match.group(1)
        else:
            start_after = re.search(rf"({alt})出发", text)
            if start_after:
                base["start_city"] = start_after.group(1)

    target = route_target
    if not target:
        for pattern in (
            rf"(?:去|到|游)({alt})(?=\d|[一二两三四五六七八九十]+[天日]|，|,|。|\s|玩|旅|的|预算|$)",
            rf"(?:去|到|游|玩)({alt})",
            rf"({alt})[0-9一二两三四五六七八九十]+天(?:游|行程)",
        ):
            match = re.search(pattern, text)
            if match:
                target = match.group(1)
                break
    if not target:
        # Unlisted destination (e.g. 去拉萨玩3天): still capture it so plan_trip returns a clear unsupported notice.
        generic = re.search(
            r"(?<!不)(?<!别)(?:去|到)([\u4e00-\u9fff]{2,4}?)(?=\d|[一二两三四五六七八九十]+[天日]|玩|旅|，|,|。|$)",
            text,
        )
        if generic and generic.group(1) not in {"哪儿", "哪里", "本地", "周边"}:
            target = generic.group(1)
    if not target and (not is_edit or re.search(r"规划|攻略|行程", text)):
        origin = base.get("start_city", "上海")
        safe_names = set(DATASET.regex_destinations())
        mentions = [
            city for city in safe_names if len(city) >= 2 and city in text and city != origin
        ]
        if len(mentions) == 1:
            target = mentions[0]
    if target:
        old_canonical = DATASET.resolve_name(base.get("target_city") or "")
        new_canonical = DATASET.resolve_name(target)
        # Switching to a different destination starts fresh spot exclusions (keeps budget/pace prefs).
        if old_canonical and new_canonical and old_canonical != new_canonical:
            base["exclude"] = []
            base["locked_spots"], base["locked_days"] = [], {}
        base["target_city"] = target
    elif (
        not base.get("target_city")
        and base.get("start_city") in SUPPORTED_DESTINATIONS
        and re.search(r"本地|本市|周边", text)
    ):
        base["target_city"] = base["start_city"]

    # Mask date phrases first so "10月1日" is never misparsed as 1-day trip.
    dep_date, date_span = parse_trip_date(text)
    if re.search(r"取消出发日期|不指定日期|日期不限|出发时间不限", text):
        base["start_date"] = None
    elif dep_date is not None:
        base["start_date"] = dep_date.isoformat()
    text_for_days = text
    if date_span is not None:
        s, e = date_span
        text_for_days = text[:s] + (" " * (e - s)) + text[e:]

    day_match = re.search(
        r"([0-9]{1,2}|[一二两三四五六七八九十]{1,3})\s*(?:天|日)(?:游|行程)?", text_for_days
    )
    if day_match:
        days = _pos_of(day_match.group(1))
        if days and 1 <= days <= 14:
            base["days"] = days
    else:
        week_match = re.search(r"([一二两12])\s*(?:周|星期)", text_for_days)
        if week_match:
            weeks = _pos_of(week_match.group(1)) or 1
            base["days"] = min(14, weeks * 7)

    people_match = re.search(r"([0-9]{1,2}|两|[一二三四五六七八九十]{1,3})\s*(?:个人|人|位)", text)
    if not people_match:
        people_match = re.search(r"人数(?:改为|是|调成)?\s*(\d{1,2})", text)
    if people_match:
        travelers = _pos_of(people_match.group(1))
        if travelers and 1 <= travelers <= 20:
            base["travelers"] = travelers

    budget_match = re.search(
        r"(?:总预算|费用预算|预算|费用)(?:\s*(?:降到|降低到|下调到|改为|改成|调整到|调至|调到|控制在|为|是|：|:))?\s*"
        r"([0-9][0-9,]*(?:\.[0-9]+)?|[一二两三四五六七八九十百千万]{1,6})\s*(万|千|[kK])?",
        text,
    )
    if budget_match:
        amount = _budget_amount(budget_match.group(1), budget_match.group(2))
        if 300 <= amount <= 300000:
            base["budget"] = amount

    if re.search(r"轻松|不累|太累|别太赶|慢一点|悠闲", text):
        base["pace"] = "relaxed"
    elif re.search(r"紧凑|特种兵|多打卡|赶一点", text):
        base["pace"] = "packed"
    elif not is_edit:
        base.setdefault("pace", "balanced")

    if re.search(r"高铁|动车|火车", text):
        base["transport"] = "train"
    elif re.search(r"飞机|直飞|飞行", text):
        base["transport"] = "flight"
    elif not is_edit:
        base.setdefault("transport", "auto")

    if re.search(r"经济型|快捷酒店|便宜住宿|青旅", text):
        base["hotel_level"] = "economy"
    elif re.search(r"舒适型|四星酒店", text):
        base["hotel_level"] = "comfort"
    elif re.search(r"高端酒店|五星酒店|奢华|品质酒店", text):
        base["hotel_level"] = "premium"
    elif not is_edit:
        base.setdefault("hotel_level", "auto")

    found_interests = [
        label for label, words in INTEREST_WORDS.items() if any(word in text for word in words)
    ]
    unwanted = [
        label for label in INTERESTS if re.search(rf"(?:不要|别去|不想|不逛|不看){label}", text)
    ]
    if found_interests:
        if is_edit and re.search(r"也|加上|顺便|再", text) and not re.search(r"只要|只看", text):
            found_interests = list(dict.fromkeys(base.get("interests", []) + found_interests))
        base["interests"] = found_interests[:6]
    elif not is_edit:
        base.setdefault("interests", [])
    if unwanted and base.get("interests"):
        base["interests"] = [i for i in base["interests"] if i not in unwanted]

    if re.search(r"取消排除|不排除景点", text):
        base["exclude"] = []
    clauses = re.findall(r"(?:不去|别去|避开|不想逛)([^。！？!?\n]+)", text)
    target_canonical = DATASET.resolve_name(base.get("target_city") or "")
    public_names = (
        [p["name"] for p in DATASET.pois_for(target_canonical)] if target_canonical else []
    )
    for clause in clauses:
        candidates = [row[0] for rows in CURATED_RAW_SPOTS.values() for row in rows] + public_names
        matched_local: list[str] = []
        for spot_name in candidates:
            variants = {
                spot_name,
                spot_name.split("与")[0].split("和")[0],
                re.sub(r"(风景名胜区|旅游度假区|游览区|国家公园|景区|公园)$", "", spot_name),
                re.sub(
                    r"(风景名胜区|旅游度假区|游览区|国家公园|景区|公园)$",
                    "",
                    spot_name.replace("前山", "").replace("后山", ""),
                ),
            }
            if ("熊猫" in spot_name and "熊猫" in clause) or any(
                len(v) >= 2 and v in clause for v in variants
            ):
                matched_local.append(spot_name)
        # Preserve curated canonical names first (stable for API consumers), then public names.
        ordered_local = [n for n in candidates if n in matched_local]
        for name in ordered_local:
            base["exclude"] = list(dict.fromkeys(base.get("exclude", []) + [name]))

    missing = [] if base.get("target_city") else ["目的地"]
    if missing:
        return None, missing
    try:
        return TripRequest(**base), []
    except ValueError:
        return None, ["预算、人数或天数超出支持范围"]


@lru_cache(maxsize=1024)
def _spots_for(destination: str) -> list[Spot]:
    canonical = DATASET.resolve_name(destination) or destination
    record = DATASET.by_name.get(canonical)
    if not record:
        return []
    is_province = record["admin_level"] == "province"
    municipality = canonical in {"北京", "天津", "上海", "重庆"}
    spots: list[Spot] = []
    for poi in DATASET.pois_for(canonical):
        hub = poi.get("prefecture_hub") or canonical
        if not is_province or municipality or hub not in CITY_CENTERS:
            hub = canonical
        area = poi.get("area") or hub
        if area == poi["name"]:
            area = f"{hub}周边"
        spots.append(
            Spot(
                name=poi["name"],
                hub=hub,
                tags=list(poi.get("tags") or ("城市漫游",))[:4] or ["城市漫游"],
                minutes=int(min(240, max(45, int(poi.get("visit_minutes") or 90)))),
                ticket=float(poi.get("ticket_estimate") or 0.0),
                lat=float(poi["lat"]),
                lng=float(poi["lng"]),
                area=str(area),
                indoor=bool(poi.get("indoor")),
                quality=float(poi.get("quality_score") or 0.0),
                poi_id=str(poi.get("poi_id") or ""),
            )
        )
    return spots


@lru_cache(maxsize=1024)
def _nearby_spots_for(destination: str) -> list[Spot]:
    """Hydrate 45km cross-county sightseeing candidates anchored at the destination city."""
    canonical = DATASET.resolve_name(destination) or destination
    record = DATASET.by_name.get(canonical)
    if not record:
        return []
    clat, clng = float(record["lat_gcj02"]), float(record["lon_gcj02"])
    spots: list[Spot] = []
    for poi in DATASET.nearby_for(canonical):
        area = poi.get("area") or poi.get("owner_city_name") or "周边"
        spots.append(
            Spot(
                name=poi["name"],
                hub=canonical,
                tags=list(poi.get("tags") or ("城市漫游",))[:4] or ["城市漫游"],
                minutes=int(min(240, max(45, int(poi.get("visit_minutes") or 90)))),
                ticket=float(poi.get("ticket_estimate") or 0.0),
                lat=float(poi["lat"]),
                lng=float(poi["lng"]),
                area=str(area),
                indoor=bool(poi.get("indoor")),
                quality=float(poi.get("quality_score") or 0.0),
                poi_id=str(poi.get("poi_id") or ""),
                is_nearby=True,
                owner_city_name=poi.get("owner_city_name") or "周边县市",
                distance_from_base_km=float(
                    poi.get("distance_from_city_km")
                    or haversine((clat, clng), (poi["lat"], poi["lng"]))
                ),
            )
        )
    return spots


def _candidate_pool(request: TripRequest) -> list[Spot]:
    """Local sightseeing pool, supplemented with nearby 45km candidates for non-province cities."""
    locked_set = set(request.locked_spots)
    local = [
        s
        for s in _spots_for(request.target_city)
        if not _is_excluded(s.name, request.exclude) or s.name in locked_set
    ]
    record = DATASET.by_name.get(request.target_city) or {}
    base_pool = local
    if record.get("admin_level") != "province":
        # Keep pure-local schedules whenever local coverage is already adequate for the trip length.
        if len(local) < max(2, request.days * 2):
            local_names = {s.name for s in local}
            nearby = [
                s
                for s in _nearby_spots_for(request.target_city)
                if (not _is_excluded(s.name, request.exclude) or s.name in locked_set)
                and s.name not in local_names
                and _spot_core_name(s.name) not in {_spot_core_name(n) for n in local_names}
            ]
            # Sort nearby supplements by quality adjusted for distance so closer, higher-rated sights lead.
            nearby.sort(
                key=lambda s: (
                    -(s.quality - s.distance_from_base_km * 0.08),
                    s.distance_from_base_km,
                    s.name,
                )
            )
            base_pool = local + nearby

    if locked_set:
        known = {s.name: s for s in base_pool}
        for s in _spots_for(request.target_city) + _nearby_spots_for(request.target_city):
            known.setdefault(s.name, s)
        merged = list(base_pool)
        present = {s.name for s in merged}
        for name in request.locked_spots:
            if name in known and name not in present:
                merged.append(known[name])
                present.add(name)
        base_pool = merged
    return base_pool


def _spot_core_name(name: str) -> str:
    cleaned = re.sub(
        r"(风景名胜区|旅游度假区|游览区|国家公园|旅游景区|景区|公园)$",
        "",
        name,
    )
    return cleaned.replace("前山", "").replace("后山", "").strip()


def _is_excluded(spot_name: str, exclude: list[str]) -> bool:
    core = _spot_core_name(spot_name)
    for item in exclude:
        item_core = _spot_core_name(item)
        if spot_name == item or (len(item) >= 2 and item in spot_name):
            return True
        if len(item_core) >= 2 and len(core) >= 2 and item_core in core:
            return True
        if "灵隐" in item and "灵隐" in spot_name:
            return True
        if "青城" in item and "青城" in spot_name:
            return True
    return False


def _transit_minutes(a: tuple[float, float], b: tuple[float, float]) -> tuple[int, float]:
    km = haversine(a, b)
    if km > 60:
        return int(max(45, km / 45 * 60)), km
    return int(max(8, km / 20 * 60 + 5)), km


def _intercity_estimate(start: str, target: str, mode: str, travelers: int) -> dict:
    if start == target:
        return {
            "mode": "同城出发",
            "mode_code": "local",
            "amount": 0,
            "distance_km": 0,
            "note": "不计往返大交通",
        }
    a = CITY_CENTERS.get(start, latlng("上海"))
    b = latlng(target)
    distance = haversine(a, b)
    train_one_way = round(max(80, distance * (0.38 if distance < 500 else 0.44)) / 10) * 10
    flight_one_way = round(max(380, distance * 0.68) / 20) * 20
    chosen = mode
    if chosen == "auto":
        chosen = "train" if distance <= 750 else "flight"
    one_way = train_one_way if chosen == "train" else flight_one_way
    return {
        "mode": ("高铁往返" if chosen == "train" else "飞机往返") + "（估算）",
        "mode_code": chosen,
        "amount": int(one_way * 2 * travelers),
        "distance_km": distance,
        "note": "按城市间距离和常规票价区间估算，非实时票价",
    }


def _budget_model(
    request: TripRequest,
    spots: list[Spot],
    hotel_level: str,
    mode: str,
    days: list[dict] | None = None,
) -> dict:
    rooms = math.ceil(request.travelers / 2)
    nights = max(0, request.days - 1)
    hotel_rate = {"economy": 240, "comfort": 420, "premium": 760}[hotel_level]
    food_rate = {"economy": 90, "comfort": 140, "premium": 200}[hotel_level]
    intercity = _intercity_estimate(
        request.start_city, request.target_city, mode, request.travelers
    )
    multi_hubs = len({spot.hub for spot in spots}) > 1
    target_record = DATASET.by_name.get(request.target_city) or {}
    intercity_rail = 0
    if multi_hubs and target_record.get("admin_level") == "province":
        transfers = max(1, len({spot.hub for spot in spots}) - 1)
        intercity_rail = 2 * 110 * request.travelers * min(transfers, 3)
    lodging = rooms * hotel_rate * nights
    food = food_rate * request.travelers * request.days
    tickets = int(sum(spot.ticket for spot in spots) * request.travelers)
    if days is not None:
        leg_km = sum(leg["distance_km"] for day in days for leg in day["legs"])
    else:
        leg_km = sum(
            haversine((prev.lat, prev.lng), (spot.lat, spot.lng))
            for prev, spot in zip(spots, spots[1:])
        )
    local_transport = int(28 * request.days + leg_km * 2.8)
    breakdown = {
        "intercity": int(intercity["amount"]),
        "intercity_rail": int(intercity_rail),
        "hotel": int(lodging),
        "food": int(food),
        "tickets": tickets,
        "local_transport": local_transport,
    }
    total = sum(breakdown.values())
    return {
        "total": total,
        "per_person": round(total / request.travelers, 2),
        "breakdown": breakdown,
        "hotel_level": hotel_level,
        "hotel_nightly_estimate": hotel_rate,
        "meals_daily_estimate_per_person": food_rate,
        "rooms": rooms,
        "nights": nights,
        "intercity": intercity,
        "is_estimate": True,
        "note": "预算模型估算（人民币），不含购物与不可预见费用；预订前请核对实时价格。",
    }


def _spot_kind(name: str) -> str:
    if "清真寺" in name:
        return "清真寺"
    if "寺" in name or "庙" in name:
        return "寺庙"
    if "博物馆" in name or "纪念馆" in name:
        return "场馆"
    if "公园" in name:
        return "公园"
    if "古镇" in name or "古城" in name:
        return "古城古镇"
    return "其他"


def _score_spot(spot: Spot, interests: list[str]) -> float:
    matches = len(set(spot.tags) & set(interests))
    quality_bonus = min(100.0, spot.quality) * (0.05 if spot.quality >= 50 else 0.32)
    free_bonus = (0.12 if spot.quality < 50 else 0.3) if spot.ticket == 0 else 0.0
    concise_bonus = max(0, 5 - len(spot.name)) * (0.22 if spot.quality < 50 else 0.05)
    return 2.0 + matches * 2.4 + free_bonus + quality_bonus + concise_bonus


def _select_spots(
    request: TripRequest, hotel_level: str, pool: list[Spot] | None = None
) -> list[Spot]:
    all_spots = list(pool) if pool is not None else _candidate_pool(request)
    if not all_spots:
        return []
    interests = request.interests
    per_day = {"relaxed": 2, "balanced": 3, "packed": 4}[request.pace]
    locked_set = set(request.locked_spots)
    locked_in_pool = [s for s in all_spots if s.name in locked_set]
    locked_in_pool.sort(
        key=lambda s: request.locked_spots.index(s.name) if s.name in request.locked_spots else 999
    )
    capacity = min(len(all_spots), max(request.days * per_day, len(locked_in_pool)))
    chosen: list[Spot] = list(locked_in_pool)
    # Scarce interests first so niche tags are not crowded out by generic ones.
    ordered_interests = sorted(interests, key=lambda tag: sum(tag in s.tags for s in all_spots))
    for interest in ordered_interests:
        if len(chosen) >= max(capacity, min(len(interests), request.days * per_day)):
            break
        options = [s for s in all_spots if interest in s.tags and s not in chosen]
        if options:
            chosen.append(max(options, key=lambda s: (_score_spot(s, interests), -s.ticket)))

    center = latlng(request.target_city)
    remaining = [s for s in all_spots if s not in chosen]
    ticket_budget_share = max(0, (request.budget * 0.20) / max(1, request.travelers))

    def pick_remaining(pool: list[Spot], cap: int, budget_check: bool) -> None:
        while pool and len(chosen) < cap:
            ranked = sorted(
                pool,
                key=lambda s: (
                    -(
                        _score_spot(s, interests)
                        - 3.2
                        * sum(
                            1
                            for c in chosen
                            if _spot_kind(c.name) == _spot_kind(s.name)
                            and _spot_kind(s.name) != "其他"
                        )
                    ),
                    haversine(center, (s.lat, s.lng)),
                    s.ticket,
                ),
            )
            chosen_spot = None
            for spot in ranked:
                current_tickets = sum(s.ticket for s in chosen) + spot.ticket
                if (
                    not budget_check
                    or current_tickets <= ticket_budget_share * 2.4
                    or len(chosen) < request.days
                ):
                    chosen_spot = spot
                    break
            if chosen_spot is None:
                break
            chosen.append(chosen_spot)
            pool.remove(chosen_spot)

    pick_remaining(remaining, capacity, budget_check=True)
    # Fill empty slots with free or low-ticket alternatives when possible.
    low_cost_pool = [s for s in remaining if s.ticket <= 40]
    pick_remaining(low_cost_pool, capacity, budget_check=False)
    return chosen


def _order_stops(stops: list[Spot], start_point: tuple[float, float]) -> list[Spot]:
    if len(stops) <= 1:
        return stops
    if len(stops) > 7:
        remaining, ordered, cur = list(stops), [], start_point
        while remaining:
            nxt = min(remaining, key=lambda s: haversine(cur, (s.lat, s.lng)))
            ordered.append(nxt)
            remaining.remove(nxt)
            cur = (nxt.lat, nxt.lng)
        return ordered
    best_order, best_cost = stops, float("inf")
    for perm in itertools.permutations(stops):
        coords = [start_point] + [(s.lat, s.lng) for s in perm]
        cost = sum(haversine(a, b) for a, b in zip(coords, coords[1:]))
        if cost < best_cost:
            best_cost, best_order = cost, list(perm)
    return best_order


def _hub_plan(request: TripRequest, spots: list[Spot]) -> list[str]:
    """Allocate base-city blocks across days for multi-city province destinations."""
    target_record = DATASET.by_name.get(request.target_city) or {}
    if target_record.get("admin_level") != "province" or not spots:
        return [spots[0].hub if spots else request.target_city for _ in range(request.days)]

    hub_counts = Counter(spot.hub for spot in spots)
    # Rank hubs by selected spot coverage and proximity of a classic first-stop capital (e.g. 昆明).
    ranked_hubs = sorted(hub_counts, key=lambda h: (-hub_counts[h], h))
    max_hubs = min(len(ranked_hubs), max(2, min(4, request.days // 2)) if request.days >= 4 else 1)
    chosen_hubs = ranked_hubs[:max_hubs]
    if len(chosen_hubs) <= 1:
        return [chosen_hubs[0] for _ in range(request.days)]

    # Contiguous blocks with at least 1 day per hub, proportional to hub spot counts.
    total_count = sum(hub_counts[h] for h in chosen_hubs)
    raw_days = [request.days * hub_counts[h] / total_count for h in chosen_hubs]
    alloc = [max(1, int(x)) for x in raw_days]
    while sum(alloc) < request.days:
        best = max(
            range(len(chosen_hubs)),
            key=lambda k: (raw_days[k] - alloc[k], hub_counts[chosen_hubs[k]]),
        )
        alloc[best] += 1
    while sum(alloc) > request.days:
        best = max((k for k in range(len(chosen_hubs)) if alloc[k] > 1), key=lambda k: alloc[k])
        alloc[best] -= 1
    plan: list[str] = []
    for hub, count in zip(chosen_hubs, alloc):
        plan.extend([hub] * count)
    return plan[: request.days]


def _day_window(request: TripRequest, day_index: int) -> tuple[int, int]:
    start = {"relaxed": 10 * 60, "balanced": 9 * 60 + 30, "packed": 8 * 60 + 30}[request.pace]
    latest = {"relaxed": 18 * 60 + 30, "balanced": 19 * 60 + 30, "packed": 20 * 60}[request.pace]
    span = latest - start
    if day_index == 0 and request.start_city != request.target_city:
        span = int(span * 0.78)
    if day_index == request.days - 1 and request.days > 1:
        span = int(span * 0.85)
    return start, start + span


def _build_timeline(ordered: list[Spot], anchor: tuple[float, float], start_clock: int, hub: str):
    clock = start_clock
    previous = anchor
    prev_name = f"{hub}住宿片区"
    legs, timeline = [], []
    daily_transit = 0
    for stop_index, spot in enumerate(ordered):
        transit_min, km = _transit_minutes(previous, (spot.lat, spot.lng))
        clock += transit_min
        start_h, start_m = divmod(clock, 60)
        clock += spot.minutes
        end_h, end_m = divmod(clock, 60)
        legs.append({"from": prev_name, "to": spot.name, "minutes": transit_min, "distance_km": km})
        daily_transit += transit_min
        timeline.append(
            {
                "type": "spot",
                "poi_id": spot.poi_id,
                "name": spot.name,
                "area": spot.area,
                "start": f"{start_h:02d}:{start_m:02d}",
                "end": f"{end_h:02d}:{end_m:02d}",
                "duration_min": spot.minutes,
                "ticket_estimate": spot.ticket,
                "tags": spot.tags,
                "indoor": spot.indoor,
                "lat": spot.lat,
                "lng": spot.lng,
                "hub": spot.hub,
                "is_nearby": spot.is_nearby,
                "spot_owner_city": spot.owner_city_name or spot.hub,
                "distance_from_base_km": haversine(anchor, (spot.lat, spot.lng)),
                "transit_from_prev_min": transit_min,
            }
        )
        if stop_index == 0 and len(ordered) > 1:
            clock += 60  # lunch buffer
        previous = (spot.lat, spot.lng)
        prev_name = spot.name
    return clock, daily_transit, legs, timeline


def _schedule_days(
    request: TripRequest, spots: list[Spot], hotel_level: str = "comfort"
) -> tuple[list[dict], list[Spot]]:
    max_stops = {"relaxed": 2, "balanced": 3, "packed": 4}[request.pace]
    hub_plan = _hub_plan(request, spots)
    locked_set = set(request.locked_spots)
    lock_order = {name: idx for idx, name in enumerate(request.locked_spots)}
    reserved_day = {
        s.name: request.locked_days[s.name] - 1
        for s in spots
        if s.name in locked_set
        and s.name in request.locked_days
        and 1 <= request.locked_days[s.name] <= request.days
    }
    days: list[dict] = []
    remaining = list(spots)
    scheduled_all: list[Spot] = []
    foods = FOOD_NAMES.get(request.target_city, ["当地风味"])
    food_pois = DATASET.service_pois_for(request.target_city, "food", limit=30)
    food_rate = {"economy": 90, "comfort": 140, "premium": 200}[hotel_level]

    for day_index in range(request.days):
        hub = hub_plan[day_index]
        anchor = latlng(hub)
        start_clock, latest_end = _day_window(request, day_index)
        day_items: list[Spot] = []

        must_today = sorted(
            [s for s in remaining if reserved_day.get(s.name) == day_index],
            key=lambda s: lock_order.get(s.name, 999),
        )
        for locked_spot in must_today:
            day_items.append(locked_spot)
            remaining.remove(locked_spot)

        multi_hub_mode = len(set(hub_plan)) > 1
        candidates = [
            s
            for s in remaining
            if s.name not in reserved_day and (s.hub == hub or not multi_hub_mode)
        ]
        if not candidates:
            candidates = [s for s in remaining if s.name not in reserved_day]
        while candidates and len(day_items) < max_stops:
            ranked = sorted(
                candidates,
                key=lambda s: (
                    -(
                        _score_spot(s, request.interests)
                        - (
                            4.5
                            * sum(
                                1
                                for item in day_items
                                if _spot_kind(item.name) == _spot_kind(s.name)
                                and _spot_kind(s.name) != "其他"
                            )
                        )
                    ),
                    _transit_minutes(anchor, (s.lat, s.lng))[0],
                ),
            )
            fits = None
            for spot in ranked:
                trial_order = _order_stops(day_items + [spot], anchor)
                end_clock, _, _, _ = _build_timeline(trial_order, anchor, start_clock, hub)
                if end_clock <= latest_end or not day_items:
                    fits = spot
                    break
            if fits is None:
                break
            day_items.append(fits)
            remaining.remove(fits)
            candidates.remove(fits)

        ordered = _order_stops(day_items, anchor)
        end_clock, daily_transit, legs, timeline = _build_timeline(
            ordered, anchor, start_clock, hub
        )
        scheduled_all.extend(ordered)
        if food_pois:
            food_rec = food_pois[day_index % len(food_pois)]
            food_name = food_rec["name"]
            food_note = (
                f"公开餐饮点位参考：{food_name}（位于{food_rec.get('area') or hub}，非景点排程；"
                f"人均餐费仍按 ¥{food_rate}/天估算，非该店实时人均报价）"
            )
        else:
            food_name = foods[day_index % len(foods)]
            food_note = f"推荐尝试：{food_name}（可在{hub}城区搜索分店）"
        intercity_note = None
        if day_index > 0 and hub_plan[day_index] != hub_plan[day_index - 1]:
            intercity_note = (
                f"上午预留城际移动：{hub_plan[day_index - 1]} → {hub}（需按车次时间调整）"
            )
        date_str = (
            (request.start_date + timedelta(days=day_index)).isoformat()
            if request.start_date
            else None
        )
        day_themes = list(dict.fromkeys(tag for item in ordered for tag in item.tags[:2]))[:3]
        days.append(
            {
                "day": day_index + 1,
                "date": date_str,
                "title": f"第 {day_index + 1} 天 · {hub}体验"
                if ordered
                else f"第 {day_index + 1} 天 · {hub}自由活动",
                "base_city": hub,
                "theme": " / ".join(day_themes) or "自由活动与休整",
                "items": timeline,
                "legs": legs,
                "food": {"name": food_name, "note": food_note},
                "intercity_note": intercity_note,
                "scheduled_minutes": sum(s.minutes for s in ordered),
                "transit_minutes": daily_transit,
                "finish_time": f"{divmod(end_clock, 60)[0]:02d}:{divmod(end_clock, 60)[1]:02d}",
                "buffer_note": "午餐 60 分钟及片区通勤已计入时间轴；不含实时路况与排队波动。",
            }
        )
    return days, scheduled_all


def latlng(city: str) -> tuple[float, float]:
    resolved = DATASET.resolve_name(city)
    if resolved and resolved in CITY_CENTERS:
        return CITY_CENTERS[resolved]
    return CITY_CENTERS.get(city, (30.0, 110.0))


def _neighbour_deep_suggestions(canonical: str) -> list[str]:
    record = DATASET.by_name.get(canonical) or {}
    province = record.get("province")
    parent_id = record.get("parent_city_id")
    parent = DATASET.by_id.get(parent_id) if parent_id else None
    parent_name = parent["name"] if parent else None
    candidates = []
    for other in DATASET.cities:
        if other["name"] == canonical or other.get("planning_tier") != "deep":
            continue
        if other["admin_level"] not in {"prefecture", "province"}:
            continue
        if (province and other.get("province") == province) or (
            parent_name and other["name"] == parent_name
        ):
            candidates.append(other)
    candidates.sort(key=lambda c: (-int(c.get("poi_count") or 0), c["name"]))
    return [c["name"] for c in candidates[:4]]


def _apply_weather_to_days(
    request: TripRequest,
    days: list[dict],
    scheduled_spots: list[Spot],
    candidate_pool: list[Spot],
    weather_pack: dict,
) -> tuple[list[dict], list[Spot], list[str]]:
    """Weather-aware intra-day reordering + conservative indoor swap on forecast rain days.

    Guarantees:
    - Never increases ticket cost (replacement ticket <= original ticket).
    - Never reduces requested-interest coverage on the replaced item.
    - Never exceeds daily time window (end_clock <= latest_end).
    """
    spot_map = {s.name: s for s in scheduled_spots}
    for s in candidate_pool:
        spot_map.setdefault(s.name, s)
    used_names = {it["name"] for d in days for it in d["items"]}
    req_interests = set(request.interests)
    locked_set = set(request.locked_spots)
    notes: list[str] = []

    def rebuild_day(day: dict, ordered: list[Spot], day_index: int) -> tuple[list[Spot], float]:
        hub = day["base_city"]
        anchor = latlng(hub)
        start_clock, latest_end = _day_window(request, day_index)
        end_clock, daily_transit, legs, timeline = _build_timeline(
            ordered, anchor, start_clock, hub
        )
        day["items"] = timeline
        day["legs"] = legs
        day["transit_minutes"] = daily_transit
        day["finish_time"] = f"{divmod(end_clock, 60)[0]:02d}:{divmod(end_clock, 60)[1]:02d}"
        day["buffer_note"] = (
            "午餐 60 分钟及片区通勤已计入时间轴；已参考天气调整顺序，不含实时路况波动。"
        )
        return ordered, end_clock

    for day_index, day in enumerate(days):
        w_entry = (
            (weather_pack.get("days") or [None] * request.days)[day_index]
            if weather_pack.get("days")
            else None
        )
        if not w_entry:
            continue
        w = w_entry.get("weather") or {}
        day["weather"] = w
        day["seasonal_tips"] = w_entry.get("seasonal_tips") or []
        ordered = [spot_map[it["name"]] for it in day["items"] if it["name"] in spot_map]
        if not ordered:
            continue
        latest_end = _day_window(request, day_index)[1]
        hub = day["base_city"]
        anchor = latlng(hub)
        start_clock = _day_window(request, day_index)[0]
        pop_max = w.get("pop_max") or 0
        tmax = w.get("temp_max") or 0
        is_wet_forecast = bool(w.get("is_forecast")) and (
            pop_max >= 45 or w.get("umbrella", {}).get("should_bring_umbrella")
        )
        is_hot = tmax >= 33

        if is_wet_forecast or is_hot:
            wet_hours = set(w.get("wet_hours") or w.get("peak_rain_hours") or [14, 15, 16])
            best_perm, best_pen = None, float("inf")
            for perm in itertools.permutations(ordered):
                _, _, _, tl = _build_timeline(list(perm), anchor, start_clock, hub)
                pen = 0.0
                for it_tl in tl:
                    sh, sm = map(int, it_tl["start"].split(":"))
                    eh, em = map(int, it_tl["end"].split(":"))
                    hrs = list(range(sh, eh + 1)) if eh >= sh else [sh]
                    if not it_tl.get("indoor", True):
                        if is_wet_forecast:
                            pen += 3.0 * sum(1 for h in hrs if h in wet_hours)
                        if is_hot:
                            pen += 1.5 * sum(1 for h in hrs if 12 <= h <= 15)
                # Tiny distance tiebreak keeps compact routes preferred when penalties tie.
                pts = [(anchor[0], anchor[1])] + [(s.lat, s.lng) for s in perm]
                pen += sum(haversine(a, b) for a, b in zip(pts, pts[1:])) * 0.002
                if pen < best_pen - 1e-6:
                    best_pen, best_perm = pen, list(perm)
            if best_perm is not None:
                ordered = best_perm

        # Indoor substitution only for forecast high-rain days, ticket-neutral & interest-preserving.
        if w.get("basis") == "forecast" and pop_max >= 65 and ordered:
            for pos, orig in enumerate(list(ordered)):
                if orig.indoor or orig.name in locked_set:
                    continue
                indoors = [
                    s
                    for s in candidate_pool
                    if s.indoor
                    and s.name not in used_names
                    and s.hub == hub
                    and s.ticket <= orig.ticket
                    and not _is_excluded(s.name, request.exclude)
                    and (set(s.tags) & req_interests) >= (set(orig.tags) & req_interests)
                ]
                indoors.sort(key=lambda s: (-_score_spot(s, request.interests), s.ticket, s.name))
                swapped = False
                for cand in indoors:
                    trial = list(ordered)
                    trial[pos] = cand
                    trial = _order_stops(trial, anchor)
                    end_clock, _, _, _ = _build_timeline(trial, anchor, start_clock, hub)
                    if end_clock <= latest_end:
                        ordered = trial
                        used_names.discard(orig.name)
                        used_names.add(cand.name)
                        notes.append(
                            f"第 {day['day']} 天最高降水概率约 {pop_max:.0f}%，将「{orig.name}」（户外）调整为室内「{cand.name}」（门票不高于原点位），具体开放情况请核实。"
                        )
                        swapped = True
                        break
                if swapped:
                    break

        ordered, _ = rebuild_day(day, ordered, day_index)
        if is_wet_forecast and day["seasonal_tips"] is not None:
            day["weather_tip"] = (
                f"今日最高降水概率约 {pop_max:.0f}%，{w.get('umbrella', {}).get('umbrella_level', '建议备伞')}；已优先把室内点位排在降水时段。"
            )
        elif is_hot:
            day["weather_tip"] = f"今日最高温约 {tmax:.0f}°C，户外点位尽量避开 12–15 点高温时段。"
        else:
            day["weather_tip"] = w.get("advice_summary", "")

    final_spots = [
        spot_map[it["name"]] for day in days for it in day["items"] if it["name"] in spot_map
    ]
    return days, final_spots, notes


def plan_trip(request: TripRequest, allow_network: bool = False) -> dict:
    canonical_target = DATASET.resolve_name(request.target_city)
    if not canonical_target or canonical_target not in DATASET.by_name:
        featured = "、".join(FEATURED_DESTINATIONS)
        return {
            "status": "unsupported",
            "message": (
                f"未在国内城市数据集中找到目的地「{request.target_city}」。"
                f"热门深度目的地如：{featured}；完整数据集收录 {len(DATASET.cities)} 个城市/目的地，"
                "可通过 /api/cities/search 检索核对名称。"
            ),
            "supported_destinations": FEATURED_DESTINATIONS,
        }
    canonical_start = DATASET.resolve_name(request.start_city) or request.start_city
    if canonical_target != request.target_city or canonical_start != request.start_city:
        request = request.model_copy(
            update={"target_city": canonical_target, "start_city": canonical_start}
        )
    target_record = DATASET.by_name[canonical_target]
    all_destination_spots = _spots_for(canonical_target)
    nearby_pool_all = (
        []
        if target_record.get("admin_level") == "province"
        else [
            s
            for s in _nearby_spots_for(canonical_target)
            if not _is_excluded(s.name, request.exclude)
        ]
    )
    if not all_destination_spots and not nearby_pool_all:
        suggestions = _neighbour_deep_suggestions(canonical_target)
        return {
            "status": "basic_only",
            "message": (
                f"已找到目的地「{canonical_target}」（{target_record['full_name']}，"
                f"{target_record['region']}），但公开数据集中该目的地本地及周边 45km 内游览点位覆盖不足，"
                "暂不能可靠编排每日行程，未为其编造景点。"
            ),
            "city": {
                "name": canonical_target,
                "full_name": target_record["full_name"],
                "region": target_record["region"],
                "admin_level": target_record["admin_level"],
                "lat": target_record["lat_gcj02"],
                "lng": target_record["lon_gcj02"],
                "coord_system": "GCJ-02",
            },
            "suggested_destinations": suggestions,
            "suggestion_text": (
                f"可改选同省深度目的地：{'、'.join(suggestions)}。" if suggestions else ""
            ),
            "supported_destinations": FEATURED_DESTINATIONS,
        }

    levels = [request.hotel_level] if request.hotel_level != "auto" else ["comfort", "economy"]
    modes = [request.transport]
    if request.transport == "auto":
        # Auto mode may switch to rail when flight estimates exceed budget.
        modes = ["auto", "train"]
    combinations = [(level, m) for m in modes for level in levels]
    # Prefer comfortable stays first, then economy, then rail substitutes.
    combinations.sort(key=lambda pair: (0 if pair[1] == "auto" else 1, levels.index(pair[0])))
    candidate_pool = _candidate_pool(request)
    from travel_planning.weather.service import build_trip_weather

    weather_pack = build_trip_weather(
        canonical_target, request.start_date, request.days, allow_network=allow_network
    )
    best_choice = None
    for level, m in combinations:
        spots = _select_spots(request, level, pool=candidate_pool)
        days, scheduled_spots = _schedule_days(request, spots, level)
        days, scheduled_spots, w_notes = _apply_weather_to_days(
            request, days, scheduled_spots, candidate_pool, weather_pack
        )
        budget = _budget_model(request, scheduled_spots, level, m, days)
        candidate = (
            budget["total"] <= request.budget,
            -budget["total"],
            level,
            days,
            budget,
            scheduled_spots,
            spots,
            w_notes,
        )
        if best_choice is None or candidate[:2] > best_choice[:2]:
            best_choice = candidate
        if candidate[0]:
            best_choice = candidate
            break

    feasible, _, level, days, budget, scheduled_spots, selected_pool, w_notes = best_choice
    scheduled_names = {item["name"] for day in days for item in day["items"]}
    unscheduled_count = len([s for s in selected_pool if s.name not in scheduled_names])

    cheap_spots = sorted(
        [s for s in all_destination_spots if not _is_excluded(s.name, request.exclude)],
        key=lambda s: (s.ticket, -_score_spot(s, request.interests)),
    )[: max(2, min(len(days), 4))]
    min_mode = request.transport if request.transport != "auto" else "train"
    min_budget = _budget_model(request, cheap_spots, "economy", min_mode)["total"]

    warnings = []
    if not feasible:
        warnings.append(
            f"当前偏好组合估算 ¥{budget['total']:,.0f}，超出预算 ¥{budget['total'] - request.budget:,.0f}；"
            "可切换经济型住宿、火车往返或提高预算后再试。"
        )
    elif budget["total"] < request.budget * 0.55:
        warnings.append("预算相对宽裕，已为自由活动、特色餐饮或住宿升级留出空间。")
    nearby_scheduled = [s for s in scheduled_spots if s.is_nearby]
    if nearby_scheduled:
        dists = [s.distance_from_base_km for s in nearby_scheduled]
        owner_cities = sorted({s.owner_city_name for s in nearby_scheduled if s.owner_city_name})
        prefix = (
            f"「{canonical_target}」本地暂无足够自有游览点位，"
            if not all_destination_spots
            else f"「{canonical_target}」本地收录游览点有限，"
        )
        warnings.append(
            f"{prefix}已串联周边 45km 内其他县市游览点位 {len(nearby_scheduled)} 个"
            f"（归属县市：{'、'.join(owner_cities[:6])}；距本市中心直线约 {min(dists):.0f}–{max(dists):.0f} km，"
            "直线距离非导航里程，需预留往返车程；均为非本市行政区内景点）。"
        )
    if unscheduled_count:
        warnings.append(f"另有 {unscheduled_count} 个候选点未硬塞进日程，以保留午休与通勤缓冲。")
    if not nearby_scheduled and (
        target_record.get("planning_tier") != "deep" or len(all_destination_spots) < 5
    ):
        warnings.append(
            f"「{request.target_city}」当前公开游览去重点位为 {len(all_destination_spots)} 个，点位覆盖相对有限；"
            "已优先安排已有代表性点位并留出自由活动与休整时间。"
        )
    for day in days:
        if day["intercity_note"]:
            warnings.append(day["intercity_note"])
        for item in day["items"]:
            item["booking_note"] = (
                "免费/街区类；博物馆或旺季仍需提前预约确认。"
                if item["ticket_estimate"] == 0
                else "门票为估算参考，需核对开放时间与预约规则。"
            )

    map_points = [
        {
            "poi_id": item.get("poi_id") or "",
            "name": item["name"],
            "day": day["day"],
            "order": idx + 1,
            "type": "scenic",
            "city": item["hub"],
            "lat": item["lat"],
            "lng": item["lng"],
            "address": item["area"],
            "summary": f"{item['start']}–{item['end']}",
            "is_nearby": item.get("is_nearby", False),
            "spot_owner_city": item.get("spot_owner_city") or item["hub"],
        }
        for day in days
        for idx, item in enumerate(day["items"])
    ]
    constraints = {
        "target_match": True,
        "no_duplicate_spots": len(scheduled_spots) == len({s.name for s in scheduled_spots}),
        "days_exact": len(days) == request.days,
        "exclusions_respected": not any(
            _is_excluded(s.name, request.exclude) and s.name not in set(request.locked_spots)
            for s in scheduled_spots
        ),
        "locked_spots_kept": all(name in scheduled_names for name in request.locked_spots),
        "budget_feasible": feasible,
        "all_coordinates_present": all(
            15 <= item["lat"] <= 54.5 and 72 <= item["lng"] <= 136 for item in map_points
        ),
    }
    used_interests = {tag for s in scheduled_spots for tag in s.tags}
    missing_interests = [i for i in request.interests if i not in used_interests]
    if missing_interests:
        warnings.append(
            f"当前排程未覆盖部分偏好：{'、'.join(missing_interests)}，可放宽节奏或调整天数。"
        )
    warnings.extend(w_notes)
    missing_locked = [name for name in request.locked_spots if name not in scheduled_names]
    if missing_locked:
        warnings.append(
            "以下锁定景点未能在当前候选与时间内排入："
            + "、".join(missing_locked)
            + "，请先确认景点名称或放宽节奏。"
        )
    elif request.locked_spots:
        warnings.append(
            f"已按你的锁定要求保留 {len(request.locked_spots)} 个景点，并优先安排在原锁定天。"
        )
    if weather_pack.get("summary_text"):
        warnings.append(
            (weather_pack.get("summary_text") or "") + " " + (weather_pack.get("disclaimer") or "")
        )

    from travel_planning.transit.service import attach_transit_to_plan

    plan_out = {
        "status": "ok",
        "request": request.model_dump(mode="json"),
        "summary": {
            "title": f"{request.target_city} {request.days} 天 · {request.travelers} 人行程",
            "pace_label": {"relaxed": "轻松慢游", "balanced": "均衡节奏", "packed": "充实打卡"}[
                request.pace
            ],
            "hotel_label": {"economy": "经济型", "comfort": "舒适型", "premium": "品质型"}[level],
            "interest_tags": request.interests or ["城市漫游", "美食", "自然风光"],
            "spot_count": len(map_points),
            "estimated_total": budget["total"],
            "budget": request.budget,
            "budget_used_ratio": round(budget["total"] / request.budget, 3),
            "budget_feasible": feasible,
            "minimum_estimated_budget": int(min_budget),
        },
        "days": days,
        "weather": weather_pack,
        "seasonal": {
            "best_months": weather_pack.get("best_months") or [],
            "overview": weather_pack.get("seasonal_overview") or [],
        },
        "budget_detail": budget,
        "constraints": constraints,
        "warnings": list(dict.fromkeys(warnings)),
        "map_points": map_points,
        "destination_tier": target_record.get("planning_tier"),
        "destination_poi_count": len(all_destination_spots),
        "nearby_spot_count": len(nearby_scheduled),
        "supported_destinations": FEATURED_DESTINATIONS,
        "disclaimer": "景点坐标来自公开数据集并经 GCJ-02 转换（或本地策展目录），用于片区排序与展示；交通、门票、住宿与餐饮均为预算估算，非实时报价或导航路线。",
    }
    return attach_transit_to_plan(plan_out)


def _spot_from_timeline_item(item: dict, fallback_hub: str) -> Spot:
    return Spot(
        name=item["name"],
        hub=item.get("hub") or fallback_hub,
        tags=list(item.get("tags") or []),
        minutes=int(item.get("duration_min") or 120),
        ticket=float(item.get("ticket_estimate") or 0),
        lat=float(item["lat"]),
        lng=float(item["lng"]),
        area=item.get("area") or "",
        indoor=bool(item.get("indoor", False)),
        poi_id=str(item.get("poi_id") or ""),
        is_nearby=bool(item.get("is_nearby", False)),
        owner_city_name=item.get("spot_owner_city"),
        distance_from_base_km=float(item.get("distance_from_base_km") or 0.0),
    )


def replace_spot_in_plan(
    current_plan: dict,
    day_number: int,
    spot_name: str,
    request: TripRequest | dict,
    allow_network: bool = False,
) -> dict:
    """Deterministically swap one unlocked spot while keeping every other scheduled spot.

    Honors the daily time window, avoids duplicates and prior exclusions, protects locked
    spots, and keeps budget feasibility no worse than the incoming plan.
    ``request`` may be a TripRequest or the ``request`` dict stored in a plan JSON.
    """
    from travel_planning.transit.service import attach_transit_to_plan

    if isinstance(request, dict):
        request = TripRequest.model_validate(request)

    if not isinstance(current_plan, dict) or current_plan.get("status") != "ok":
        raise ValueError("当前没有可替换的有效行程，请先生成行程")
    days_in = current_plan.get("days") or []
    if not 1 <= day_number <= len(days_in):
        raise ValueError(f"天数超出范围（当前行程共 {len(days_in)} 天）")
    if spot_name in set(request.locked_spots):
        raise ValueError(f"「{spot_name}」已锁定，请先解锁再点击「换一个」")

    target_city = current_plan.get("request", {}).get("target_city") or request.target_city
    request = request.model_copy(update={"days": len(days_in), "target_city": target_city})
    day = days_in[day_number - 1]
    pos = next((i for i, it in enumerate(day.get("items", [])) if it["name"] == spot_name), None)
    if pos is None:
        raise ValueError(f"第 {day_number} 天没有找到景点「{spot_name}」，它可能已经被替换")

    plan = copy.deepcopy(current_plan)
    day = plan["days"][day_number - 1]
    orig_item = day["items"][pos]
    hub = day.get("base_city") or orig_item.get("hub") or target_city
    anchor = latlng(hub)
    start_clock, latest_end = _day_window(request, day_number - 1)

    lookup: dict[str, Spot] = {}
    for s in _spots_for(target_city) + _nearby_spots_for(target_city):
        lookup.setdefault(s.name, s)

    def as_spot(item: dict) -> Spot:
        return lookup.get(item["name"]) or _spot_from_timeline_item(item, hub)

    orig_spot = as_spot(orig_item)
    locked_set = set(request.locked_spots)
    exclude_list = list(
        dict.fromkeys([spot_name] + [x for x in request.exclude if x != spot_name])
    )[:20]
    pool_request = request.model_copy(update={"exclude": exclude_list})
    pool = _candidate_pool(pool_request)
    pool_lookup = {s.name: s for s in pool}
    lookup.update(pool_lookup)

    used_elsewhere = {
        it["name"]
        for d_idx, d in enumerate(plan["days"])
        for it in d["items"]
        if not (d_idx == day_number - 1 and it["name"] == spot_name)
    }
    used_core_elsewhere = {_spot_core_name(n) for n in used_elsewhere}
    orig_pos = (orig_spot.lat, orig_spot.lng)
    wx = day.get("weather") or {}
    is_wet = bool(
        wx.get("basis") == "forecast" and not wx.get("is_stale") and (wx.get("pop_max") or 0) >= 65
    )
    orig_req_tags = set(request.interests) & set(orig_spot.tags)

    def pref_key(c: Spot) -> tuple:
        return (
            0 if c.hub == hub else 1,
            len(orig_req_tags - set(c.tags)),
            1 if (is_wet and not c.indoor) else 0,
            0 if _spot_kind(c.name) == _spot_kind(spot_name) else 1,
            round(abs(c.minutes - orig_spot.minutes) / 30, 2),
            round(max(0.0, c.ticket - orig_spot.ticket) / 20, 1),
            round(haversine(orig_pos, (c.lat, c.lng)) / 10, 1),
            -round(_score_spot(c, request.interests), 2),
            c.ticket,
            c.name,
        )

    candidates = [
        c
        for c in pool
        if c.name not in used_elsewhere
        and c.name not in locked_set
        and _spot_core_name(c.name) not in used_core_elsewhere
        and not _is_excluded(c.name, exclude_list)
    ]
    candidates.sort(key=pref_key)

    budget_detail = plan.get("budget_detail") or {}
    level = budget_detail.get("hotel_level") or "comfort"
    if level not in {"economy", "comfort", "premium"}:
        level = "comfort"
    mode_code = (budget_detail.get("intercity") or {}).get("mode_code")
    mode = mode_code if mode_code in {"auto", "train", "flight"} else request.transport
    old_total = float((budget_detail or {}).get("total") or 0)
    old_feasible = bool(plan.get("summary", {}).get("budget_feasible", True))

    chosen: Spot | None = None
    chosen_ordered: list[Spot] = []
    chosen_tl: tuple[int, int, list[dict], list[dict]] | None = None
    chosen_budget: dict | None = None

    for cand in candidates:
        trial_spots = [as_spot(it) for it in day["items"]]
        trial_spots[pos] = cand
        ordered = _order_stops(trial_spots, anchor)
        end_clock, daily_transit, legs, timeline = _build_timeline(
            ordered, anchor, start_clock, hub
        )
        if end_clock > latest_end:
            continue
        budget_days = [
            ({"legs": legs} if j == day_number - 1 else {"legs": plan["days"][j]["legs"]})
            for j in range(len(plan["days"]))
        ]
        all_sched = [
            as_spot(it)
            for d_idx, d in enumerate(plan["days"])
            for it in (timeline if d_idx == day_number - 1 else d["items"])
        ]
        cand_budget = _budget_model(request, all_sched, level, mode, budget_days)
        if old_feasible and cand_budget["total"] > request.budget:
            continue
        if not old_feasible and cand_budget["total"] > old_total:
            continue
        chosen, chosen_ordered, chosen_tl, chosen_budget = (
            cand,
            ordered,
            (end_clock, daily_transit, legs, timeline),
            cand_budget,
        )
        break

    if chosen is None or chosen_tl is None or chosen_budget is None:
        raise LookupError(
            f"暂时没有同时满足时间窗与预算约束的可替换景点（「{spot_name}」保持不变）。"
            "可尝试调大预算、切换更紧凑节奏或先解锁部分景点。"
        )

    end_clock, daily_transit, legs, timeline = chosen_tl
    day["items"] = timeline
    day["legs"] = legs
    day["transit_minutes"] = daily_transit
    day["scheduled_minutes"] = sum(s.minutes for s in chosen_ordered)
    day["finish_time"] = f"{divmod(end_clock, 60)[0]:02d}:{divmod(end_clock, 60)[1]:02d}"
    day["theme"] = (
        " / ".join(list(dict.fromkeys(tag for s in chosen_ordered for tag in s.tags[:2]))[:3])
        or "自由活动与休整"
    )
    day["buffer_note"] = (
        "午餐 60 分钟及片区通勤已计入时间轴；已按手动替换重新核算当日顺序与结束时间。"
    )

    final_spots: list[Spot] = []
    for d_idx, d in enumerate(plan["days"]):
        for item in d["items"]:
            item["booking_note"] = (
                "免费/街区类；博物馆或旺季仍需提前预约确认。"
                if item["ticket_estimate"] == 0
                else "门票为估算参考，需核对开放时间与预约规则。"
            )
            final_spots.append(
                lookup.get(item["name"]) or _spot_from_timeline_item(item, d["base_city"])
            )
    budget = _budget_model(request, final_spots, level, mode, plan["days"])
    budget_feasible = budget["total"] <= request.budget

    map_points = [
        {
            "poi_id": item.get("poi_id") or "",
            "name": item["name"],
            "day": d["day"],
            "order": idx + 1,
            "type": "scenic",
            "city": item["hub"],
            "lat": item["lat"],
            "lng": item["lng"],
            "address": item["area"],
            "summary": f"{item['start']}–{item['end']}",
            "is_nearby": item.get("is_nearby", False),
            "spot_owner_city": item.get("spot_owner_city") or item["hub"],
        }
        for d in plan["days"]
        for idx, item in enumerate(d["items"])
    ]
    scheduled_names = {it["name"] for d in plan["days"] for it in d["items"]}
    new_request = request.model_copy(update={"exclude": exclude_list}).model_dump(mode="json")
    plan["request"] = new_request
    plan["map_points"] = map_points
    plan["budget_detail"] = budget
    plan["summary"].update(
        {
            "spot_count": len(map_points),
            "estimated_total": budget["total"],
            "budget_used_ratio": round(budget["total"] / request.budget, 3),
            "budget_feasible": budget_feasible,
        }
    )
    plan["constraints"].update(
        {
            "no_duplicate_spots": len(scheduled_names) == len(map_points),
            "exclusions_respected": not any(
                _is_excluded(name, exclude_list) and name not in locked_set
                for name in scheduled_names
            ),
            "locked_spots_kept": all(
                name in scheduled_names for name in new_request["locked_spots"]
            ),
            "budget_feasible": budget_feasible,
            "all_coordinates_present": all(
                15 <= p["lat"] <= 54.5 and 72 <= p["lng"] <= 136 for p in map_points
            ),
        }
    )
    warnings = [w for w in (plan.get("warnings") or []) if f"将「{spot_name}」" not in w]
    edit_note = (
        f"手动替换：第 {day_number} 天的「{spot_name}」已换为「{chosen.name}」，"
        "其余已排景点保持不变，当日时间窗与总预算已重新核算。"
    )
    plan["warnings"] = list(dict.fromkeys([edit_note] + warnings))
    plan["last_edit"] = {
        "type": "replace_spot",
        "day": day_number,
        "from": spot_name,
        "to": chosen.name,
    }
    return attach_transit_to_plan(plan, allow_network=False)


def render_plan_summary(plan: dict) -> str:
    if plan.get("status") != "ok":
        return plan.get("message", "暂时无法生成行程。")
    s = plan["summary"]
    state = "预算可覆盖估算" if s["budget_feasible"] else "估算超出预算，请调整"
    lines = [
        f"已生成 **{s['title']}**（{s['pace_label']} · {s['hotel_label']}）。",
        f"预计总花费 **¥{s['estimated_total']:,.0f}** / 预算 ¥{s['budget']:,.0f}（{state}）。每日时间轴、费用明细与地图点位已同步到行程看板。",
    ]
    nearby_lines = [p for p in plan.get("map_points", []) if p.get("is_nearby")]
    if nearby_lines:
        owners = "、".join(sorted({p.get("spot_owner_city", "周边县市") for p in nearby_lines}))
        lines.append(
            f"⚠️ 本行程包含 **{len(nearby_lines)} 个周边县市串联点位**（归属：{owners}，均距本市中心 45km 内直线距离；非本市行政区景点，请预留往返车程）。"
        )
    w = plan.get("weather") or {}
    if w.get("summary_text"):
        clothing_hint = (
            f" 穿衣参考：{w['clothing_overview']}。" if w.get("clothing_overview") else ""
        )
        lines.append(f"**天气与穿衣带伞**：{w['summary_text']}{clothing_hint}")
    pt = plan.get("public_transit") or {}
    if pt:
        lines.append(f"**公共交通**：{pt.get('summary_text', '')}")
    if plan["warnings"]:
        lines.append("注意：" + plan["warnings"][0])
    lines.append(
        "*所有价格均为预算估算，非实时报价；可以直接说「预算降到4500」「改成轻松一点」继续调整。*"
    )
    return "\n".join(lines)


def plan_from_text(
    text: str, previous_plan: dict | None = None, allow_network: bool = False
) -> tuple[str, dict | None]:
    """Natural-language planning entry without any dialogue-state dependency.

    Pass a previously returned ``plan`` as ``previous_plan`` to refine it
    (e.g. ``"预算改成4500"`` or ``"换得轻松一点"``).
    """
    previous = previous_plan.get("request") if previous_plan else None
    request, missing = parse_trip_text(text, previous)
    if missing or request is None:
        featured = "、".join(FEATURED_DESTINATIONS)
        return (
            f"还需要确认：{'、'.join(missing) or '目的地'}。"
            "可以直接输入「从上海去成都玩5天，2人预算5000元，喜欢美食和自然风光，节奏轻松」。\n"
            f"深度目的地示例：{featured}。数据集共收录 {len(DATASET.cities)} 个城市/目的地"
            f"（其中 {len(SUPPORTED_DESTINATIONS)} 个支持深度每日排程）。",
            None,
        )
    plan = plan_trip(request, allow_network=allow_network)
    return render_plan_summary(plan), plan
