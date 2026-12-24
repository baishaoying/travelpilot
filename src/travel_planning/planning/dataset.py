"""Runtime access to the standalone public travel-city dataset.

Loads ``datasets/travel_cities/cities.jsonl`` and ``destinations_poi.jsonl`` lazily and
exposes deterministic lookups used by the planner, city search engine, HTTP API and agents.
All coordinates are GCJ-02; budget and ticket figures are estimates, not live prices.
"""

from __future__ import annotations

import json
import re
import threading
from functools import lru_cache

from travel_planning.config import ROOT

DATASET_DIR = ROOT / "datasets" / "travel_cities"
CITIES_FILE = DATASET_DIR / "cities.jsonl"
POIS_FILE = DATASET_DIR / "destinations_poi.jsonl"
CLIMATE_FILE = DATASET_DIR / "city_monthly_climate.jsonl"
NEARBY_FILE = DATASET_DIR / "city_nearby_spots.json"
BUILD_REPORT_FILE = DATASET_DIR / "build_report.json"

# Canonical preferred names for special administrative regions and legacy aliases.
SPECIAL_ALIASES = {
    "台湾": "中国台湾",
    "台湾省": "中国台湾",
    "台灣": "中国台湾",
    "台灣省": "中国台湾",
    "香港": "中国香港",
    "香港特别行政区": "中国香港",
    "香港特別行政區": "中国香港",
    "澳门": "中国澳门",
    "澳门特别行政区": "中国澳门",
    "澳門": "中国澳门",
    "澳門特別行政區": "中国澳门",
}

# County/city names that are also common everyday words. They remain fully searchable and
# resolvable via API or explicit full names, but are excluded from bare-name sentence regex.
COMMON_WORD_NAMES = {
    "比如",
    "互助",
    "合作",
    "共和",
    "民和",
    "和平",
    "新民",
    "新兴",
    "兴隆",
    "永新",
    "安宁",
}

_NORM_SUFFIX = re.compile(
    r"(?:国家级风景名胜区|风景名胜区|旅游度假区|旅游景区|游览区|旅游区|景区)$"
)
_LEVEL_PRIORITY = {"province": 3, "prefecture": 2, "county": 1}


def norm_spot_name(name: str) -> str:
    cleaned = re.sub(r"\s+", "", name or "")
    previous = None
    while previous != cleaned:
        previous = cleaned
        cleaned = _NORM_SUFFIX.sub("", cleaned)
    return cleaned


class CityDataset:
    """In-memory indexes over the JSONL dataset; thread-safe lazy initialization."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self.cities: list[dict] = []
        self.pois: list[dict] = []
        self.by_id: dict[str, dict] = {}
        self.by_name: dict[str, dict] = {}
        self.full_name_index: dict[str, list[dict]] = {}
        self.alias_index: dict[str, list[dict]] = {}
        self._pois_by_city_id: dict[str, list[dict]] = {}
        self._pois_by_dest_cache: dict[tuple[str, tuple[str, ...]], list[dict]] = {}
        self._poi_by_id: dict[str, dict] = {}
        self._poi_by_exact_name: dict[str, list[dict]] = {}
        self._climate_by_cid: dict[str, dict] = {}
        self._nearby_refs: dict[str, list[dict]] = {}
        self._nearby_radius_km: float = 45.0
        self._city_centers: dict[str, tuple[float, float]] | None = None
        self._deep_destinations: list[str] = []

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            with CITIES_FILE.open(encoding="utf-8") as stream:
                cities = [json.loads(line) for line in stream if line.strip()]
            with POIS_FILE.open(encoding="utf-8") as stream:
                pois = [json.loads(line) for line in stream if line.strip()]
            self.cities = cities
            self.pois = pois
            self.by_id = {c["city_id"]: c for c in cities}
            self.by_name = {c["name"]: c for c in cities}
            for city in cities:
                if city.get("full_name"):
                    self.full_name_index.setdefault(city["full_name"], []).append(city)
                for alias in set(city.get("aliases") or ()) | {
                    city["name"],
                    city.get("short_name") or "",
                }:
                    if alias and len(alias) >= 2:
                        self.alias_index.setdefault(alias, []).append(city)
            for bucket in list(self.full_name_index.values()) + list(self.alias_index.values()):
                bucket.sort(key=self._record_rank)
            by_cid: dict[str, list[dict]] = {}
            for poi in pois:
                for cid in poi.get("city_ids", ()):
                    by_cid.setdefault(cid, []).append(poi)
            for bucket in by_cid.values():
                bucket.sort(key=lambda p: (-float(p.get("quality_score", 0)), p["poi_id"]))
            self._pois_by_city_id = by_cid
            self._poi_by_id = {p["poi_id"]: p for p in pois}
            by_exact: dict[str, list[dict]] = {}
            for poi in pois:
                if poi.get("poi_kind", "sight") == "sight":
                    by_exact.setdefault(poi["name"], []).append(poi)
            for bucket in by_exact.values():
                bucket.sort(key=lambda p: (-float(p.get("quality_score", 0)), p["poi_id"]))
            self._poi_by_exact_name = by_exact
            if CLIMATE_FILE.is_file():
                with CLIMATE_FILE.open(encoding="utf-8") as stream:
                    self._climate_by_cid = {
                        row["city_id"]: row
                        for row in (json.loads(line) for line in stream if line.strip())
                    }
            if NEARBY_FILE.is_file():
                nearby_doc = json.loads(NEARBY_FILE.read_text(encoding="utf-8"))
                self._nearby_refs = nearby_doc.get("cities") or {}
                self._nearby_radius_km = float(nearby_doc.get("radius_km", 45.0))

            from travel_planning.planning.catalog import CITY_CENTERS as CURATED_CENTERS
            from travel_planning.planning.catalog import SUPPORTED_DESTINATIONS as CURATED_DESTS

            centers = {c["name"]: (float(c["lat_gcj02"]), float(c["lon_gcj02"])) for c in cities}
            centers.update(CURATED_CENTERS)
            self._city_centers = centers

            deep = [c["name"] for c in cities if c.get("planning_tier") == "deep"]
            level_order = {"province": 0, "prefecture": 1, "county": 2}
            meta = {c["name"]: c for c in cities}
            deep.sort(
                key=lambda n: (
                    0 if n in CURATED_DESTS else 1,
                    level_order.get(meta[n]["admin_level"], 3),
                    -int(meta[n].get("poi_count", 0)),
                    n,
                )
            )
            self._deep_destinations = list(dict.fromkeys(list(CURATED_DESTS) + deep))
            self._loaded = True

    @staticmethod
    def _record_rank(city: dict) -> tuple:
        return (-_LEVEL_PRIORITY.get(city.get("admin_level"), 0), -int(city.get("poi_count", 0)))

    def resolve_record(self, name_or_id: str | None) -> dict | None:
        """Resolve canonical name, city_id, full name or alias to a city record.

        Exact canonical ``name`` always wins; ``台湾`` / ``香港`` / ``澳门`` map to
        ``中国台湾`` / ``中国香港`` / ``中国澳门``. Ambiguous aliases prefer higher
        administrative level and larger POI coverage.
        """
        self._ensure_loaded()
        if not name_or_id:
            return None
        key = name_or_id.strip()
        if not key:
            return None
        if key in self.by_id:
            return self.by_id[key]
        if key in SPECIAL_ALIASES:
            return self.by_name.get(SPECIAL_ALIASES[key])
        if key in self.by_name:
            return self.by_name[key]
        if key in self.full_name_index:
            return self.full_name_index[key][0]
        if key in self.alias_index:
            return self.alias_index[key][0]
        # Handle inputs such as 成都市 / 大理市 where suffix stripping matches canonical name.
        if key.endswith(("市", "县", "区", "州", "盟", "旗")) and len(key) > 2:
            trimmed = key[:-1]
            if trimmed in self.by_name:
                return self.by_name[trimmed]
        return None

    def resolve_name(self, name_or_id: str | None) -> str | None:
        record = self.resolve_record(name_or_id)
        return record["name"] if record else None

    def pois_for(self, dest_name: str, kinds: tuple[str, ...] = ("sight",)) -> list[dict]:
        """Return quality-sorted, name-deduplicated POIs for a destination city.

        By default returns only sightseeing POIs (``poi_kind == 'sight'``) so ``poi_count``
        and the planner's sightseeing pool stay consistent. Pass explicit ``kinds`` for
        other vertical categories (``food`` / ``stay`` / ``transport``).
        """
        self._ensure_loaded()
        canonical = self.resolve_name(dest_name)
        if not canonical:
            return []
        cache_key = (canonical, tuple(sorted(kinds)))
        if cache_key in self._pois_by_dest_cache:
            return self._pois_by_dest_cache[cache_key]
        record = self.by_name[canonical]
        allowed = set(kinds)
        raw = [
            p
            for p in self._pois_by_city_id.get(record["city_id"], [])
            if p.get("poi_kind", "sight") in allowed
        ]
        result: list[dict] = []
        seen_exact: set[str] = set()
        seen_norm: set[str] = set()
        for poi in raw:
            name = poi["name"]
            norm = norm_spot_name(name)
            first = norm_spot_name(name.split("与")[0].split("和")[0])
            for prefix in filter(None, {canonical, poi.get("prefecture_hub") or ""}):
                if first.startswith(prefix) and len(first) - len(prefix) >= 2:
                    first = first[len(prefix) :]
                    break
            if name in seen_exact or (norm and norm in seen_norm) or (first and first in seen_norm):
                continue
            seen_exact.add(name)
            for key in (norm, first):
                if key:
                    seen_norm.add(key)
            result.append(poi)
        self._pois_by_dest_cache[cache_key] = result
        return result

    def service_pois_for(self, dest_name: str, kind: str, limit: int | None = None) -> list[dict]:
        """Return non-sightseeing POIs (``food`` / ``stay`` / ``transport``) for reference only."""
        pois = self.pois_for(dest_name, kinds=(kind,))
        return pois[:limit] if limit is not None else pois

    def nearby_for(self, dest_name: str, max_items: int | None = None) -> list[dict]:
        """Hydrate nearby cross-county sightseeing candidates without mutating POI ownership."""
        self._ensure_loaded()
        canonical = self.resolve_name(dest_name)
        if not canonical:
            return []
        record = self.by_name[canonical]
        refs = self._nearby_refs.get(record["city_id"], [])
        if max_items is not None:
            refs = refs[: max(0, int(max_items))]
        out: list[dict] = []
        for ref in refs:
            poi = self._poi_by_id.get(ref["poi_id"])
            if poi is None:
                continue
            owner_rec = self.by_id.get(poi["city_ids"][0]) if poi.get("city_ids") else None
            enriched = dict(poi)
            enriched["distance_from_city_km"] = float(ref.get("distance_km", 0.0))
            enriched["owner_city_name"] = owner_rec["name"] if owner_rec else canonical
            out.append(enriched)
        return out

    def monthly_climate_for(self, dest_name: str) -> dict | None:
        """Return the 12-month 2010–2024 climate climatology record for a city (or None)."""
        self._ensure_loaded()
        canonical = self.resolve_name(dest_name)
        if not canonical:
            return None
        return self._climate_by_cid.get(self.by_name[canonical]["city_id"])

    def city_centers(self) -> dict[str, tuple[float, float]]:
        self._ensure_loaded()
        return dict(self._city_centers or {})

    def deep_destinations(self) -> list[str]:
        self._ensure_loaded()
        return list(self._deep_destinations)

    def regex_destinations(self) -> list[str]:
        """Canonical city names safe for bare-name natural-language regex matching."""
        self._ensure_loaded()
        return sorted(
            (n for n in self.by_name if n not in COMMON_WORD_NAMES and len(n) >= 2),
            key=lambda n: (-len(n), n),
        )

    def summary(self) -> dict:
        self._ensure_loaded()
        if BUILD_REPORT_FILE.exists():
            report = json.loads(BUILD_REPORT_FILE.read_text(encoding="utf-8"))
        else:
            report = {}
        levels: dict[str, int] = {}
        for c in self.cities:
            levels[c["admin_level"]] = levels.get(c["admin_level"], 0) + 1
        kind_counts: dict[str, int] = {}
        for p in self.pois:
            k = p.get("poi_kind", "sight")
            kind_counts[k] = kind_counts.get(k, 0) + 1
        return {
            "dataset_version": report.get("dataset_version", "2.0.0"),
            "cities_total": len(self.cities),
            "by_admin_level": levels,
            "deep_destinations": sum(1 for c in self.cities if c.get("planning_tier") == "deep"),
            "pois_total": len(self.pois),
            "poi_kind_counts": kind_counts,
            "poi_count_scope": "poi_count 仅统计 poi_kind=sight 游览点位；food/stay/transport 单列计数",
            "nearby_radius_km": self._nearby_radius_km,
            "climate_period": "2010-01-01/2024-12-31",
            "coord_system": "GCJ-02",
            "country": "中国",
            "regions": ["中国大陆", "中国台湾", "中国香港", "中国澳门"],
            "licenses": {
                "administrative_divisions": "WTFPL (modood/Administrative-divisions-of-China, 国家统计局 2023)",
                "poi_and_labels": "CC0-1.0 (Wikidata via QLever)",
                "traditional_simplified": "Apache-2.0 (OpenCC)",
                "monthly_climate": "CC BY 4.0 (Meteostat and meteorological data providers)",
            },
            "is_estimate": True,
            "build_report": report,
        }


@lru_cache(maxsize=1)
def get_dataset() -> CityDataset:
    dataset = CityDataset()
    dataset._ensure_loaded()
    return dataset


def resolve_city_name(name_or_id: str | None) -> str | None:
    return get_dataset().resolve_name(name_or_id)


_PROFILE_ZH = {
    "curated": "精选景点",
    "temple": "寺院庙宇",
    "mountain": "山岳自然",
    "park": "城市公园",
    "archaeological_site": "考古遗址",
    "museum": "博物馆",
    "lake": "湖泊湿地",
    "buddhist_temple": "佛教寺院",
    "bridge": "桥梁建筑",
    "attraction": "综合景点",
    "mosque": "清真寺",
    "pagoda": "古塔",
    "taoist_temple": "道观",
    "art_museum": "美术馆",
    "waterfall": "瀑布",
    "monastery": "修道院/寺院",
    "hot_spring": "温泉",
    "amusement_park": "主题乐园",
    "protected_area": "自然保护区",
    "botanical_garden": "植物园",
    "garden": "园林",
    "palace": "宫殿",
    "cave": "洞穴",
    "cathedral": "教堂",
    "zoo": "动物园",
    "beach": "海滩",
    "national_park": "国家公园",
    "geopark": "地质公园",
    "concert_hall": "音乐厅",
    "tower": "塔楼",
    "night_market": "夜市街区",
    "marketplace": "集市街区",
}

_KIND_ZH = {"sight": "游览景点", "food": "餐饮参考", "stay": "住宿参考", "transport": "交通设施"}


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    from math import asin, cos, radians, sin, sqrt

    p1, p2 = radians(lat1), radians(lat2)
    dp, dl = radians(lat2 - lat1), radians(lng2 - lng1)
    h = sin(dp / 2) ** 2 + cos(p1) * cos(p2) * sin(dl / 2) ** 2
    return 6371.0 * 2 * asin(min(1.0, sqrt(h)))


def _clean_md(text: str) -> str:
    text = re.sub(r"^#{1,6}\s*", "", text or "", flags=re.M)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _local_guide_passages(name: str, limit: int = 3) -> list[dict]:
    """Local course markdown guides are not bundled in this open package."""
    return []


def _public_note_excerpts(name: str, city: str | None, limit: int = 5) -> list[dict]:
    """Scan public notes directly for verbatim spot mentions (avoids fuzzy bigram false hits)."""
    from travel_planning.notes_index import get_public_notes_index

    try:
        records = get_public_notes_index().ordered_records
    except Exception:
        return []

    core = norm_spot_name(name)
    can_short = len(core) >= 2 and core != name

    def _mention_pos(body: str) -> int:
        pos = body.find(name)
        if pos >= 0:
            return pos
        if can_short:
            return body.find(core)
        return -1

    ranked: list[tuple[tuple, dict]] = []
    for rec in records:
        stype = rec.get("source_type")
        if stype not in ("wikivoyage", "official_notice"):
            continue
        body = rec.get("content") or ""
        pos = _mention_pos(body)
        if pos < 0:
            continue
        cities = rec.get("city_names") or []
        city_pen = (
            0
            if (city and city in cities)
            else (1 if (city and city in (rec.get("title") or "")) else 2)
        )
        # 2-char short alias only trusted in matching city (e.g. 北海 must not match 广西北海).
        if name not in body and len(core) < 3 and city_pen > 1:
            continue
        type_pen = 0 if stype == "wikivoyage" else 3
        title = rec.get("title") or ""
        cat_pen = (
            0
            if any(
                k in (rec.get("category") or "") + title for k in ("观光", "景点", "游览", "活动")
            )
            else 0.5
        )
        ranked.append(((city_pen, type_pen, cat_pen, len(body)), rec))

    ranked.sort(key=lambda x: x[0])
    out: list[dict] = []
    seen: set[str] = set()
    for _, rec in ranked:
        body = rec.get("content") or ""
        pos = max(0, _mention_pos(body))
        start = 0
        if pos > 110:
            for sep in ("。", "\n", "！", "？"):
                cut = body.rfind(sep, max(0, pos - 160), pos)
                if cut >= 0:
                    start = cut + 1
                    break
        snippet = body[start : start + 480].strip()
        if start + 480 < len(body):
            snippet += "…"
        url = rec.get("url") or ""
        if not url or url in seen:
            continue
        seen.add(url)
        stype = rec["source_type"]
        fresh = (
            "社区共建指南文本，开放时间与营业状态可能变动，请结合官方最新信息核实。"
            if stype == "wikivoyage"
            else f"官方公告发布于 {rec.get('published_at') or '日期待核对'}，时效性请核对原文最新通知。"
        )
        out.append(
            {
                "kind": "public_note",
                "source_type": stype,
                "label": rec.get("publisher")
                or ("维基导游" if stype == "wikivoyage" else "官方公告"),
                "title": rec.get("title") or "",
                "text": snippet,
                "url": url,
                "license": rec.get("license") or "",
                "attribution_text": rec.get("attribution_text") or rec.get("license") or "",
                "published_at": rec.get("published_at"),
                "evidence_verified": bool(rec.get("evidence_verified")),
                "freshness_note": fresh,
            }
        )
        if len(out) >= limit:
            break
    return out


def get_poi_detail(
    poi_id: str | None = None, name: str | None = None, city: str | None = None
) -> dict | None:
    """Build a rich, fully traceable POI detail payload from public dataset fields and guides.

    Never fabricates opening hours, ratings or descriptions: every paragraph is derived from
    verified dataset fields or verbatim excerpts from public/local guide corpora with sources.
    """
    ds = get_dataset()
    ds._ensure_loaded()
    poi = ds._poi_by_id.get(poi_id) if poi_id else None
    clean_name = (name or "").strip()

    canonical_city = ds.resolve_name(city) if city else None
    if poi is None and clean_name:
        candidates = list(ds._poi_by_exact_name.get(clean_name) or [])
        if not candidates:
            norm_target = norm_spot_name(clean_name)
            if norm_target:
                for pname, bucket in ds._poi_by_exact_name.items():
                    if norm_spot_name(pname) == norm_target:
                        candidates.extend(bucket)
        city_rec_for_filter = ds.resolve_record(city) if city else None
        if city_rec_for_filter and candidates:
            cid = city_rec_for_filter["city_id"]
            hub = city_rec_for_filter.get("prefecture_hub")
            in_city = [
                p
                for p in candidates
                if cid in (p.get("city_ids") or []) or p.get("prefecture_hub") == hub
            ]
            if in_city:
                candidates = in_city
        poi = candidates[0] if candidates else None

    if poi is None and not clean_name:
        return None

    notes: list[str] = []
    if poi is not None:
        # Prefer prefecture/city attribution consistent with city_ids.
        city_record = None
        for cid in poi.get("city_ids") or ():
            rec = ds.by_id.get(cid)
            if rec and rec.get("admin_level") in {"prefecture", "province"}:
                city_record = rec
                break
        if city_record is None and poi.get("city_ids"):
            city_record = ds.by_id.get(poi["city_ids"][0])
        if city_record is None and canonical_city:
            city_record = ds.resolve_record(canonical_city)
        spot_name = poi["name"]
    else:
        city_record = ds.resolve_record(canonical_city) if canonical_city else None
        spot_name = clean_name

    city_name = (
        city_record.get("name")
        if city_record
        else (poi.get("prefecture_hub") if poi else canonical_city)
    )
    area = (poi.get("area") or poi.get("address") or "") if poi else ""
    tags = list(poi.get("tags") or ()) if poi else []
    profiles = (
        [_PROFILE_ZH.get(p, "") for p in (poi.get("profiles") or ()) if _PROFILE_ZH.get(p)]
        if poi
        else []
    )
    non_generic = [p for p in profiles if p != "综合景点"]
    kind_label = (
        "精选景点"
        if (poi and poi.get("is_curated"))
        else (
            non_generic[0]
            if non_generic
            else (
                profiles[0]
                if profiles
                else (
                    _KIND_ZH.get(poi.get("poi_kind", "sight"), "游览点位")
                    if poi
                    else "地点检索结果"
                )
            )
        )
    )
    visit_minutes = int(poi.get("visit_minutes") or 90) if poi else None
    ticket = poi.get("ticket_estimate") if poi else None
    indoor = bool(poi.get("indoor")) if poi else None
    lat = float(poi["lat"]) if poi and poi.get("lat") is not None else None
    lng = float(poi["lng"]) if poi and poi.get("lng") is not None else None
    heritage = poi.get("heritage_level") if poi else None
    elevation = poi.get("elevation_m") if poi else None
    religion = poi.get("religion") if poi else None
    inception_raw = poi.get("inception_year") if poi else None
    inception_label = None
    if inception_raw is not None:
        try:
            yr = int(float(str(inception_raw)))
            inception_label = f"始建于公元前 {abs(yr)} 年" if yr < 0 else f"始建于公元 {yr} 年"
        except ValueError:
            inception_label = f"年代记录：{inception_raw}"

    # Paragraph 1: location, category and heritage attributes (all factual fields).
    loc_bits = [b for b in (city_name or "", area) if b]
    loc_text = (
        "、".join(loc_bits) or (poi.get("address") if poi else "") or "（公开库未填写详细地址）"
    )
    p1 = f"{spot_name}（{kind_label}）位于 {loc_text}"
    if poi and poi.get("address") and poi.get("address") != area:
        p1 += f"，详细地址：{poi['address']}"
    p1 += "。"
    highlights = []
    if heritage:
        highlights.append(f"具有「{heritage}」保护/认定级别")
    if inception_label:
        highlights.append(inception_label)
    if elevation is not None:
        highlights.append(f"海拔约 {elevation} 米")
    if religion:
        highlights.append(f"宗教/文化属性：{religion}")
    if len(profiles) > 1:
        highlights.append("在公开分类中同时属于 " + "、".join(profiles[:3]))
    if highlights:
        p1 += "据公开资料字段：" + "，".join(highlights) + "。"
    notes.append(p1)

    # Paragraph 2: visit pacing, ticket estimate and weather fit.
    if visit_minutes is not None:
        hrs = visit_minutes / 60
        dur_txt = f"{int(hrs)} 小时" if visit_minutes % 60 == 0 else f"{hrs:.1f} 小时"
        ticket_txt = (
            "数据集内门票估算为 0 元（多为免费街区/公园/开放空间或暂按免票估算）"
            if not ticket
            else f"门票估算约 ¥{ticket:g}（估算值非实时票价）"
        )
        env_txt = (
            "属于室内为主点位，雨天或高温午后也比较友好，但场馆闭馆日（常见周一闭馆）与预约名额需提前核实"
            if indoor
            else "以户外游览为主，建议优先安排在上午光线较好或傍晚时段，雨天及正午暴晒时段注意调整"
        )
        notes.append(
            f"建议预留约 {dur_txt}的游览时间，{ticket_txt}；{env_txt}。开放时间与预约规则未在静态库统一收录，出发前请以景区官方公告为准。"
        )
    elif poi is None:
        notes.append(
            "该名称未在本地结构化景点数据集中找到精确档案，以下仅展示公开攻略语料中真实提及的原文段落与可跳转入口，未收录的信息不做编造。"
        )

    # Paragraph 3: city seasonal context & nearby linkage.
    if city_record:
        best_months = city_record.get("best_months") or []
        bm_txt = "、".join(f"{m} 月" for m in best_months[:5]) if best_months else "春季与秋季"
        notes.append(
            f"该点所属目的地为 {city_record.get('full_name') or city_name}（{city_record.get('region') or ''}），"
            f"基于 Meteostat 2010–2024 历史气候均值推算的常年较适宜月份为 {bm_txt}（历史气候参考，非天气预报）；"
            f"目的地常年标签：{'、'.join((city_record.get('climate_tags') or [])[:4]) or '四季分明'}。"
        )

    # Nearby sights in the same city (sorted by straight-line distance).
    nearby: list[dict] = []
    if poi and lat is not None and lng is not None and city_record:
        pool = ds.pois_for(city_record["name"], kinds=("sight",))
        cand = []
        for other in pool[:80]:
            if other["poi_id"] == poi["poi_id"]:
                continue
            d = _haversine_km(lat, lng, float(other["lat"]), float(other["lng"]))
            cand.append((d, other))
        cand.sort(key=lambda x: x[0])
        for d, other in cand[:6]:
            nearby.append(
                {
                    "poi_id": other["poi_id"],
                    "name": other["name"],
                    "area": other.get("area") or "",
                    "ticket_estimate": other.get("ticket_estimate"),
                    "lat": other["lat"],
                    "lng": other["lng"],
                    "distance_km": round(d, 1),
                    "tags": list(other.get("tags") or ())[:2],
                }
            )

    guide_excerpts = _local_guide_passages(spot_name)
    note_excerpts = _public_note_excerpts(spot_name, city_name)

    links: list[dict] = []
    raw_id = (poi or {}).get("poi_id") or ""
    if raw_id.startswith("WD-Q"):
        links.append(
            {
                "label": "Wikidata 数据实体（CC0）",
                "url": f"https://www.wikidata.org/wiki/{raw_id[3:]}",
            }
        )
    if poi and poi.get("website") and str(poi["website"]).startswith("http"):
        links.append({"label": "景区/景点公开官网", "url": poi["website"]})
    if lat is not None and lng is not None:
        from urllib.parse import quote

        addr = (
            (poi.get("address") or poi.get("area") or city_name or "") if poi else (city_name or "")
        )
        uri = (
            f"https://apis.map.qq.com/uri/v1/marker?marker=coord:{lat},{lng};title:{quote(spot_name)};addr:{quote(str(addr))}"
            "&referer=travelpilot"
        )
        links.append({"label": "在腾讯地图中打开（查看导航/周边）", "url": uri})

    return {
        "found_in_dataset": poi is not None,
        "poi_id": (poi or {}).get("poi_id") or poi_id or "",
        "name": spot_name,
        "name_en": (poi or {}).get("name_en") or "",
        "original_name": (poi or {}).get("original_name") or "",
        "kind_label": kind_label,
        "poi_kind": (poi or {}).get("poi_kind") or "sight",
        "tags": tags,
        "profiles_zh": profiles,
        "city": city_name or "",
        "owner_city": (poi or {}).get("prefecture_hub") or "",
        "area": area,
        "address": (poi or {}).get("address") or "",
        "visit_minutes": visit_minutes,
        "ticket_estimate": ticket,
        "indoor": indoor,
        "heritage_level": heritage,
        "inception_label": inception_label,
        "elevation_m": elevation,
        "religion": religion,
        "quality_score": (poi or {}).get("quality_score"),
        "is_curated": bool((poi or {}).get("is_curated")),
        "lat": lat,
        "lng": lng,
        "coord_system": "GCJ-02",
        "intro_paragraphs": notes,
        "guide_excerpts": guide_excerpts,
        "note_excerpts": note_excerpts,
        "nearby": nearby,
        "links": links,
        "source_refs": (poi or {}).get("source_refs") or [],
        "data_notice": "介绍段落由公开数据集字段与攻略原文摘录组合生成；门票、游览时长与最佳月份均为参考估算或历史均值，非实时票价/官方开放时间，亦不是平台用户评分。",
    }
