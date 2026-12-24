"""Pure-Python BM25 retrieval over original FAQ and permissively licensed open datasets.

Sources & licenses are attached to every returned item so callers can show
provenance and license obligations in the chat UI.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from travel_assistant.demo_seed import FAQ_ITEMS

ROOT = Path(__file__).resolve().parents[2]

CC0_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
BY_URL = "https://creativecommons.org/licenses/by/4.0/"

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[一-鿿]")


def tokenize(text: str) -> list[str]:
    """Mixed ASCII word and Chinese unigram/bigram tokenizer (stdlib only)."""
    tokens: list[str] = []
    for chunk in re.findall(r"[A-Za-z0-9]+|[一-鿿]+", text.lower()):
        if chunk.isascii():
            tokens.append(chunk)
        else:
            tokens.extend(list(chunk))
            tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
    return tokens


class KnowledgeIndex:
    """Lazy-loaded in-memory retrieval index."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or ROOT
        self._ready = False
        self.docs: list[dict[str, Any]] = []
        self.df: Counter[str] = Counter()
        self.avgdl = 1.0
        self.cities: set[str] = set()
        self.city_lookup: list[str] = []
        self.sights: list[dict[str, Any]] = []

    def ensure_loaded(self) -> None:
        if self._ready:
            return
        # 1) Original FAQ entries (weighted by repeating question & keywords)
        for item in FAQ_ITEMS:
            text = f"{item['question']} {item['question']} {' '.join(item['keywords'])} {item['answer']}"
            self._add_doc(
                {
                    "kind": "faq",
                    "title": item["question"],
                    "body": item["answer"],
                    "snippet": item["answer"],
                    "origin": "TravelPilot 演示平台原创规则库",
                    "url": "",
                    "license": "CC0-1.0（仓库原创演示文本）",
                    "license_url": CC0_URL,
                    "note": "演示平台参考规则，非法律要约；真实出行请以订单页与官方公告为准。",
                    "city_tags": [],
                    "weight": 1.3,
                    "keywords": list(item["keywords"]),
                    "_text": text,
                }
            )

        # 2) Public travel notes (Wikivoyage CC BY-SA 4.0, gov notices, news meta-only)
        notes_path = self.root / "datasets" / "travel_public_notes" / "public_notes.jsonl"
        if notes_path.is_file():
            with notes_path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    stype = rec.get("source_type", "")
                    title = rec.get("title") or "未命名条目"
                    content = rec.get("content") or ""
                    license_name = rec.get("license") or "见来源页"
                    license_url = rec.get("license_url") or ""
                    if stype == "news_rss_meta":
                        snippet = title
                        note = "仅收录新闻标题、日期与原文链接（正文未收录），详情请点击原文链接。"
                    else:
                        snippet = content[:220] + ("…" if len(content) > 220 else "")
                        note = rec.get("fact_scope_note") or rec.get("attribution_text") or ""
                    self._add_doc(
                        {
                            "kind": "notice" if stype == "official_notice" else "guide",
                            "title": title,
                            "body": content,
                            "snippet": snippet,
                            "origin": rec.get("source") or rec.get("publisher") or stype,
                            "url": rec.get("url") or "",
                            "license": license_name,
                            "license_url": license_url,
                            "note": note,
                            "city_tags": list(rec.get("city_names") or []),
                            "weight": 1.15 if stype == "official_notice" else 0.95,
                            "keywords": [],
                            "_text": f"{title} {' '.join(rec.get('city_names') or [])} {content[:600]}",
                        }
                    )

        # 3) Seasonal travel tips (CC0 1.0)
        tips_path = self.root / "datasets" / "travel_weather" / "seasonal_tips.jsonl"
        if tips_path.is_file():
            with tips_path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    text_body = rec.get("advice_text") or ""
                    self._add_doc(
                        {
                            "kind": "seasonal",
                            "title": rec.get("title") or rec.get("theme") or "时令建议",
                            "body": text_body,
                            "snippet": text_body,
                            "origin": rec.get("source") or "原创时令建议库",
                            "url": "",
                            "license": rec.get("license") or "CC0-1.0",
                            "license_url": CC0_URL,
                            "note": f"时令主题：{rec.get('theme', '')}；美食参考：{rec.get('food_hint', '')}",
                            "city_tags": list(rec.get("cities") or []),
                            "weight": 1.0,
                            "keywords": [],
                            "_text": f"{rec.get('title', '')} {rec.get('theme', '')} {text_body}",
                        }
                    )

        # City dictionary for lightweight NER (longest names matched first)
        cities_path = self.root / "datasets" / "travel_cities" / "cities.jsonl"
        if cities_path.is_file():
            names: set[str] = set()
            with cities_path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    name = rec.get("name") or ""
                    if rec.get("admin_level") in ("province", "prefecture") or rec.get(
                        "is_destination"
                    ):
                        if 2 <= len(name) <= 8:
                            names.add(name)
            self.cities = names
            self.city_lookup = sorted(names, key=len, reverse=True)

        # Sight POIs for spot recommendations
        poi_path = self.root / "datasets" / "travel_cities" / "destinations_poi.jsonl"
        if poi_path.is_file():
            with poi_path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("poi_kind") != "sight":
                        continue
                    self.sights.append(
                        {
                            "name": rec.get("name"),
                            "city": rec.get("prefecture_hub"),
                            "area": rec.get("area"),
                            "indoor": bool(rec.get("indoor")),
                            "ticket": rec.get("ticket_estimate") or 0,
                            "visit_minutes": rec.get("visit_minutes") or 120,
                            "tags": rec.get("tags") or [],
                            "poi_id": rec.get("poi_id"),
                        }
                    )

        self.avgdl = sum(len(d["_tf"].keys()) and sum(d["_tf"].values()) for d in self.docs) / max(
            len(self.docs), 1
        )
        self._ready = True

    def _add_doc(self, doc: dict[str, Any]) -> None:
        # Use Chinese bigrams + ASCII words for lexical scoring to avoid noisy single chars
        toks: list[str] = []
        for chunk in re.findall(r"[A-Za-z0-9]+|[一-鿿]+", doc["_text"].lower()):
            if chunk.isascii():
                toks.append(chunk)
            else:
                toks.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
        tf = Counter(toks)
        doc["_tf"] = tf
        for tok in tf:
            self.df[tok] += 1
        self.docs.append(doc)

    def extract_cities(self, text: str) -> list[str]:
        self.ensure_loaded()
        found: list[str] = []
        masked = text
        for cname in self.city_lookup:
            if cname in masked:
                found.append(cname)
                masked = masked.replace(cname, " ")
        # Also match prefecture hub names (e.g. 成都是 prefecture_hub)
        return found

    def search(
        self, query: str, limit: int = 4, city_filter: list[str] | None = None
    ) -> list[dict[str, Any]]:
        self.ensure_loaded()
        noise_pre = {
            "政策",
            "规则",
            "流程",
            "标准",
            "多少",
            "什么",
            "怎么",
            "如何",
            "你们",
            "我们",
            "是什",
            "么是",
            "策是",
            "一下",
            "这个",
            "一个",
            "请问",
            "可以",
            "是否",
            "哪些",
        }
        q_tokens: Counter[str] = Counter()
        q_bigram_list: list[str] = []
        for chunk in re.findall(r"[A-Za-z0-9]+|[一-鿿]+", query.lower()):
            if chunk.isascii():
                q_tokens[chunk] += 1
            elif len(chunk) == 1:
                q_tokens[chunk] += 1
            else:
                for i in range(len(chunk) - 1):
                    bg = chunk[i : i + 2]
                    q_tokens[bg] += 1
                    if bg not in noise_pre:
                        q_bigram_list.append(bg)
        noise = {
            "政策",
            "规则",
            "流程",
            "标准",
            "多少",
            "什么",
            "怎么",
            "如何",
            "你们",
            "我们",
            "是什",
            "么是",
            "策是",
            "一下",
            "这个",
            "一个",
            "请问",
            "可以",
            "是否",
            "哪些",
        }
        q_tokens = Counter({k: v for k, v in q_tokens.items() if k not in noise})
        cities = city_filter or self.extract_cities(query)
        k1, b, n_docs = 1.2, 0.45, max(len(self.docs), 1)
        scored: list[tuple[float, dict[str, Any]]] = []
        for doc in self.docs:
            score = 0.0
            dl = max(sum(doc["_tf"].values()), 1)
            for tok, qf in q_tokens.items():
                tf = doc["_tf"].get(tok, 0)
                if not tf:
                    continue
                df = self.df.get(tok, 0)
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                score += qf * idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / self.avgdl))
            # Exact keyword matching bonus for specific (non-generic) FAQ keywords
            generic_kw = {"政策", "规则", "流程", "费用", "标准", "注意"}
            kw_bonus = sum(
                14.0 * len(kw)
                for kw in doc.get("keywords", [])
                if kw and kw not in generic_kw and kw in query
            )
            if score <= 0 and kw_bonus <= 0:
                continue
            score = (score + kw_bonus) * doc["weight"]
            if cities and any(c in doc["city_tags"] for c in cities):
                score *= 1.8
            scored.append((score, doc))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        # De-duplicate by title
        results: list[dict[str, Any]] = []
        seen: set[str] = set()
        for score, doc in scored:
            if doc["title"] in seen:
                continue
            seen.add(doc["title"])
            item = {
                k: v
                for k, v in doc.items()
                if k not in ("_text", "_tf", "body", "weight", "keywords")
            }
            item["score"] = round(score, 3)
            # Count non-adjacent matched query bigrams so overlapping slices of one word
            # (e.g. "殖民"+"民地") count as one concept rather than two independent hits.
            hit_positions = sorted(
                pos for pos, tok in enumerate(q_bigram_list) if doc["_tf"].get(tok, 0) > 0
            )
            concepts = 0
            last_pos = -10
            for pos in hit_positions:
                if pos - last_pos > 1:
                    concepts += 1
                last_pos = pos
            item["match_count"] = concepts
            item["kw_hit"] = bool(kw_bonus > 0)
            results.append(item)
            if len(results) >= limit:
                break
        return results

    def faq_by_id(self, faq_id: str) -> dict[str, str] | None:
        for item in FAQ_ITEMS:
            if item["faq_id"] == faq_id:
                return {
                    "title": item["question"],
                    "origin": "TravelPilot 演示平台原创规则库",
                    "url": "",
                    "license": "CC0-1.0（仓库原创演示文本）",
                    "license_url": CC0_URL,
                    "note": "演示平台参考规则，非法律要约；真实出行请以订单页与官方公告为准。",
                }
        return None

    def top_sights(self, city: str, limit: int = 6) -> list[dict[str, Any]]:
        self.ensure_loaded()
        pool = [s for s in self.sights if s.get("city") == city]
        pool.sort(key=lambda s: (s["ticket"] == 0, s["name"] != "故宫"), reverse=False)
        # Prefer well-known POIs via destinations city dataset order (already curated first)
        ordered = pool[:limit] if len(pool) <= limit else pool[:limit]
        return ordered


_INDEX: KnowledgeIndex | None = None


def get_index() -> KnowledgeIndex:
    global _INDEX
    if _INDEX is None:
        _INDEX = KnowledgeIndex()
    return _INDEX


# Re-export common license URLs for other modules
METEOSTAT_LICENSE_URL = BY_URL
