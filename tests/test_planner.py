"""Offline deterministic tests for the standalone travel_planning package."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from travel_planning.config import settings
from travel_planning.planning.dataset import get_poi_detail
from travel_planning.planning.engine import (
    TripRequest,
    parse_trip_text,
    plan_from_text,
    plan_trip,
    replace_spot_in_plan,
)
from travel_planning.transit.service import city_transit_summary
from travel_planning.weather.rules import clothing_advice


class TextPlanningTests(unittest.TestCase):
    def test_parse_natural_request(self) -> None:
        req, missing = parse_trip_text("从上海去成都玩3天，2人预算6000元，喜欢美食和自然风光")
        self.assertIsNotNone(req)
        self.assertEqual(missing, [])
        assert req is not None
        self.assertEqual(req.target_city, "成都")
        self.assertEqual(req.start_city, "上海")
        self.assertEqual(req.days, 3)

    def test_missing_destination_asks_honestly(self) -> None:
        text, plan = plan_from_text("帮我安排一个5天旅行，预算8000")
        self.assertIsNone(plan)
        self.assertIn("目的地", text)

    def test_plan_from_text_refinement_without_dialogue_state(self) -> None:
        summary, plan = plan_from_text("从上海去成都玩3天，预算6000元", allow_network=False)
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan["status"], "ok")
        self.assertIn("成都", summary)
        summary2, plan2 = plan_from_text("预算改成4000元", previous_plan=plan, allow_network=False)
        self.assertIsNotNone(plan2)
        assert plan2 is not None
        self.assertEqual(plan2["request"]["budget"], 4000)
        self.assertEqual(len(plan2["days"]), len(plan["days"]))


class PlanConstraintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._prev_cache = settings.weather_cache_db
        cls._tmp = tempfile.TemporaryDirectory()
        settings.weather_cache_db = str(Path(cls._tmp.name) / "test_cache.db")
        cls.base_plan = plan_trip(
            TripRequest(target_city="成都", days=3, budget=6000, interests=["美食", "历史人文"]),
            allow_network=False,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        settings.weather_cache_db = cls._prev_cache
        cls._tmp.cleanup()

    def test_plan_basic_constraints(self) -> None:
        plan = self.base_plan
        self.assertEqual(plan["status"], "ok")
        self.assertEqual(len(plan["days"]), 3)
        self.assertTrue(plan["constraints"]["no_duplicate_spots"])
        self.assertTrue(plan["constraints"]["days_exact"])
        names = [it["name"] for d in plan["days"] for it in d["items"]]
        self.assertGreaterEqual(len(names), 6)
        self.assertIn("map_points", plan)

    def test_locked_spots_survive_replan(self) -> None:
        first_name = self.base_plan["days"][0]["items"][0]["name"]
        req = TripRequest(
            target_city="成都",
            days=3,
            budget=6000,
            interests=["美食", "历史人文"],
            locked_spots=[first_name],
            locked_days={first_name: 2},
        )
        plan = plan_trip(req, allow_network=False)
        day2_names = [it["name"] for it in plan["days"][1]["items"]]
        self.assertIn(first_name, day2_names)

    def test_replace_spot_preserves_others(self) -> None:
        plan = self.base_plan
        target_day = next(d for d in plan["days"] if len(d["items"]) >= 2)
        old_name = target_day["items"][0]["name"]
        others_before = {it["name"] for it in target_day["items"][1:]}
        new_plan = replace_spot_in_plan(
            plan,
            target_day["day"],
            old_name,
            TripRequest(target_city="成都", days=3, budget=6000, interests=["美食", "历史人文"]),
        )
        after_day = next(d for d in new_plan["days"] if d["day"] == target_day["day"])
        after_names = [it["name"] for it in after_day["items"]]
        self.assertNotIn(old_name, after_names)
        self.assertTrue(others_before.issubset(set(after_names)))
        self.assertEqual(new_plan["last_edit"]["from"], old_name)

    def test_replace_spot_accepts_request_dict(self) -> None:
        _, plan = plan_from_text("从上海去成都玩3天，2人预算6000元，喜欢美食和历史文化")
        target_day = next(d for d in plan["days"] if d["items"])
        old_name = target_day["items"][0]["name"]
        new_plan = replace_spot_in_plan(plan, target_day["day"], old_name, plan["request"])
        self.assertEqual(new_plan["status"], "ok")
        self.assertNotIn(
            old_name, [it["name"] for it in new_plan["days"][target_day["day"] - 1]["items"]]
        )


class OfflineWeatherAndTransitTests(unittest.TestCase):
    def test_clothing_rule(self) -> None:
        d = clothing_advice(temp_min=2.0, temp_max=8.0, precip_sum=4.5, wind_max=15, uv_max=2)
        self.assertIn("items", d)
        self.assertIsInstance(d["items"], list)

    def test_city_transit_summary_local(self) -> None:
        s = city_transit_summary("北京")
        total = s.get("bus_line_records", 0) + s.get("metro_line_records", 0)
        self.assertGreater(total, 0)

    def test_poi_detail_uses_public_notes(self) -> None:
        detail = get_poi_detail(name="故宫博物院", city="北京")
        self.assertIsNotNone(detail)
        assert detail is not None
        self.assertIn("name", detail)


if __name__ == "__main__":
    unittest.main()
