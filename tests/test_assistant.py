"""Offline unit tests for the original travel_assistant dialogue engine and API."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from offline_env import isolate_offline_runtime

from travel_assistant.dialogue import DialogueEngine
from travel_assistant.storage import Storage

isolate_offline_runtime()


class DialogueEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test.db"
        self.storage = Storage(self.db_path)
        self.engine = DialogueEngine(storage=self.storage)
        self.sid = "unit_test_session_a"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_policy_faq_routing_and_source(self) -> None:
        r = self.engine.handle(self.sid, "退改签手续费怎么算？")
        self.assertEqual(r["intent"], "knowledge")
        self.assertIn("20%", r["text"])
        self.assertTrue(r["sources"])
        self.assertIn("license", r["sources"][0])

    def test_refund_arrival_faq(self) -> None:
        r = self.engine.handle(self.sid, "退款多久到账？")
        self.assertEqual(r["intent"], "knowledge")
        self.assertIn("3–7", r["text"])
        self.assertIn("24", r["text"])

    def test_order_query_slot_fill_and_unknown_retry(self) -> None:
        r1 = self.engine.handle(self.sid, "帮我查一下订单")
        self.assertEqual(r1["intent"], "task")
        self.assertEqual(r1["active_task"], "订单查询")
        self.assertIn("订单号", r1["text"])

        r_bad = self.engine.handle(self.sid, "TP9999999")
        self.assertEqual(r_bad["active_task"], "订单查询")
        self.assertIn("没有找到", r_bad["text"])

        r2 = self.engine.handle(self.sid, "TP2026001")
        self.assertIsNone(r2["active_task"])
        self.assertEqual(len(r2["orders"]), 1)
        self.assertEqual(r2["orders"][0]["status"], "待出行")
        self.assertIn("4,760", r2["text"])

    def test_side_question_does_not_drop_active_task(self) -> None:
        self.engine.handle(self.sid, "帮我查一下订单")
        side = self.engine.handle(self.sid, "退款多久到账？")
        self.assertEqual(side["intent"], "knowledge")
        self.assertEqual(side["active_task"], "订单查询")
        self.assertIn("回到刚才", side["text"])

        done = self.engine.handle(self.sid, "订单号是 TP2026002")
        self.assertIsNone(done["active_task"])
        self.assertIn("北京", done["text"])

    def test_task_interruption_pause_and_resume(self) -> None:
        self.engine.handle(self.sid, "帮我查一下订单")
        plan_reply = self.engine.handle(self.sid, "从上海去成都玩3天，2人预算6000元")
        self.assertEqual(plan_reply["intent"], "plan")
        self.assertIn("订单查询", plan_reply["paused_tasks"])
        self.assertIsNotNone(plan_reply["paused_hint"])

        resume = self.engine.handle(self.sid, "继续")
        self.assertEqual(resume["active_task"], "订单查询")
        self.assertIn("继续办理", resume["text"])

        done = self.engine.handle(self.sid, "TP2026001")
        self.assertIsNone(done["active_task"])
        self.assertTrue(done["orders"])

    def test_refund_confirm_cancel_and_apply(self) -> None:
        # Cancel path
        self.engine.handle(self.sid, "我要退款")
        confirm1 = self.engine.handle(self.sid, "TP2026002")
        self.assertIn("确认退款", confirm1["text"])
        cancelled = self.engine.handle(self.sid, "取消")
        self.assertIsNone(cancelled["active_task"])
        self.assertEqual(self.storage.get_order("TP2026002")["status"], "待出行")

        # Confirm path updates local DB order status
        self.engine.handle(self.sid, "我要退款 TP2026002")
        applied = self.engine.handle(self.sid, "确认退款")
        self.assertIn("退款审核中", applied["text"])
        self.assertEqual(self.storage.get_order("TP2026002")["status"], "退款审核中")
        queried = self.engine.handle(self.sid, "查一下订单 TP2026002")
        self.assertEqual(queried["orders"][0]["status"], "退款审核中")

    def test_non_refundable_product_blocked(self) -> None:
        r = self.engine.handle(self.sid, "我要退款 TP2026004")
        self.assertEqual(r["intent"], "task")
        self.assertIn("不可退", r["text"])
        self.assertIsNone(r["active_task"])
        self.assertEqual(self.storage.get_order("TP2026004")["status"], "待出行")

    def test_product_consult_filter(self) -> None:
        r = self.engine.handle(self.sid, "推荐成都的旅游套餐")
        self.assertEqual(r["intent"], "task")
        self.assertGreaterEqual(len(r["products"]), 2)
        self.assertTrue(all(p["city"] == "成都" for p in r["products"]))

    def test_plan_and_budget_followup_persisted(self) -> None:
        r1 = self.engine.handle(self.sid, "从上海去成都玩3天，2人预算6000元，喜欢美食")
        self.assertEqual(r1["intent"], "plan")
        self.assertEqual(len(r1["plan"]["days"]), 3)

        r2 = self.engine.handle(self.sid, "预算改成5000元")
        self.assertEqual(r2["intent"], "plan")
        self.assertAlmostEqual(float(r2["plan"]["request"]["budget"]), 5000.0)

        # Unrelated policy question keeps itinerary on board
        r3 = self.engine.handle(self.sid, "酒店一般几点退房？")
        self.assertEqual(r3["intent"], "knowledge")
        self.assertIsNotNone(r3["plan"])
        self.assertAlmostEqual(float(r3["plan"]["request"]["budget"]), 5000.0)

    def test_session_isolation(self) -> None:
        self.engine.handle("session_A", "帮我查一下订单")
        r_other = self.engine.handle("session_B", "退改签政策是什么？")
        self.assertIsNone(r_other["active_task"])
        self.assertEqual(r_other["intent"], "knowledge")

    def test_honest_miss_does_not_fabricate_policy(self) -> None:
        r = self.engine.handle(self.sid, "火星殖民地量子香蕉种植补贴政策是什么？")
        self.assertEqual(r["intent"], "knowledge")
        self.assertIn("暂未", r["text"].replace("暂时", "暂未"))


@unittest.skipUnless(importlib.util.find_spec("fastapi"), "fastapi not installed")
class AssistantAPITests(unittest.TestCase):
    def setUp(self) -> None:
        from fastapi.testclient import TestClient

        import travel_assistant.api as api_mod

        self._tmp = tempfile.TemporaryDirectory()
        self._prev = api_mod._engine
        api_mod._engine = DialogueEngine(db_path=Path(self._tmp.name) / "api_test.db")
        self._api = api_mod
        self.client = TestClient(api_mod.app)

    def tearDown(self) -> None:
        self._api._engine = self._prev
        self._tmp.cleanup()

    def test_chat_and_plan_board_endpoints(self) -> None:
        sid = "api_session_1"
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("TravelPilot", page.text)

        r = self.client.post("/api/chat", json={"session_id": sid, "text": "帮我查一下订单"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["active_task"], "订单查询")

        r_plan = self.client.post(
            "/api/chat",
            json={"session_id": sid, "text": "重新规划：从上海去成都玩3天，2人预算6000元"},
        )
        self.assertEqual(r_plan.status_code, 200)
        plan = r_plan.json()["plan"]
        self.assertEqual(len(plan["days"]), 3)

        first_spot = next(i for i in plan["days"][0]["items"] if i["type"] == "spot")
        r_lock = self.client.post(
            "/api/plan/lock",
            json={
                "session_id": sid,
                "day_number": plan["days"][0]["day"],
                "spot_name": first_spot["name"],
                "lock": True,
            },
        )
        self.assertEqual(r_lock.status_code, 200)
        self.assertIn(first_spot["name"], r_lock.json()["plan"]["request"]["locked_spots"])

        other_spot = next(
            i
            for d in r_lock.json()["plan"]["days"]
            for i in d["items"]
            if i["type"] == "spot" and i["name"] != first_spot["name"]
        )
        r_rep = self.client.post(
            "/api/plan/replace",
            json={
                "session_id": sid,
                "day_number": 1,
                "spot_name": other_spot["name"],
            },
        )
        self.assertIn(r_rep.status_code, (200, 400))


if __name__ == "__main__":
    unittest.main()


class RuntimeSwitchAndWebSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        import http.server
        import json as _json
        import threading

        import travel_assistant.runtime as rt_mod

        self._rt_mod = rt_mod
        self._prev_store = rt_mod._STORE
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        rt_mod._STORE = rt_mod.RuntimeStore(self.tmp_path / "cfg.json")

        # Local mock OpenAI-compatible endpoint
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                self.server.last_body = _json.loads(body)  # type: ignore[attr-defined]
                payload = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "MOCK_LLM_REPLY 连接与生成正常",
                            }
                        }
                    ]
                }
                raw = _json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.mock_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.mock_server.last_body = {}
        self._thread = threading.Thread(target=self.mock_server.serve_forever, daemon=True)
        self._thread.start()
        self.mock_url = f"http://127.0.0.1:{self.mock_server.server_port}/v1"

        self.storage = Storage(self.tmp_path / "sw.db")
        self.engine = DialogueEngine(storage=self.storage)

    def tearDown(self) -> None:
        self.mock_server.shutdown()
        self.mock_server.server_close()
        self._rt_mod._STORE = self._prev_store
        self._tmp.cleanup()

    def test_runtime_persistence_and_key_masking(self) -> None:
        store = self._rt_mod.RuntimeStore(self.tmp_path / "cfg.json")
        store.update(
            llm_enabled=True,
            api_key="sk-supersecret123456",
            model="mock-model",
            search_enabled=True,
        )
        pub = store.public_dict()
        self.assertTrue(pub["llm_ready"])
        self.assertTrue(pub["search_enabled"])
        self.assertNotIn("sk-supersecret123456", str(pub))
        self.assertIn("****", pub["api_key_masked"])

        reloaded = self._rt_mod.RuntimeStore(self.tmp_path / "cfg.json")
        self.assertEqual(reloaded.snapshot().model, "mock-model")
        self.assertEqual(reloaded.snapshot().api_key, "sk-supersecret123456")

    def test_llm_toggle_switches_real_http_calls(self) -> None:
        # Initially offline -> template answer, mock server receives no requests
        r_off = self.engine.handle("sw_user_1", "你好呀")
        self.assertNotIn("MOCK_LLM_REPLY", r_off["text"])

        # Turn LLM on with mock endpoint
        self._rt_mod.get_runtime().update(
            llm_enabled=True, base_url=self.mock_url, api_key="test-key", model="mock-m"
        )
        r_on = self.engine.handle("sw_user_1", "你好呀，今天心情不错")
        self.assertIn("MOCK_LLM_REPLY", r_on["text"])
        # New-generation models (fixed temperature like Kimi K3.x / GPT-6.x) reject custom temperature
        self.assertNotIn("temperature", self.mock_server.last_body)

        # Knowledge question also synthesized by mock LLM
        r_kn = self.engine.handle("sw_user_1", "退改签手续费怎么算？")
        self.assertIn("MOCK_LLM_REPLY", r_kn["text"])

        # Toggle back off -> offline template again
        self._rt_mod.get_runtime().update(llm_enabled=False)
        r_back = self.engine.handle("sw_user_1", "再跟你打个招呼吧")
        self.assertNotIn("MOCK_LLM_REPLY", r_back["text"])

    def test_llm_enabled_but_failing_falls_back_gracefully(self) -> None:
        self._rt_mod.get_runtime().update(
            llm_enabled=True, base_url="http://127.0.0.1:1/v1", api_key="bad", model="x"
        )
        r = self.engine.handle("sw_user_2", "你好")
        self.assertIn("本地规则回复", r["text"])

    def test_parse_bing_html_fixture(self) -> None:
        from travel_assistant.web_search import parse_bing_html

        html_sample = (
            '<ol><li class="b_algo"><h2><a href="https://example.com/a">成都攻略&amp;贴士</a></h2>'
            "<p>这是<b>摘要</b>内容</p></li>"
            '<li class="b_algo"><h2><a href="https://example.com/b">第二条结果</a></h2>'
            "<p>另一条摘要</p></li></ol>"
        )
        items = parse_bing_html(html_sample, limit=5)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["title"], "成都攻略&贴士")
        self.assertEqual(items[0]["url"], "https://example.com/a")
        self.assertEqual(items[0]["snippet"], "这是摘要内容")

    def test_settings_api_and_mock_llm_test_endpoint(self) -> None:
        from fastapi.testclient import TestClient

        import travel_assistant.api as api_mod

        client = TestClient(api_mod.app)
        r_get = client.get("/api/settings")
        self.assertEqual(r_get.status_code, 200)
        self.assertFalse(r_get.json()["search_enabled"])

        r_upd = client.post(
            "/api/settings",
            json={
                "llm_enabled": True,
                "base_url": self.mock_url,
                "api_key": "api-test-secret-key",
                "model": "mock-x",
                "search_enabled": True,
            },
        )
        self.assertEqual(r_upd.status_code, 200)
        data = r_upd.json()
        self.assertTrue(data["llm_ready"])
        self.assertTrue(data["search_enabled"])
        self.assertNotIn("api-test-secret-key", str(data))

        r_t = client.post("/api/settings/test-llm", json={})
        self.assertEqual(r_t.status_code, 200)
        self.assertTrue(r_t.json()["ok"])
        self.assertIn("MOCK_LLM_REPLY", r_t.json()["message"])


@unittest.skipUnless(importlib.util.find_spec("fastapi"), "fastapi not installed")
class NewFeaturesApiTests(unittest.TestCase):
    def setUp(self) -> None:
        from fastapi.testclient import TestClient

        import travel_assistant.api as api_mod

        self._tmp = tempfile.TemporaryDirectory()
        self._prev = api_mod._engine
        api_mod._engine = DialogueEngine(db_path=Path(self._tmp.name) / "new_api.db")
        self._api = api_mod
        self.client = TestClient(api_mod.app)

    def tearDown(self) -> None:
        self._api._engine = self._prev
        self._tmp.cleanup()

    def _make_plan(self, sid: str) -> dict:
        r = self.client.post(
            "/api/chat",
            json={"session_id": sid, "text": "从北京去成都玩3天，2人预算8000元"},
        )
        self.assertEqual(r.status_code, 200)
        plan = r.json()["plan"]
        self.assertIsNotNone(plan)
        return plan

    def test_sse_stream_endpoint_and_history_sessions_crud(self) -> None:
        sid_a = "hist_session_alpha"
        sid_b = "hist_session_beta"

        # Stream a template-based knowledge answer: concatenated deltas must equal final text
        with self.client.stream(
            "POST",
            "/api/chat/stream",
            json={"session_id": sid_a, "text": "退改签手续费怎么算？"},
        ) as resp:
            self.assertEqual(resp.status_code, 200)
            self.assertIn("text/event-stream", resp.headers["content-type"])
            deltas, finals = [], []
            import json as _json

            for line in resp.iter_lines():
                if line and line.startswith("data:"):
                    ev = _json.loads(line[5:].strip())
                    if ev["type"] == "delta":
                        deltas.append(ev["text"])
                    elif ev["type"] == "final":
                        finals.append(ev["data"])
        self.assertGreaterEqual(len(deltas), 2)
        self.assertEqual(len(finals), 1)
        self.assertEqual("".join(deltas), finals[0]["text"])
        self.assertIn("20%", finals[0]["text"])

        # Second session with its own first user message (becomes title)
        self.client.post("/api/chat", json={"session_id": sid_b, "text": "杭州有哪些旅游套餐推荐"})
        lst = self.client.get("/api/sessions").json()["sessions"]
        ids = [s["session_id"] for s in lst]
        self.assertIn(sid_a, ids)
        self.assertIn(sid_b, ids)
        self.assertEqual(ids[0], sid_b)  # most recently updated first
        row_b = next(s for s in lst if s["session_id"] == sid_b)
        self.assertIn("杭州", row_b["title"])

        # Detail restores history and plan
        self._make_plan(sid_b)
        det = self.client.get(f"/api/sessions/{sid_b}").json()
        self.assertEqual(det["session_id"], sid_b)
        self.assertGreaterEqual(len(det["history"]), 4)
        roles = {m["role"] for m in det["history"]}
        self.assertEqual(roles, {"user", "assistant"})
        self.assertIsNotNone(det["plan"])
        assistant_msgs = [m for m in det["history"] if m["role"] == "assistant"]
        self.assertIn("intent", assistant_msgs[-1])

        # Delete session
        r_del = self.client.delete(f"/api/sessions/{sid_a}")
        self.assertEqual(r_del.status_code, 200)
        self.assertEqual(self.client.get(f"/api/sessions/{sid_a}").status_code, 404)
        ids_after = [s["session_id"] for s in self.client.get("/api/sessions").json()["sessions"]]
        self.assertNotIn(sid_a, ids_after)

    def test_order_create_to_query_to_refund_closed_loop(self) -> None:
        sid = "order_loop_sess"
        r_prod = self.client.post(
            "/api/chat", json={"session_id": sid, "text": "推荐成都的旅游套餐"}
        ).json()
        self.assertTrue(r_prod["products"])

        r1 = self.client.post(
            "/api/chat", json={"session_id": sid, "text": "我要预订 PKG-1001"}
        ).json()
        self.assertEqual(r1["active_task"], "套餐预订")
        self.assertIn("出行人数", r1["text"])

        # Number slot via chat stream endpoint
        with self.client.stream(
            "POST", "/api/chat/stream", json={"session_id": sid, "text": "2人"}
        ) as resp:
            import json as _json

            last = None
            for line in resp.iter_lines():
                if line and line.startswith("data:"):
                    ev = _json.loads(line[5:].strip())
                    if ev["type"] == "final":
                        last = ev["data"]
        self.assertIsNotNone(last)
        self.assertEqual(last["active_task"], "套餐预订")
        self.assertIn("确认预订", last["text"])
        self.assertIn("4,760", last["text"])

        r_ok = self.client.post("/api/chat", json={"session_id": sid, "text": "确认预订"}).json()
        self.assertIsNone(r_ok["active_task"])
        self.assertEqual(len(r_ok["orders"]), 1)
        new_oid = r_ok["orders"][0]["order_id"]
        self.assertRegex(new_oid, r"^TP\d{7}$")
        self.assertEqual(r_ok["orders"][0]["status"], "待出行")
        self.assertEqual(r_ok["orders"][0]["amount"], 4760)

        q = self.client.post(
            "/api/chat", json={"session_id": sid, "text": f"查一下订单 {new_oid}"}
        ).json()
        self.assertIn(new_oid, q["text"])
        self.assertEqual(q["orders"][0]["order_id"], new_oid)

        # Closed loop: refund the newly created order
        self.client.post("/api/chat", json={"session_id": sid, "text": f"我要退款 {new_oid}"})
        ref = self.client.post("/api/chat", json={"session_id": sid, "text": "确认退款"}).json()
        self.assertIn("退款审核中", ref["text"])

    def test_invoice_and_change_traveler_policy_vs_action(self) -> None:
        sid = "biz_flow_sess"
        for q in ("可以开发票吗？", "怎么开发票？", "姓名填错了可以改吗？"):
            r = self.client.post("/api/chat", json={"session_id": sid, "text": q}).json()
            self.assertEqual(r["intent"], "knowledge", f"policy misrouted: {q}")
            self.assertIsNone(r["active_task"])

        # Company invoice with side question mid-flow
        i1 = self.client.post("/api/chat", json={"session_id": sid, "text": "帮我开发票"}).json()
        self.assertEqual(i1["active_task"], "发票申请")
        i2 = self.client.post("/api/chat", json={"session_id": sid, "text": "TP2026002"}).json()
        self.assertIn("发票抬头", i2["text"])
        i3 = self.client.post(
            "/api/chat", json={"session_id": sid, "text": "北京星辰科技有限公司"}
        ).json()
        self.assertEqual(i3["active_task"], "发票申请")
        self.assertIn("纳税人识别号", i3["text"])
        i4 = self.client.post(
            "/api/chat", json={"session_id": sid, "text": "91110108MA01ABCDEF"}
        ).json()
        self.assertIn("确认开票", i4["text"])
        self.assertNotIn("91110108MA01ABCDEF", i4["text"])  # tax no masked
        i5 = self.client.post("/api/chat", json={"session_id": sid, "text": "确认开票"}).json()
        self.assertIsNone(i5["active_task"])
        self.assertIn("INV", i5["text"])

        # Personal shortcut flow with order id inline
        p1 = self.client.post(
            "/api/chat", json={"session_id": sid, "text": "开发票 TP2026003"}
        ).json()
        self.assertEqual(p1["active_task"], "发票申请")
        p2 = self.client.post("/api/chat", json={"session_id": sid, "text": "个人"}).json()
        self.assertIn("确认开票", p2["text"])
        self.client.post("/api/chat", json={"session_id": sid, "text": "确认开票"})

        # Change traveler on seeded order TP2026002
        t1 = self.client.post("/api/chat", json={"session_id": sid, "text": "修改出行人"}).json()
        self.assertEqual(t1["active_task"], "修改出行人")
        t2 = self.client.post("/api/chat", json={"session_id": sid, "text": "TP2026002"}).json()
        self.assertIn("姓名", t2["text"])
        t3 = self.client.post("/api/chat", json={"session_id": sid, "text": "王小明"}).json()
        self.assertIn("身份证", t3["text"])
        t4 = self.client.post(
            "/api/chat", json={"session_id": sid, "text": "110101199003071234"}
        ).json()
        self.assertIn("确认修改", t4["text"])
        self.assertNotIn("110101199003071234", t4["text"])
        t5 = self.client.post("/api/chat", json={"session_id": sid, "text": "确认修改"}).json()
        self.assertIsNone(t5["active_task"])
        self.assertIn("王小明", t5["text"])
        q_order = self.client.get("/api/bootstrap").json()
        o2 = next(o for o in q_order["orders"] if o["order_id"] == "TP2026002")
        self.assertEqual(o2["user_name"], "王小明")
        self.assertNotIn("110101199003071234", str(o2))

    def test_plan_date_rainy_swap_and_exports(self) -> None:
        sid = "plan_tools_sess"
        plan = self._make_plan(sid)
        outdoor_names = [
            it["name"]
            for d in plan["days"]
            for it in d["items"]
            if it.get("type") == "spot" and not it["indoor"]
        ]
        self.assertTrue(outdoor_names, "need at least one outdoor spot in test plan")

        # Lock first outdoor spot so rainy swap must skip it
        first_d = next(
            d["day"] for d in plan["days"] for it in d["items"] if it["name"] == outdoor_names[0]
        )
        self.client.post(
            "/api/plan/lock",
            json={
                "session_id": sid,
                "day_number": first_d,
                "spot_name": outdoor_names[0],
                "lock": True,
            },
        )

        # Change departure date
        r_date = self.client.post(
            "/api/plan/date", json={"session_id": sid, "start_date": "2027-04-05"}
        )
        self.assertEqual(r_date.status_code, 200)
        p2 = r_date.json()["plan"]
        self.assertEqual(p2["request"]["start_date"], "2027-04-05")
        self.assertEqual(p2["days"][0]["date"], "2027-04-05")

        # Rainy-day indoor swap
        r_rain = self.client.post("/api/plan/rainy", json={"session_id": sid, "day_number": None})
        self.assertEqual(r_rain.status_code, 200)
        rj = r_rain.json()
        self.assertGreater(len(rj["swapped"]), 0)
        p3 = rj["plan"]
        for sw in rj["swapped"]:
            self.assertNotEqual(
                sw["from"], outdoor_names[0], "locked outdoor spot must not be swapped"
            )
        names_all = [it["name"] for d in p3["days"] for it in d["items"] if it["type"] == "spot"]
        self.assertEqual(len(names_all), len(set(names_all)), "no duplicate spots after rainy swap")
        item_map = {it["name"]: it for d in p3["days"] for it in d["items"]}
        for sw in rj["swapped"]:
            self.assertTrue(item_map[sw["to"]]["indoor"], "replacement must be indoor")
        self.assertTrue(p3["constraints"]["locked_spots_kept"])

        # Export Markdown
        r_md = self.client.get(f"/api/plan/export?session_id={sid}&fmt=md")
        self.assertEqual(r_md.status_code, 200)
        self.assertIn("text/markdown", r_md.headers["content-type"])
        self.assertIn("filename*=UTF-8''", r_md.headers["content-disposition"])
        self.assertTrue(r_md.text.startswith("# "))

        # Export ICS after setting date
        r_ics = self.client.get(f"/api/plan/export?session_id={sid}&fmt=ics")
        self.assertEqual(r_ics.status_code, 200)
        self.assertIn("BEGIN:VCALENDAR", r_ics.text)
        self.assertIn("DTSTART;TZID=Asia/Shanghai:20270405T", r_ics.text)
        self.assertIn("END:VEVENT", r_ics.text)
        for line in r_ics.text.split("\r\n"):
            if line:
                self.assertLessEqual(len(line.encode("utf-8")), 75)

        # ICS without start_date -> 400 with guidance
        sid2 = "plan_no_date_sess"
        self.client.post("/api/chat", json={"session_id": sid2, "text": "帮我规划成都玩2天的行程"})
        # Ensure ctx.plan has no start_date (direct chat might infer none)
        ctx = self._api.get_engine().storage.load_session(sid2)
        if ctx.plan and ctx.plan.get("status") == "ok" and ctx.plan["request"].get("start_date"):
            from travel_planning import TripRequest, plan_trip

            req_d = dict(ctx.plan["request"])
            req_d["start_date"] = None
            ctx.plan = plan_trip(TripRequest.model_validate(req_d))
            self._api.get_engine().storage.save_session(ctx)
        if not (ctx.plan and ctx.plan["request"].get("start_date")):
            r_bad = self.client.get(f"/api/plan/export?session_id={sid2}&fmt=ics")
            self.assertEqual(r_bad.status_code, 400)
            self.assertIn("出发日期", r_bad.json()["detail"])

    def test_frontend_contains_new_controls(self) -> None:
        html = self.client.get("/").text
        self.assertIn("sessionList", html)
        self.assertIn("/api/chat/stream", html)
        self.assertIn("雨天换室内", html)
        self.assertIn("导出 .ics 日历", html)
        self.assertIn("非地图", html)


class LlmNluAndSseUpstreamTests(unittest.TestCase):
    """LLM semantic fallback + upstream SSE streaming using a controllable mock server."""

    def setUp(self) -> None:
        import http.server
        import json as _json
        import threading

        import travel_assistant.runtime as rt_mod

        self._rt_mod = rt_mod
        self._prev_store = rt_mod._STORE
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = _json.loads(self.rfile.read(length).decode("utf-8"))
                self.server.bodies.append(body)  # type: ignore[attr-defined]
                sys_msg = body["messages"][0]["content"]
                user_msg = body["messages"][-1]["content"]

                if "语义理解模块" in sys_msg:
                    if "INVALID" in user_msg:
                        content = "抱歉，我无法输出JSON"
                    elif "退" in user_msg or "钱" in user_msg:
                        content = (
                            "```json\n"
                            + _json.dumps(
                                {"intent": "task", "flow": "refund_apply", "slots": {}},
                                ensure_ascii=False,
                            )
                            + "\n```"
                        )
                    else:
                        content = _json.dumps(
                            {"intent": "knowledge", "flow": None, "slots": {}},
                            ensure_ascii=False,
                        )
                    raw = _json.dumps(
                        {"choices": [{"message": {"role": "assistant", "content": content}}]},
                        ensure_ascii=False,
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for tok in ["SSE_TOKEN_1", "，SSE_TOKEN_2", "，SSE_TOKEN_3"]:
                        chunk = _json.dumps({"choices": [{"delta": {"content": tok}}]})
                        self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                raw = _json.dumps(
                    {"choices": [{"message": {"role": "assistant", "content": "非流式完整回复"}}]},
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.mock_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.mock_server.bodies = []
        threading.Thread(target=self.mock_server.serve_forever, daemon=True).start()
        self.mock_url = f"http://127.0.0.1:{self.mock_server.server_port}/v1"

        rt_mod._STORE = rt_mod.RuntimeStore(self.tmp_path / "cfg.json")
        rt_mod.get_runtime().update(
            llm_enabled=True, base_url=self.mock_url, api_key="nlu-test-key", model="mock-nlu"
        )
        self.storage = Storage(self.tmp_path / "nlu.db")
        self.engine = DialogueEngine(storage=self.storage)

    def tearDown(self) -> None:
        self.mock_server.shutdown()
        self.mock_server.server_close()
        self._rt_mod._STORE = self._prev_store
        self._tmp.cleanup()

    def test_parse_nlu_json_validation(self) -> None:
        from travel_assistant.intents import parse_nlu_json

        good = parse_nlu_json(
            '前言 {"intent":"task","flow":"invoice_apply","slots":{"order_id":"TP2026001"}} 后记'
        )
        self.assertEqual(good["intent"], "task")
        self.assertEqual(good["flow"], "invoice_apply")
        self.assertIsNone(parse_nlu_json("不是JSON"))
        self.assertIsNone(parse_nlu_json('{"intent":"fly","flow":null}'))
        self.assertIsNone(parse_nlu_json('{"intent":"task","flow":"unknown_flow"}'))
        kn = parse_nlu_json('{"intent":"knowledge","flow":"refund_apply"}')
        self.assertIsNone(kn["flow"])

    def test_colloquial_refund_caught_by_llm_nlu(self) -> None:
        # Same message with LLM off falls back to rule chitchat
        self._rt_mod.get_runtime().update(llm_enabled=False)
        r_off_check = self.engine.handle("nlu_off_sanity", "那笔钱给我退回来吧")
        self.assertNotEqual(r_off_check["intent"], "task")
        self._rt_mod.get_runtime().update(llm_enabled=True)

        r = self.engine.handle("nlu_user", "那笔钱给我退回来吧")
        self.assertEqual(r["intent"], "task")
        self.assertEqual(r["active_task"], "退款申请")
        self.assertIn("订单号", r["text"])

        # Invalid NLU output silently falls back to rules
        r_bad = self.engine.handle("nlu_user_bad", "INVALID 闲聊测试xyz")
        self.assertNotEqual(r_bad["intent"], "task")
        self.assertIsNone(r_bad["active_task"])

    def test_handle_stream_uses_upstream_sse_tokens(self) -> None:
        evs = list(self.engine.handle_stream("sse_user_1", "你好"))
        deltas = [e["text"] for e in evs if e["type"] == "delta"]
        finals = [e for e in evs if e["type"] == "final"]
        self.assertIn("SSE_TOKEN_1", "".join(deltas))
        self.assertIn("SSE_TOKEN_3", "".join(deltas))
        self.assertEqual(len(finals), 1)
        self.assertIn("SSE_TOKEN_1", finals[0]["data"]["text"])
        self.assertIn("SSE_TOKEN_3", finals[0]["data"]["text"])
        # NLU not called because rule matched explicit greeting; only 1 stream chat call
        self.assertTrue(any(b.get("stream") for b in self.mock_server.bodies))
