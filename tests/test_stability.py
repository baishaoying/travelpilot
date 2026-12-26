"""Offline stability tests: write atomicity, session locks, LLM retries/breaker, encoder cooldown."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import httpx
from offline_env import isolate_offline_runtime

import travel_assistant.llm as llm
from travel_assistant.dialogue import DialogueEngine
from travel_assistant.embedding_retriever import LocalEmbeddingEncoder
from travel_assistant.models import SessionContext
from travel_assistant.runtime import get_runtime
from travel_assistant.storage import Storage
from travel_assistant.tools import ToolContext, execute_tool

isolate_offline_runtime()


class RefundAndWriteAtomicityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "atomic.db")
        self.storage = Storage(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _refund_rows(self, order_id: str) -> int:
        conn = sqlite3.connect(self.db_path)
        try:
            return conn.execute(
                "SELECT COUNT(*) FROM refunds WHERE order_id = ?", (order_id,)
            ).fetchone()[0]
        finally:
            conn.close()

    def test_concurrent_refunds_across_storage_instances_only_succeed_once(self):
        order_id = "TP2026002"
        workers = 8
        barrier = threading.Barrier(workers)
        results: list[object] = []
        errors: list[Exception] = []
        lock = threading.Lock()

        def worker() -> None:
            st = Storage(self.db_path)
            barrier.wait(timeout=5)
            try:
                r = st.apply_refund(order_id)
                with lock:
                    results.append(r)
            except ValueError as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        self.assertEqual(len(results), 1, f"expected exactly 1 refund, got {len(results)}")
        self.assertEqual(len(errors), workers - 1)
        for e in errors:
            self.assertIn("请勿重复提交退款", str(e))
        self.assertEqual(self._refund_rows(order_id), 1)
        self.assertEqual(self.storage.get_order(order_id)["status"], "退款审核中")

    def test_confirmed_tool_refunds_from_two_sessions_cannot_double_refund(self):
        order_id = "TP2026002"  # seeded refundable pending order
        barrier = threading.Barrier(2)
        outcomes: list[dict] = []
        out_lock = threading.Lock()

        def tool_worker(sid: str) -> None:
            ctx = ToolContext(storage=Storage(self.db_path), session_id=sid)
            barrier.wait(timeout=5)
            r = execute_tool("apply_refund", {"order_id": order_id}, ctx, confirmed=True)
            with out_lock:
                outcomes.append(r)

        t1 = threading.Thread(target=tool_worker, args=("sess_A",))
        t2 = threading.Thread(target=tool_worker, args=("sess_B",))
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)

        self.assertEqual(len(outcomes), 2)
        self.assertEqual(sum(1 for o in outcomes if o.get("ok")), 1, outcomes)
        failed = next(o for o in outcomes if not o.get("ok"))
        self.assertIn("请勿重复提交退款", failed["error"])
        self.assertEqual(self._refund_rows(order_id), 1)

    def test_concurrent_invoice_requests_only_create_one_invoice(self):
        target = "TP2026001"  # seeded pending order without invoices on a fresh DB
        barrier = threading.Barrier(4)
        ok_count = 0
        errors = 0
        lock = threading.Lock()

        def worker() -> None:
            nonlocal ok_count, errors
            st = Storage(self.db_path)
            barrier.wait(timeout=5)
            try:
                st.apply_invoice(target, "个人")
                with lock:
                    ok_count += 1
            except ValueError:
                with lock:
                    errors += 1

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        self.assertEqual(ok_count, 1)
        self.assertEqual(errors, 3)
        self.assertIsNotNone(self.storage.get_invoice_for_order(target))


class SessionConcurrencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "sess.db")
        self.eng = DialogueEngine(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_update_session_plan_merges_only_plan_and_never_creates_missing_row(self):
        ctx = SessionContext(session_id="s_merge")
        ctx.history = [{"role": "user", "text": "成都攻略"}, {"role": "assistant", "text": "好"}]
        ctx.pending_action = {"action_id": "a1", "tool": "apply_refund", "args": {}}
        ctx.plan = {"status": "ok", "tag": "old"}
        self.eng.storage.save_session(ctx)

        ok = self.eng.storage.update_session_plan("s_merge", {"status": "ok", "tag": "new"})
        self.assertTrue(ok)
        row = self.eng.storage.load_session("s_merge")
        self.assertEqual(row.plan["tag"], "new")
        self.assertEqual(row.history, ctx.history)
        self.assertEqual(row.pending_action, ctx.pending_action)

        # Nonexistent session must not be created by a plan write.
        self.assertFalse(self.eng.storage.update_session_plan("ghost", {"status": "ok"}))
        self.assertIsNone(self.eng.storage.session_detail("ghost"))
        # Engine-level update_plan on a deleted session likewise never resurrects it.
        self.assertFalse(self.eng.update_plan("ghost", {"status": "ok"}))
        self.assertIsNone(self.eng.storage.session_detail("ghost"))

    def test_reset_waits_for_inflight_turn_and_prevents_session_resurrection(self):
        orig_impl = self.eng._handle_impl
        started = threading.Event()

        def slow_impl(session_id, text, *, on_token=None):
            started.set()
            time.sleep(0.25)
            return orig_impl(session_id, text, on_token=on_token)

        self.eng._handle_impl = slow_impl  # type: ignore[method-assign]
        try:
            t = threading.Thread(target=self.eng.handle, args=("del_race", "你好"))
            t.start()
            self.assertTrue(started.wait(timeout=3))
            # Worker holds the session lock inside slow_impl. reset() must wait for it
            # and then delete the committed row rather than letting save_session win.
            self.eng.reset("del_race")
            self.assertFalse(t.is_alive(), "reset returned before in-flight turn finished")
            t.join(timeout=5)
        finally:
            del self.eng.__dict__["_handle_impl"]
        self.assertIsNone(self.eng.storage.session_detail("del_race"))

    def test_api_plan_write_uses_session_lock_and_preserves_history(self):
        from fastapi.testclient import TestClient

        import travel_assistant.api as api_mod

        prev_engine = api_mod._engine
        api_mod._engine = self.eng
        client = TestClient(api_mod.app)
        try:
            sid = "api_lock_s"
            r0 = self.eng.handle(sid, "从北京去成都玩3天，2人预算8000元")
            self.assertIsNotNone(r0.get("plan"))
            plan = self.eng.storage.load_session(sid).plan
            first_spot = next(i for i in plan["days"][0]["items"] if i["type"] == "spot")
            before_hist = self.eng.storage.load_session(sid).history

            holding = threading.Event()
            release = threading.Event()

            def hold_lock() -> None:
                with self.eng.session_lock(sid):
                    holding.set()
                    release.wait(timeout=5)

            holder = threading.Thread(target=hold_lock)
            holder.start()
            self.assertTrue(holding.wait(timeout=3))

            api_done = threading.Event()
            status_box: list[int] = []

            def call_api() -> None:
                resp = client.post(
                    "/api/plan/lock",
                    json={
                        "session_id": sid,
                        "day_number": plan["days"][0]["day"],
                        "spot_name": first_spot["name"],
                        "lock": True,
                    },
                )
                status_box.append(resp.status_code)
                api_done.set()

            api_t = threading.Thread(target=call_api)
            api_t.start()
            self.assertFalse(
                api_done.wait(timeout=0.15),
                "plan_lock endpoint should block while session lock is held",
            )
            release.set()
            holder.join(timeout=5)
            self.assertTrue(api_done.wait(timeout=15))
            api_t.join(timeout=5)
            self.assertEqual(status_box, [200])
            after = self.eng.storage.load_session(sid)
            self.assertEqual(after.history, before_hist)
            self.assertIn(first_spot["name"], after.plan["request"].get("locked_spots") or [])
        finally:
            api_mod._engine = prev_engine

    def test_api_input_length_limits_return_422(self):
        from fastapi.testclient import TestClient

        import travel_assistant.api as api_mod

        prev_engine = api_mod._engine
        api_mod._engine = self.eng
        client = TestClient(api_mod.app)
        try:
            r_long_text = client.post("/api/chat", json={"session_id": "s", "text": "x" * 2001})
            self.assertEqual(r_long_text.status_code, 422)
            r_long_sid = client.post("/api/chat", json={"session_id": "s" * 65, "text": "你好"})
            self.assertEqual(r_long_sid.status_code, 422)
            r_ok = client.post("/api/chat", json={"session_id": "ok_s", "text": "你好"})
            self.assertEqual(r_ok.status_code, 200)
        finally:
            api_mod._engine = prev_engine


class LLMResilienceTests(unittest.TestCase):
    def setUp(self) -> None:
        llm.reset_llm_circuit_breakers()
        self._orig_client = llm._SHARED_CLIENT
        self._backoff_patch = mock.patch.object(llm, "_sleep_backoff", return_value=None)
        self.sleeps = self._backoff_patch.start()

    def tearDown(self) -> None:
        self._backoff_patch.stop()
        llm._SHARED_CLIENT = self._orig_client
        llm.reset_llm_circuit_breakers()

    def _use_handler(self, handler) -> None:
        llm._SHARED_CLIENT = httpx.Client(transport=httpx.MockTransport(handler))

    def test_retries_transient_503_and_reuses_pooled_client(self):
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            if len(calls) < 3:
                return httpx.Response(503, json={"error": "overloaded"})
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "恢复成功", "tool_calls": []}}]},
            )

        self._use_handler(handler)
        base = "http://mock-llm.test/v1"
        res = llm.chat_completion_tools(
            [{"role": "user", "content": "hi"}],
            [],
            api_key="k",
            base_url=base,
            model="m",
        )
        self.assertIsNotNone(res)
        self.assertEqual(res["content"], "恢复成功")
        self.assertEqual(len(calls), 3)
        self.assertEqual(self.sleeps.call_count, 2)
        self.assertEqual(llm._circuit_remaining(base), 0.0)

    def test_no_retry_on_http_400_or_read_timeout_but_retries_connect_error(self):
        c400 = {"n": 0}

        def h400(request: httpx.Request) -> httpx.Response:
            c400["n"] += 1
            return httpx.Response(400, json={"error": "tools unsupported"})

        self._use_handler(h400)
        r400 = llm.chat_completion_tools(
            [{"role": "user", "content": "x"}],
            [],
            api_key="k",
            base_url="http://b400.test/v1",
            model="m",
        )
        self.assertIsNone(r400)
        self.assertEqual(c400["n"], 1)

        ctimeout = {"n": 0}

        def htimeout(request: httpx.Request) -> httpx.Response:
            ctimeout["n"] += 1
            raise httpx.ReadTimeout("slow model", request=request)

        self._use_handler(htimeout)
        rt = llm.chat_completion("s", "u", api_key="k", base_url="http://btime.test/v1", model="m")
        self.assertIsNone(rt)
        self.assertEqual(ctimeout["n"], 1)

        cconn = {"n": 0}

        def hconn(request: httpx.Request) -> httpx.Response:
            cconn["n"] += 1
            raise httpx.ConnectError("connection refused", request=request)

        self._use_handler(hconn)
        rc = llm.chat_completion("s", "u", api_key="k", base_url="http://bconn.test/v1", model="m")
        self.assertIsNone(rc)
        self.assertEqual(cconn["n"], 1 + llm.LLM_MAX_RETRIES)

    def test_circuit_breaker_trips_fast_fails_and_bypass_probe_recovers(self):
        counts = {"net": 0, "fail": True}

        def handler(request: httpx.Request) -> httpx.Response:
            counts["net"] += 1
            if counts["fail"]:
                raise httpx.ConnectError("ollama down", request=request)
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        self._use_handler(handler)
        base = "http://127.0.0.1:9/v1"
        with mock.patch.object(llm, "CIRCUIT_FAILURE_THRESHOLD", 3):
            for _ in range(3):
                self.assertIsNone(
                    llm.chat_completion("s", "u", api_key="k", base_url=base, model="m")
                )
            net_after_open = counts["net"]
            self.assertGreater(net_after_open, 0)
            self.assertGreater(llm._circuit_remaining(base), 0)

            # Breaker open -> fast-fail without touching the network.
            self.assertIsNone(llm.chat_completion("s", "u", api_key="k", base_url=base, model="m"))
            self.assertEqual(counts["net"], net_after_open)

            # Settings "test connection" bypasses breaker to verify endpoint recovery.
            self.assertIsNone(
                llm.chat_completion(
                    "s", "u", api_key="k", base_url=base, model="m", bypass_circuit=True
                )
            )
            self.assertEqual(counts["net"], net_after_open + 1 + llm.LLM_MAX_RETRIES)

            # Endpoint healthy again -> bypass probe succeeds and closes the breaker.
            counts["fail"] = False
            probe = llm.chat_completion(
                "s", "u", api_key="k", base_url=base, model="m", bypass_circuit=True
            )
            self.assertEqual(probe, "ok")
            self.assertEqual(llm._circuit_remaining(base), 0.0)
            self.assertEqual(
                llm.chat_completion("s", "u", api_key="k", base_url=base, model="m"), "ok"
            )

    def test_timeout_config_splits_connect_read_and_pool(self):
        cfg = llm._timeout_config(45.0)
        self.assertEqual(cfg.connect, 5.0)
        self.assertEqual(cfg.read, 45.0)
        self.assertEqual(cfg.pool, 5.0)
        short = llm._timeout_config(2.0)
        self.assertEqual(short.connect, 2.0)

    def test_fc_mid_loop_failure_summarizes_tools_without_state_machine_restart(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        eng = DialogueEngine(db_path=str(Path(tmp.name) / "fc_mid.db"))
        rt = get_runtime()
        orig = rt.snapshot()
        rt.update(
            llm_enabled=True,
            api_key="test-key",
            base_url="http://127.0.0.1:9/v1",
            model="mock-fc",
            agent_mode="function_calling",
        )

        def restore() -> None:
            rt.update(
                llm_enabled=orig.llm_enabled,
                api_key=orig.api_key or " ",
                base_url=orig.base_url,
                model=orig.model,
                agent_mode=orig.agent_mode,
            )
            if not orig.api_key:
                rt.update(clear_api_key=True, llm_enabled=False)

        self.addCleanup(restore)

        fc_calls = []

        def fake_tools(messages, tools, **kwargs):
            fc_calls.append(messages)
            if len(fc_calls) == 1:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_q1",
                            "name": "query_order",
                            "arguments": {"order_id": "TP2026001"},
                            "raw_arguments": '{"order_id":"TP2026001"}',
                        }
                    ],
                }
            return None  # network failure on round 2 after query_order already executed

        with (
            mock.patch("travel_assistant.fc_agent.chat_completion_tools", side_effect=fake_tools),
            mock.patch(
                "travel_assistant.fc_agent.chat_completion_messages_stream",
                return_value=iter([]),
            ) as stream_mock,
        ):
            r = eng.handle("fc_mid_s", "帮我查一下订单 TP2026001")

        self.assertIsNotNone(r)
        self.assertEqual(r["execution_mode"], "function_calling")
        self.assertEqual(len(fc_calls), 2)
        self.assertIn("TP2026001", r["text"])
        self.assertTrue(stream_mock.called)
        fb_steps = [s for s in r["trace"]["steps"] if s.get("stage") == "fallback"]
        self.assertTrue(
            any("保留已获取的工具结果" in s.get("detail", "") for s in fb_steps), fb_steps
        )


class FCFakeConfirmationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.eng = DialogueEngine(db_path=str(Path(self.tmp.name) / "fake_c.db"))
        self.rt = get_runtime()
        self.orig = self.rt.snapshot()
        self.rt.update(
            llm_enabled=True,
            api_key="test-key",
            base_url="http://127.0.0.1:9/v1",
            model="mock-fc",
            agent_mode="function_calling",
        )

    def tearDown(self) -> None:
        c = self.orig
        self.rt.update(
            llm_enabled=c.llm_enabled,
            api_key=c.api_key or " ",
            base_url=c.base_url,
            model=c.model,
            agent_mode=c.agent_mode,
        )
        if not c.api_key:
            self.rt.update(clear_api_key=True, llm_enabled=False)
        self.tmp.cleanup()

    def test_fake_confirmation_without_pending_triggers_tool_call_correction(self):
        calls = []

        def fake_tools(messages, tools, **kwargs):
            calls.append(messages)
            if len(calls) == 1:
                # Model hallucinates host confirmation prompt without calling tool
                return {
                    "content": "即将为订单 TP2026002 提交退款申请。请确认是否执行（回复「确认」执行）。",
                    "tool_calls": [],
                }
            # After host correction message, model calls the real write tool
            assert any(
                m.get("role") == "system" and "没有任何已登记的待确认写操作" in m.get("content", "")
                for m in messages
            )
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_fix",
                        "name": "apply_refund",
                        "arguments": {"order_id": "TP2026002"},
                        "raw_arguments": '{"order_id":"TP2026002"}',
                    }
                ],
            }

        with mock.patch("travel_assistant.fc_agent.chat_completion_tools", side_effect=fake_tools):
            r = self.eng.handle("fc_fix1", "帮我退掉订单 TP2026002")

        self.assertEqual(len(calls), 2)
        pending = self.eng.storage.load_session("fc_fix1").pending_action
        self.assertIsNotNone(pending)
        self.assertEqual(pending["tool"], "apply_refund")
        self.assertIn("回复「确认」", r["text"])
        self.assertEqual(self.eng.storage.get_order("TP2026002")["status"], "待出行")
        guard_steps = [
            s for s in r["trace"]["steps"] if s.get("status") == "fake_confirmation_blocked"
        ]
        self.assertEqual(len(guard_steps), 1)

    def test_persistent_fake_confirmation_replaced_after_one_correction(self):
        calls = []

        def always_fake(messages, tools, **kwargs):
            calls.append(messages)
            return {
                "content": "即将提交退款申请。请回复「确认」执行本次退款。",
                "tool_calls": [],
            }

        with mock.patch("travel_assistant.fc_agent.chat_completion_tools", side_effect=always_fake):
            r = self.eng.handle("fc_fix2", "帮我退掉订单 TP2026002")

        # Exactly 1 initial attempt + 1 bounded self-correction round, then replaced.
        self.assertEqual(len(calls), 2)
        self.assertIsNone(self.eng.storage.load_session("fc_fix2").pending_action)
        self.assertIn("还没有登记任何待确认的申请", r["text"])
        self.assertNotIn("请回复「确认」", r["text"])
        self.assertEqual(self.eng.storage.get_order("TP2026002")["status"], "待出行")

    def test_fc_nonstream_reply_streaming_matches_final_text(self):
        with mock.patch(
            "travel_assistant.fc_agent.chat_completion_tools",
            return_value={"content": "  为您查到订单 TP2026001 状态正常。  ", "tool_calls": []},
        ):
            events = list(self.eng.handle_stream("fc_stream_s", "查订单"))

        deltas = [e["text"] for e in events if e.get("type") == "delta"]
        finals = [e["data"] for e in events if e.get("type") == "final"]
        self.assertEqual(len(finals), 1)
        self.assertEqual("".join(deltas), finals[0]["text"])
        self.assertEqual(finals[0]["text"], "为您查到订单 TP2026001 状态正常。")


class EmbeddingAndStorageResilienceTests(unittest.TestCase):
    def setUp(self) -> None:
        # Preload numpy C extensions so patch.dict(sys.modules) rollback cannot
        # evict freshly-imported numpy modules and break later re-imports.
        import numpy as np

        np.zeros(1)

    def test_concurrent_first_embed_initializes_model_once(self):
        state = {"init": 0, "infer": 0}
        state_lock = threading.Lock()

        class FakeTextEmbedding:
            def __init__(self, **kwargs) -> None:
                with state_lock:
                    state["init"] += 1
                time.sleep(0.05)

            def embed(self, texts):
                with state_lock:
                    state["infer"] += 1
                time.sleep(0.01)
                return [[3.0, 4.0] for _ in texts]

        fake_mod = types.SimpleNamespace(TextEmbedding=FakeTextEmbedding)
        enc = LocalEmbeddingEncoder(retry_cooldown_s=1.0)
        outputs: list = []
        err_list: list = []

        def worker() -> None:
            try:
                out = enc.embed(["测试向量"])
                with state_lock:
                    outputs.append(out)
            except Exception as exc:  # noqa: BLE001
                with state_lock:
                    err_list.append(exc)

        with mock.patch.dict(sys.modules, {"fastembed": fake_mod}):
            threads = [threading.Thread(target=worker) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)

        self.assertEqual(err_list, [])
        self.assertEqual(state["init"], 1, "lazy model init must be serialized")
        self.assertEqual(len(outputs), 8)
        for out in outputs:
            self.assertAlmostEqual(float(out[0][0]), 0.6, places=5)

    def test_transient_inference_failure_cooldown_fail_fast_then_recovers(self):
        state = {"infer": 0, "fail": True}

        class FlakyModel:
            def __init__(self, **kwargs) -> None:
                pass

            def embed(self, texts):
                state["infer"] += 1
                if state["fail"]:
                    raise RuntimeError("transient onnx hiccup")
                return [[1.0, 0.0] for _ in texts]

        fake_mod = types.SimpleNamespace(TextEmbedding=FlakyModel)
        with mock.patch.dict(sys.modules, {"fastembed": fake_mod}):
            enc = LocalEmbeddingEncoder(retry_cooldown_s=30.0)
            with self.assertRaises(RuntimeError):
                enc.embed(["第一次失败"])
            self.assertEqual(state["infer"], 1)

            # Immediate retry hits cooldown and must NOT re-run ONNX inference.
            with self.assertRaises(RuntimeError):
                enc.embed(["冷却期内重试"])
            self.assertEqual(state["infer"], 1)

            # Once cooldown window elapses, retry succeeds and clears error state.
            state["fail"] = False
            enc.retry_cooldown_s = 0.0
            out = enc.embed(["冷却后恢复"])
            self.assertIsNone(enc._failed_reason)
            self.assertEqual(float(out[0][0]), 1.0)

    def test_wal_mode_enabled_and_list_sessions_reads_summary_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "wal.db")
            st = Storage(db)
            conn = sqlite3.connect(db)
            try:
                mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(str(mode).lower(), "wal")

            ctx = SessionContext(session_id="col_s")
            ctx.history = [
                {"role": "user", "text": "去杭州看西湖"},
                {"role": "assistant", "text": "推荐..."},
            ]
            st.save_session(ctx)
            lst = st.list_sessions()
            row = next(r for r in lst if r["session_id"] == "col_s")
            self.assertIn("杭州", row["title"])
            self.assertEqual(row["message_count"], 2)

            # list_sessions must rely on columns, not deserializing state_json blobs:
            # corrupt state_json directly and verify list_sessions still succeeds.
            conn = sqlite3.connect(db)
            try:
                conn.execute(
                    "UPDATE sessions SET state_json = 'NOT_JSON' WHERE session_id = ?", ("col_s",)
                )
                conn.commit()
            finally:
                conn.close()
            lst2 = st.list_sessions()
            row2 = next(r for r in lst2 if r["session_id"] == "col_s")
            self.assertEqual(row2["title"], row["title"])
            self.assertEqual(row2["message_count"], 2)
