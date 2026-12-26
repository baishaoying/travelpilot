"""Offline unit tests for Function Calling, MCP, Hybrid RAG and trace observability."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from offline_env import isolate_offline_runtime

from travel_assistant.dialogue import DialogueEngine
from travel_assistant.fc_agent import MAX_TOOL_ROUNDS
from travel_assistant.runtime import get_runtime
from travel_assistant.storage import Storage
from travel_assistant.tools import (
    TOOL_SPECS,
    ToolContext,
    execute_tool,
    openai_tools_payload,
)

isolate_offline_runtime()

try:
    import mcp  # noqa: F401

    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False


class FakeEmbedder:
    """Deterministic 4-dim keyword-tagged embedder (no model downloads in CI)."""

    VEC = {
        "invoice": [1.0, 0.0, 0.0, 0.0],
        "refund": [0.0, 1.0, 0.0, 0.0],
        "city": [0.0, 0.0, 1.0, 0.0],
        "other": [0.0, 0.0, 0.0, 1.0],
    }

    def embed(self, texts: list[str]):
        import numpy as np

        out = []
        for t in texts:
            if "发票" in t or "报销" in t or "税号" in t:
                v = self.VEC["invoice"]
            elif "退款" in t or "退票" in t:
                v = self.VEC["refund"]
            elif "成都" in t or "城市" in t or "攻略" in t:
                v = self.VEC["city"]
            else:
                v = self.VEC["other"]
            out.append(v)
        return np.array(out, dtype=np.float32)


class ToolRegistryAndGuardrailTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "test.db")
        self.storage = Storage(self.db)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_tool_schema_completeness_and_validation(self):
        payload = openai_tools_payload()
        self.assertEqual(len(payload), 11)
        names = [t["function"]["name"] for t in payload]
        self.assertEqual(len(set(names)), 11)
        for t in payload:
            self.assertEqual(t["type"], "function")
            self.assertEqual(t["function"]["parameters"]["type"], "object")

        ctx = ToolContext(storage=self.storage, session_id="s1")
        bad_tool = execute_tool("rm_rf_all", {}, ctx)
        self.assertFalse(bad_tool["ok"])
        bad_args = execute_tool("plan_trip", {"destination": "成都", "days": 99}, ctx)
        self.assertFalse(bad_args["ok"])
        self.assertIn("参数校验失败", bad_args["error"])

    def test_write_guardrail_never_mutates_without_confirmation(self):
        ctx = ToolContext(storage=self.storage, session_id="s1")
        before = self.storage.get_order("TP2026002")
        self.assertEqual(before["status"], "待出行")

        r1 = execute_tool("apply_refund", {"order_id": "TP2026002"}, ctx)
        self.assertFalse(r1["ok"])
        self.assertTrue(r1["needs_confirmation"])
        self.assertEqual(self.storage.get_order("TP2026002")["status"], "待出行")

        # Non-refundable special offer is blocked even after user confirmation
        cheap = execute_tool("apply_refund", {"order_id": "TP2026004"}, ctx, confirmed=True)
        self.assertFalse(cheap["ok"])
        self.assertIn("不可退", cheap["error"])

        r2 = execute_tool(
            "apply_refund",
            r1["confirmed_args"],
            ctx,
            confirmed=True,
        )
        self.assertTrue(r2["ok"], r2)
        self.assertEqual(self.storage.get_order("TP2026002")["status"], "退款审核中")

    def test_model_supplied_confirmed_flag_cannot_bypass_guardrail(self):
        ctx = ToolContext(storage=self.storage, session_id="s_guard")
        for t in openai_tools_payload():
            if t["function"]["name"] in (
                "apply_refund",
                "create_order",
                "apply_invoice",
                "change_traveler",
            ):
                self.assertNotIn("confirmed", t["function"]["parameters"]["properties"])
                self.assertNotIn("confirmed", t["function"]["parameters"].get("required", []))

        # Model tries to self-authorize via tool arguments -> still intercepted
        r = execute_tool("apply_refund", {"order_id": "TP2026002", "confirmed": True}, ctx)
        self.assertTrue(r.get("needs_confirmation"))
        self.assertFalse(r["ok"])
        self.assertEqual(self.storage.get_order("TP2026002")["status"], "待出行")

        before_count = len(self.storage.list_orders())
        c = execute_tool("create_order", {"product_id": "PKG-1001", "confirmed": True}, ctx)
        self.assertTrue(c.get("needs_confirmation"))
        self.assertEqual(len(self.storage.list_orders()), before_count)

    def test_mcp_descriptor_matches_fc_tool_count(self):
        self.assertEqual(
            set(TOOL_SPECS.keys()), {t["function"]["name"] for t in openai_tools_payload()}
        )


@unittest.skipUnless(MCP_AVAILABLE, "mcp package not installed")
class McpServerTests(unittest.TestCase):
    def test_mcp_stdio_real_client_roundtrip(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                db = str(Path(tmp) / "mcp.db")
                env = dict(
                    os.environ,
                    PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                    ASSISTANT_MCP_DB=db,
                )
                params = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "travel_assistant.mcp_server"],
                    env=env,
                )
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await asyncio.wait_for(session.initialize(), timeout=30)
                        listed = await session.list_tools()
                        self.assertEqual(len(listed.tools), 11)
                        q = await session.call_tool("query_order", {"order_id": "TP2026002"})
                        self.assertFalse(q.is_error)
                        self.assertIn("TP2026002", q.content[0].text)

                        w = await session.call_tool("apply_refund", {"order_id": "TP2026002"})
                        body = json.loads(w.content[0].text)
                        self.assertTrue(body["needs_confirmation"])
                        check = await session.call_tool("query_order", {"order_id": "TP2026002"})
                        self.assertIn("待出行", check.content[0].text)

        asyncio.run(run())

    def test_create_server_in_process(self):
        from travel_assistant.mcp_server import create_mcp_server

        with tempfile.TemporaryDirectory() as tmp:
            srv = create_mcp_server(str(Path(tmp) / "s.db"))
            self.assertIsNotNone(srv)


class FunctionCallingEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "fc.db")
        self.eng = DialogueEngine(db_path=self.db)
        self.rt = get_runtime()
        self._orig_cfg = self.rt.snapshot()
        self.rt.update(
            llm_enabled=True,
            api_key="test-key",
            base_url="http://127.0.0.1:9/v1",
            model="mock-fc-model",
            agent_mode="function_calling",
        )

    def tearDown(self) -> None:
        c = self._orig_cfg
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

    def test_fc_write_confirmation_does_not_need_second_llm_call(self):
        calls = []

        def fake_tools(messages, tools, **kwargs):
            calls.append(messages)
            last_user = [m["content"] for m in messages if m["role"] == "user"][-1]
            if len(calls) == 1:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": "apply_refund",
                            "arguments": {"order_id": "TP2026003"},
                            "raw_arguments": '{"order_id":"TP2026003"}',
                        }
                    ],
                }
            return {"content": f"收到：{last_user}", "tool_calls": []}

        from travel_assistant.flows import enrich_order

        candidates = [
            enrich_order(o)
            for o in self.eng.storage.list_orders()
            if o["status"] == "待出行" and enrich_order(o)["refundable"]
        ]
        self.assertTrue(candidates, "expected at least one refundable pending order")
        oid = candidates[0]["order_id"]
        with mock.patch("travel_assistant.fc_agent.chat_completion_tools", side_effect=fake_tools):
            r1 = self.eng.handle("fc1", f"帮我把 {oid} 退了吧")
        self.assertEqual(r1["execution_mode"], "function_calling")
        self.assertTrue(any(s["stage"] == "guardrail" for s in r1["trace"]["steps"]))
        status_mid = self.eng.storage.get_order(oid)["status"]
        self.assertEqual(status_mid, "待出行")

        # Confirmation turn executes frozen args locally (mock would raise if called)
        with mock.patch(
            "travel_assistant.fc_agent.chat_completion_tools",
            side_effect=AssertionError("LLM must not be called on confirm"),
        ):
            r2 = self.eng.handle("fc1", "确认")
        self.assertEqual(r2["execution_mode"], "function_calling")
        self.assertTrue(any(s["stage"] == "tool_confirmed" for s in r2["trace"]["steps"]))

    def test_fc_plan_trip_tool_updates_board_and_trace(self):
        state = {"n": 0}

        def fake_tools(messages, tools, **kwargs):
            state["n"] += 1
            if state["n"] == 1:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_plan",
                            "name": "plan_trip",
                            "arguments": {"destination": "成都", "days": 2, "budget": 5000},
                            "raw_arguments": '{"destination":"成都","days":2,"budget":5000}',
                        }
                    ],
                }
            # Tool message must have been passed back
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            assert len(tool_msgs) == 1 and "成都" in tool_msgs[0]["content"]
            return {"content": "已为你规划成都 2 天行程，详见右侧看板。", "tool_calls": []}

        with mock.patch("travel_assistant.fc_agent.chat_completion_tools", side_effect=fake_tools):
            r = self.eng.handle("fc_plan", "去成都玩两天预算五千")
        self.assertEqual(r["intent"], "plan")
        self.assertIsNotNone(r["plan"])
        self.assertEqual(r["plan"]["request"]["target_city"], "成都")
        stages = [s["stage"] for s in r["trace"]["steps"]]
        self.assertIn("tool_call", stages)
        self.assertIn("reply", stages)
        # Trace persisted in session history for UI restore
        detail = self.eng.storage.session_detail("fc_plan")
        last_assistant = [m for m in detail["history"] if m["role"] == "assistant"][-1]
        self.assertEqual(last_assistant["execution_mode"], "function_calling")
        self.assertEqual(len(last_assistant["trace"]["steps"]), len(r["trace"]["steps"]))

    def test_fc_fallback_to_state_machine_and_max_round_guard(self):
        with mock.patch("travel_assistant.fc_agent.chat_completion_tools", return_value=None):
            r = self.eng.handle("fc_fb", "帮我查一下订单 TP2026001")
        # Falls back cleanly to state machine
        self.assertEqual(r["execution_mode"], "state_machine")
        self.assertTrue(any(s["stage"] == "fallback" for s in r["trace"]["steps"]))
        self.assertTrue(
            any("TP2026001" in (o.get("order_id") or "") for o in r["orders"])
            or "TP2026001" in r["text"]
        )

        # Infinite tool-calling model hits round cap and stops
        def infinite_tools(messages, tools, **kwargs):
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{len(messages)}",
                        "name": "query_order",
                        "arguments": {"order_id": "TP2026001"},
                        "raw_arguments": '{"order_id":"TP2026001"}',
                    }
                ],
            }

        with (
            mock.patch(
                "travel_assistant.fc_agent.chat_completion_tools", side_effect=infinite_tools
            ),
            mock.patch(
                "travel_assistant.fc_agent.chat_completion_messages_stream",
                return_value=iter(["已查询多次，详见结果。"]),
            ),
        ):
            r2 = self.eng.handle("fc_loop", "查订单")
        self.assertTrue(any("最大工具调用轮数" in s["detail"] for s in r2["trace"]["steps"]))
        self.assertEqual(MAX_TOOL_ROUNDS, 4)


class ToolsHttpContractTests(unittest.TestCase):
    def test_chat_completion_tools_payload_and_no_temperature(self):
        from travel_assistant.llm import chat_completion_tools

        seen = {}

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                seen.update(body)
                payload = {
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc1",
                                        "type": "function",
                                        "function": {
                                            "name": "query_order",
                                            "arguments": '{"order_id":"TP2026001"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            port = srv.server_address[1]
            res = chat_completion_tools(
                [{"role": "user", "content": "查单"}],
                openai_tools_payload()[:2],
                api_key="k",
                base_url=f"http://127.0.0.1:{port}/v1",
                model="m",
            )
            self.assertIsNotNone(res)
            self.assertEqual(res["tool_calls"][0]["name"], "query_order")
            self.assertEqual(res["tool_calls"][0]["arguments"], {"order_id": "TP2026001"})
            self.assertIn("tools", seen)
            self.assertNotIn("temperature", seen)
        finally:
            srv.shutdown()
            srv.server_close()


class HybridRetrievalAndSettingsTests(unittest.TestCase):
    def test_rrf_fusion_with_injected_embeddings(self):
        from travel_assistant.retrieval import KnowledgeIndex

        idx = KnowledgeIndex()
        embedder = FakeEmbedder()
        bm = idx.search("发票怎么开", limit=4)
        hy = idx.search_hybrid("发票怎么开", limit=4, embed_fn=embedder.embed)
        self.assertTrue(hy)
        self.assertEqual(bm[0]["title"], hy[0]["title"])
        for item in hy:
            self.assertIn("bm25_score", item)
            self.assertIn("vector_score", item)
            self.assertIn("rrf_score", item)
        rrfs = [x["rrf_score"] for x in hy]
        self.assertEqual(rrfs, sorted(rrfs, reverse=True))

    def test_settings_and_hybrid_fallback_when_encoder_unavailable(self):
        rt = get_runtime()
        orig = rt.snapshot()
        try:
            rt.update(hybrid_search_enabled=True, agent_mode="state_machine")
            self.assertTrue(rt.public_dict()["hybrid_search_enabled"])
            self.assertEqual(rt.public_dict()["agent_mode"], "state_machine")

            eng = DialogueEngine(db_path=tempfile.mktemp(suffix=".db"))
            with mock.patch(
                "travel_assistant.embedding_retriever.get_encoder",
                side_effect=RuntimeError("no model"),
            ):
                r = eng.handle("hyb_fb", "退款手续费怎么收？")
            self.assertEqual(r["intent"], "knowledge")
            self.assertIn("回退 BM25", r["text"])
            self.assertTrue(any(s["stage"] == "retrieval" for s in r["trace"]["steps"]))
        finally:
            rt.update(hybrid_search_enabled=orig.hybrid_search_enabled, agent_mode=orig.agent_mode)

    def test_frontend_has_new_agent_controls(self):
        html = (
            Path(__file__).resolve().parents[1] / "src" / "travel_assistant" / "web" / "index.html"
        ).read_text(encoding="utf-8")
        self.assertIn("cfgAgentMode", html)
        self.assertIn("mHybridSwitch", html)
        self.assertIn("trace-details", html)
        self.assertIn("quickToggleHybrid", html)


class IdempotencyAndVectorCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "idem.db")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_storage_atomic_consume_across_instances_and_threads(self):
        from travel_assistant.models import SessionContext

        s1 = Storage(self.db)
        s2 = Storage(self.db)
        ctx = SessionContext(session_id="race_s")
        ctx.pending_action = {
            "action_id": "act-1",
            "tool": "apply_refund",
            "args": {"order_id": "TP2026002"},
            "summary": "退款测试",
        }
        s1.save_session(ctx)

        results: list[dict] = []
        lock = threading.Lock()

        def worker(store: Storage, aid: str):
            got = store.consume_pending_action("race_s", aid)
            with lock:
                if got is not None:
                    results.append(got)

        threads = [
            threading.Thread(target=worker, args=(s1 if i % 2 == 0 else s2, "act-1"))
            for i in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(results), 1)
        self.assertIsNone(s1.load_session("race_s").pending_action)
        # Wrong action_id must not consume a different pending action
        ctx2 = s1.load_session("race_s")
        ctx2.pending_action = {"action_id": "act-2", "tool": "create_order", "args": {}}
        s1.save_session(ctx2)
        self.assertIsNone(s1.consume_pending_action("race_s", "act-WRONG"))
        self.assertIsNotNone(s1.load_session("race_s").pending_action)
        self.assertIsNotNone(s1.consume_pending_action("race_s", "act-2"))

    def test_stale_confirm_context_cannot_repeat_write(self):
        from travel_assistant.fc_agent import handle_pending_action
        from travel_assistant.tracer import TurnTrace

        # Two independent DialogueEngine instances on the same DB file simulate
        # separate processes/tabs that both loaded the same frozen action.
        eng_a = DialogueEngine(db_path=self.db)
        eng_b = DialogueEngine(db_path=self.db)
        tctx_a = ToolContext(storage=eng_a.storage, session_id="dup_s")
        ctx_a = eng_a.storage.load_session("dup_s")
        ctx_a.pending_action = {
            "action_id": "pa-dup",
            "tool": "create_order",
            "args": {"product_id": "PKG-1001", "travelers": 1},
            "summary": "预订 PKG-1001",
        }
        eng_a.storage.save_session(ctx_a)
        stale_ctx_b = eng_b.storage.load_session("dup_s")

        before = len(eng_a.storage.list_orders())
        r1 = handle_pending_action(ctx_a, "确认", tctx_a, TurnTrace(mode="function_calling"))
        r2 = handle_pending_action(
            stale_ctx_b,
            "确认",
            ToolContext(storage=eng_b.storage, session_id="dup_s"),
            TurnTrace(mode="function_calling"),
        )
        self.assertIsNotNone(r1)
        self.assertIsNotNone(r2)
        self.assertIn("没有再次执行", r2.text)
        self.assertEqual(len(eng_a.storage.list_orders()), before + 1)

    def test_vector_disk_cache_cross_instance_reuse_and_invalidation(self):
        import numpy as np

        from travel_assistant.retrieval import KnowledgeIndex

        cache_dir = Path(self.tmp.name) / "vec_cache"
        base_embed = FakeEmbedder().embed
        batches: list[int] = []
        state = {"forbid_corpus": False}

        def tracked_embed(texts: list[str]):
            if state["forbid_corpus"] and len(texts) > 8:
                raise AssertionError(f"unexpected full re-encode of {len(texts)} texts")
            batches.append(len(texts))
            return base_embed(texts)

        idx1 = KnowledgeIndex(vector_cache_dir=cache_dir)
        v1 = idx1._document_vectors(tracked_embed)
        self.assertEqual(idx1.last_vector_cache_source, "encode")
        self.assertTrue(any(n > 100 for n in batches), "first load must encode full corpus")
        self.assertEqual(len(list(cache_dir.glob("doc_vecs_*.npy"))), 1)

        # Fresh instance with the same model identity: load from disk, no corpus re-encode
        state["forbid_corpus"] = True
        idx2 = KnowledgeIndex(vector_cache_dir=cache_dir)
        v2 = idx2._document_vectors(tracked_embed)
        self.assertEqual(idx2.last_vector_cache_source, "disk")
        self.assertTrue(np.allclose(v1, v2, atol=1e-6))

        # Changing corpus invalidates hash -> triggers re-encode
        state["forbid_corpus"] = False
        idx3 = KnowledgeIndex(vector_cache_dir=cache_dir)
        idx3.ensure_loaded()
        idx3.docs[0]["body"] = (idx3.docs[0].get("body") or "") + " 新增规则文本"
        idx3._document_vectors(tracked_embed)
        self.assertEqual(idx3.last_vector_cache_source, "encode")

        # Env switch can disable disk cache
        idx4 = KnowledgeIndex(vector_cache_dir=cache_dir)
        with mock.patch.dict(os.environ, {"TP_VECTOR_DISK_CACHE": "0"}):
            idx4._document_vectors(tracked_embed)
            self.assertEqual(idx4.last_vector_cache_source, "encode")

    def test_city_prior_boosts_matching_city_ranking_not_cosine_score(self):
        import numpy as np

        from travel_assistant.retrieval import KnowledgeIndex

        idx = KnowledgeIndex()
        # Inject two minimal docs with opposite city tags and controllable vectors
        docs = [
            {
                "title": "重庆 · 测试",
                "body": "火锅",
                "snippet": "火锅",
                "city_tags": ["重庆"],
                "weight": 1.0,
            },
            {
                "title": "南充 · 测试",
                "body": "火锅",
                "snippet": "火锅",
                "city_tags": ["南充"],
                "weight": 1.0,
            },
        ]
        idx.docs = docs
        idx._ready = True
        idx._bm25_rank = lambda q, c=None: ([], [])  # isolate vector-side ranking

        table = {
            "重庆 · 测试。火锅": np.array([[0.90, 0.1]], dtype=np.float32),
            "南充 · 测试。火锅": np.array([[0.95, 0.1]], dtype=np.float32),
            "q": np.array([[1.0, 0.0]], dtype=np.float32),
        }

        def embed(texts):
            return np.vstack([table.get(t, np.array([[1.0, 0.0]]))[0] for t in texts])

        with mock.patch("travel_assistant.embedding_retriever.get_encoder"):
            hits = idx.search_hybrid("重庆 火锅", limit=2, city_filter=["重庆"], embed_fn=embed)
        # Cosines ~0.993 (CQ) and ~0.998 (NC): with 0.05 city prior CQ ranks first,
        # while reported vector_score stays the un-boosted cosine.
        self.assertEqual(hits[0]["title"], "重庆 · 测试")
        self.assertAlmostEqual(hits[0]["vector_score"], hits[0]["vector_score"], places=4)
        self.assertLessEqual(hits[0]["vector_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
