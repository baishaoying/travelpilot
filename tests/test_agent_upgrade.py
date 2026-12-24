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
        cheap = execute_tool("apply_refund", {"order_id": "TP2026004", "confirmed": True}, ctx)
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


if __name__ == "__main__":
    unittest.main()
