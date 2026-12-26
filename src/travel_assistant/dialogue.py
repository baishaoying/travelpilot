"""Dialogue orchestrator: intent routing, multi-turn slot filling, task interruption & resume."""

from __future__ import annotations

import os
import queue
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from travel_assistant.fc_agent import handle_pending_action, run_function_calling_turn
from travel_assistant.flows import FlowEngine, FlowResult, _extract_invoice_title
from travel_assistant.intents import _CHITCHAT, _KNOWLEDGE_HINT, classify_intent, llm_nlu_fallback
from travel_assistant.llm import chat_completion, chat_completion_stream
from travel_assistant.models import INTENT_LABELS, Reply, SessionContext, TaskFrame
from travel_assistant.retrieval import (
    BY_URL,
    CC0_URL,
    filter_bm25_confident,
    filter_hybrid_confident,
    get_index,
)
from travel_assistant.runtime import get_runtime
from travel_assistant.storage import Storage
from travel_assistant.tools import ToolContext
from travel_assistant.tracer import TurnTrace
from travel_assistant.web_search import search_web

ROOT = Path(__file__).resolve().parents[2]

_RESUME_RE = re.compile(r"^(继续(?:刚才|上次)?|接着(?:办|刚才)?|继续办理)\s*(.*)$")
_CANCEL_ALL_RE = re.compile(r"^(?:取消任务|不办了|算了不办了|放弃办理|终止任务)$")


def _ds_url() -> str:
    return "https://creativecommons.org/publicdomain/zero/1.0/"


class DialogueEngine:
    """Multi-turn travel customer-service engine (original implementation)."""

    def __init__(self, storage: Storage | None = None, db_path: str | Path | None = None) -> None:
        resolved = db_path or os.environ.get("ASSISTANT_DB") or (ROOT / "assistant_local.db")
        self.storage = storage or Storage(resolved)
        self.flows = FlowEngine(self.storage)
        self.index = get_index()
        self._session_locks: dict[str, threading.RLock] = {}
        self._session_locks_guard = threading.Lock()

    def _lock_for(self, session_id: str) -> threading.RLock:
        with self._session_locks_guard:
            return self._session_locks.setdefault(session_id, threading.RLock())

    def session_lock(self, session_id: str) -> threading.RLock:
        """Return the per-session RLock shared by chat turns and session writes."""
        return self._lock_for(session_id)

    def reset(self, session_id: str) -> None:
        """Delete session state under its lock so an in-flight turn cannot re-create it."""
        with self._lock_for(session_id):
            self.storage.reset_session(session_id)

    def update_plan(self, session_id: str, plan: dict[str, Any]) -> bool:
        """Atomically update only `plan` under the session lock (never full-snapshot overwrite)."""
        with self._lock_for(session_id):
            return self.storage.update_session_plan(session_id, plan)

    def handle_stream(self, session_id: str, text: str) -> Iterator[dict[str, Any]]:
        """Yield streaming delta events followed by a final structured event."""
        q: queue.Queue[dict[str, Any]] = queue.Queue()

        def worker() -> None:
            try:
                data = self.handle(
                    session_id,
                    text,
                    on_token=lambda tok: q.put({"type": "delta", "text": tok}),
                )
                q.put({"type": "__done__", "data": data})
            except Exception as exc:  # noqa: BLE001
                q.put({"type": "__error__", "message": str(exc)})

        threading.Thread(target=worker, daemon=True).start()
        streamed_llm = False
        while True:
            ev = q.get()
            kind = ev.get("type")
            if kind == "__done__":
                data = ev["data"]
                if not streamed_llm and data.get("text"):
                    full = data["text"]
                    for i in range(0, len(full), 14):
                        yield {"type": "delta", "text": full[i : i + 14]}
                        time.sleep(0.012)
                yield {"type": "final", "data": data}
                return
            if kind == "__error__":
                yield {"type": "error", "message": ev.get("message", "处理出错")}
                return
            streamed_llm = True
            yield ev

    def handle(
        self,
        session_id: str,
        text: str,
        *,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Serialize turns per session so concurrent submits never double-execute."""
        with self._lock_for(session_id):
            return self._handle_impl(session_id, text, on_token=on_token)

    def _handle_impl(
        self,
        session_id: str,
        text: str,
        *,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        start = time.perf_counter()
        clean = (text or "").strip()
        if not clean:
            raise ValueError("消息内容不能为空")

        ctx = self.storage.load_session(session_id)
        ctx.session_id = session_id
        ctx.history.append({"role": "user", "text": clean})

        reply: Reply | None = None
        rt_cfg = get_runtime().snapshot()
        rt_ready = get_runtime().llm_ready()
        trace = TurnTrace(
            mode="state_machine",
            model=rt_cfg.model if rt_ready else "",
        )

        # 0) Frozen write-action confirmation (created by Function Calling guardrail)
        if ctx.pending_action:
            tctx = ToolContext(
                storage=self.storage,
                session_id=ctx.session_id,
                current_plan=ctx.plan,
                allow_network=rt_cfg.search_enabled,
                index=self.index,
            )
            reply = handle_pending_action(ctx, clean, tctx, trace)
            if reply is not None:
                ctx.plan = tctx.current_plan
                reply.trace = trace.to_dict()

        # 1) Explicit resume of an interrupted task
        m_resume = _RESUME_RE.match(clean)
        if reply is not None:
            pass
        elif m_resume and not re.search(r"行程|规划", clean):
            trace.add("resume", "命中「继续」恢复指令，弹出 paused_tasks 栈顶任务")
            if ctx.paused_tasks:
                task = ctx.paused_tasks.pop()
                ctx.active_task = task
                rest = (m_resume.group(2) or "").strip(" ，,。")
                if rest:
                    reply = self._run_flow(
                        ctx,
                        task.flow,
                        rest,
                        prefix=f"好的，接着刚才的「{task.label()}」继续办理。\n",
                    )
                else:
                    reply = Reply(
                        text=f"好的，接着刚才的「{task.label()}」继续办理：{self.flows.current_prompt(task)}",
                        intent="task",
                        intent_label=INTENT_LABELS["task"],
                        session_id=ctx.session_id,
                        task_label=task.label(),
                    )
            else:
                reply = Reply(
                    text="当前没有暂停中的待办任务。你可以直接说“我要退款”“查订单”或“帮我规划行程”。",
                    intent="task",
                    intent_label=INTENT_LABELS["task"],
                    session_id=session_id,
                )

        # 2) Explicit task cancellation (when not handled inside a confirm flow)
        elif _CANCEL_ALL_RE.match(clean) and ctx.active_task is not None:
            label = ctx.active_task.label()
            ctx.active_task = None
            reply = Reply(
                text=f"已为你取消当前的「{label}」任务。",
                intent="task",
                intent_label=INTENT_LABELS["task"],
                session_id=session_id,
                task_label=label,
            )

        # 3) Active task handling: consume, answer side-question, or interrupt
        elif ctx.active_task is not None and self._looks_like_task_input(clean, ctx.active_task):
            reply = self._run_flow(ctx, ctx.active_task.flow, clean)

        elif ctx.active_task is not None:
            intent, new_flow = classify_intent(clean, has_plan=ctx.plan is not None)
            active = ctx.active_task

            # New explicit different task request -> push current task to stack
            if intent == "task" and new_flow and new_flow != active.flow:
                paused_label = active.label()
                ctx.paused_tasks.append(active)
                ctx.active_task = None
                reply = self._run_flow(
                    ctx,
                    new_flow or "product_consult",
                    clean,
                    intent="task",
                )
                reply.paused_hint = f"你之前的「{paused_label}」已暂存，回复「继续」即可接着办理，或回复「取消任务」结束它。"
            # Strong new itinerary planning request -> pause current business task
            elif intent == "plan" and (len(clean) >= 8 or re.search(r"去|到|玩|天", clean)):
                paused_label = active.label()
                ctx.paused_tasks.append(active)
                ctx.active_task = None
                reply = self._run_plan(ctx, clean)
                reply.paused_hint = (
                    f"刚才的「{paused_label}」已为你保留进度，回复「继续」可接着办理。"
                )
            # Side policy question during a task -> answer without losing task state
            elif intent == "knowledge":
                side = self._run_knowledge(ctx, clean, on_token=on_token, trace=trace)
                prompt = self.flows.current_prompt(active)
                side.text = f"{side.text}\n\n——\n回到刚才的「{active.label()}」：{prompt}"
                side.task_label = active.label()
                reply = side
            # Short casual greeting mid-task -> answer warmly, then gently re-prompt slot
            elif (
                intent == "chitchat"
                and len(clean) <= 14
                and not re.search(r"取消|确认", clean)
                and self._looks_like_non_slot(clean, active)
            ):
                side = self._run_chitchat(ctx, clean, on_token=on_token)
                side.text = (
                    f"{side.text}\n\n另外，你的「{active.label()}」还在办理中："
                    f"{self.flows.current_prompt(active)}"
                )
                side.task_label = active.label()
                reply = side
            else:
                # Colloquial utterance during a task: LLM NLU may catch a switch of business intent
                if intent == "chitchat" and get_runtime().llm_ready():
                    nlu = llm_nlu_fallback(
                        clean,
                        has_active_task=True,
                        has_plan=ctx.plan is not None,
                        timeout=8.0,
                    )
                    if nlu and nlu["intent"] == "task" and nlu["flow"] != active.flow:
                        paused_label = active.label()
                        ctx.paused_tasks.append(active)
                        ctx.active_task = None
                        reply = self._run_flow(
                            ctx,
                            nlu["flow"] or "product_consult",
                            clean,
                            intent="task",
                            initial_slots=nlu.get("slots"),
                        )
                        reply.paused_hint = f"识别到你临时要办理另一项业务，之前的「{paused_label}」已暂存，回复「继续」可恢复。"
                    else:
                        reply = self._run_flow(ctx, active.flow, clean)
                else:
                    reply = self._run_flow(ctx, active.flow, clean)

        # 4) No active task -> optional Function Calling or normal state machine dispatch
        if reply is None:
            if rt_cfg.agent_mode == "function_calling" and rt_ready:
                trace.mode = "function_calling"
                reply = run_function_calling_turn(self, ctx, clean, trace=trace, on_token=on_token)
                if reply is not None:
                    trace.mode = "function_calling"
                    reply.trace = trace.to_dict()

        if reply is None:
            trace.mode = "state_machine"
            intent, flow = classify_intent(clean, has_plan=ctx.plan is not None)
            trace.add(
                "intent_rule", f"规则意图路由：intent={intent}" + (f", flow={flow}" if flow else "")
            )
            nlu_slots: dict[str, Any] | None = None
            low_conf = (intent == "chitchat" and not _CHITCHAT.match(clean)) or (
                intent == "knowledge"
                and not _KNOWLEDGE_HINT.search(clean)
                and bool(re.search(r"退|订单|发票|开票|改|订|钱", clean))
            )
            if low_conf and get_runtime().llm_ready():
                trace.add("nlu_call", "规则低置信命中口语化模糊表达，调用 LLM NLU JSON 兜底")
                nlu = llm_nlu_fallback(
                    clean,
                    has_active_task=False,
                    has_plan=ctx.plan is not None,
                    timeout=8.0,
                )
                trace.add(
                    "nlu_result",
                    f"NLU 返回：{nlu}" if nlu else "NLU 返回非合法 JSON 或超时，静默回退原规则结果",
                )
                if nlu and (
                    nlu["intent"] != intent or (nlu["intent"] == "task" and nlu["flow"] != flow)
                ):
                    intent = nlu["intent"]
                    flow = nlu["flow"]
                    nlu_slots = nlu.get("slots")
            if intent == "task":
                reply = self._run_flow(
                    ctx, flow or "product_consult", clean, initial_slots=nlu_slots
                )
            elif intent == "plan":
                reply = self._run_plan(ctx, clean)
            elif intent == "knowledge":
                reply = self._run_knowledge(ctx, clean, on_token=on_token, trace=trace)
            else:
                reply = self._run_chitchat(ctx, clean, on_token=on_token)

        ctx.last_intent = reply.intent
        reply.latency_ms = round((time.perf_counter() - start) * 1000, 1)
        if trace.mode == "state_machine" and (
            not trace.steps or trace.steps[-1].get("stage") != "reply"
        ):
            trace.add(
                "reply", f"完成状态机分支：intent={reply.intent}，耗时 {reply.latency_ms:.0f} ms"
            )
        reply.trace = trace.to_dict()
        ctx.history.append(
            {
                "role": "assistant",
                "text": reply.text[:1500],
                "intent": reply.intent,
                "intent_label": reply.intent_label,
                "task_label": reply.task_label or "",
                "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                "sources": reply.sources,
                "products": reply.products,
                "orders": reply.orders,
                "execution_mode": reply.execution_mode,
                "trace": reply.trace,
            }
        )
        self.storage.save_session(ctx)

        # Keep the latest itinerary on the board even while user switches topic
        if reply.plan is None and reply.intent != "plan":
            reply.plan = ctx.plan
        reply.session_id = session_id
        data = reply.to_dict()
        data["paused_tasks"] = [t.label() for t in ctx.paused_tasks]
        data["active_task"] = ctx.active_task.label() if ctx.active_task else None
        return data

    # ------------------------------------------------------------------
    # Flow execution wrapper
    # ------------------------------------------------------------------
    @staticmethod
    def _looks_like_task_input(text: str, task) -> bool:
        from travel_assistant.flows import _is_affirm, _is_cancel

        s = task.slots
        if task.awaiting_confirm and (_is_affirm(text) or _is_cancel(text)):
            return True
        if not task.awaiting_confirm:
            has_oid = bool(re.search(r"(?i)tp\d{5,}", text))
            if task.flow in ("order_query", "refund_apply"):
                if has_oid:
                    return True
                if re.fullmatch(r"[A-Za-z0-9-]{5,20}", text) and not text.isalpha():
                    return True
            elif task.flow == "order_create":
                if re.search(r"(?i)PKG-\d{4}", text):
                    return True
                if re.search(r"\d{1,2}\s*(?:人|位|名)", text) or re.search(
                    r"[一二两三两四五六七八九十]\s*(?:个人|人|位|名)", text
                ):
                    return True
                if (
                    s.get("product_id")
                    and not s.get("travelers")
                    and re.fullmatch(r"\s*\d{1,2}\s*", text)
                ):
                    return True
            elif task.flow == "invoice_apply":
                if not s.get("order_id") and has_oid:
                    return True
                if s.get("order_id") and not s.get("invoice_title"):
                    if _extract_invoice_title(text):
                        return True
                if (
                    s.get("invoice_title")
                    and s.get("invoice_title") != "个人"
                    and not s.get("tax_no")
                ):
                    if re.search(r"(?<![0-9A-Za-z])[0-9A-Za-z]{15,20}(?![0-9A-Za-z])", text):
                        return True
            elif task.flow == "change_traveler":
                if not s.get("order_id") and has_oid:
                    return True
                if (
                    s.get("order_id")
                    and not s.get("new_name")
                    and re.search(r"(?:姓名|名字)", text)
                ):
                    return True
                if (
                    s.get("new_name")
                    and not s.get("traveler_id")
                    and re.search(
                        r"(?<![0-9A-Za-z])(\d{17}[\dXx]|[A-Za-z]\d{7,14})(?![0-9A-Za-z])", text
                    )
                ):
                    return True
        return False

    @staticmethod
    def _looks_like_non_slot(text: str, task) -> bool:
        """Whether a short chitchat-looking input is a side greeting rather than a slot value."""
        if (
            task.flow == "order_create"
            and not task.slots.get("travelers")
            and re.search(r"人|位|名", text)
        ):
            return False
        if (
            task.flow == "invoice_apply"
            and task.slots.get("order_id")
            and not task.slots.get("invoice_title")
        ):
            return False
        if (
            task.flow == "change_traveler"
            and task.slots.get("order_id")
            and not task.slots.get("new_name")
        ):
            return False
        return True

    def _run_flow(
        self,
        ctx: SessionContext,
        flow: str,
        text: str,
        prefix: str = "",
        intent: str = "task",
        initial_slots: dict[str, Any] | None = None,
    ) -> Reply:
        task = ctx.active_task if ctx.active_task and ctx.active_task.flow == flow else None
        if task is None and initial_slots:
            allowed = {"order_id", "product_id", "travelers", "invoice_title", "new_name"}
            clean_slots: dict[str, Any] = {}
            for k in allowed:
                if k in initial_slots and isinstance(initial_slots[k], (str, int)):
                    val = initial_slots[k]
                    clean_slots[k] = str(val).upper() if k in ("order_id", "product_id") else val
            if (
                isinstance(clean_slots.get("travelers"), str)
                and str(clean_slots["travelers"]).isdigit()
            ):
                clean_slots["travelers"] = int(clean_slots["travelers"])
            task = TaskFrame(flow=flow, slots=clean_slots)
        if task is None:
            # Starting a fresh flow: drop stale paused frames of the same flow
            ctx.paused_tasks = [t for t in ctx.paused_tasks if t.flow != flow]
        # Fresh task request always starts a clean frame
        res: FlowResult = self.flows.advance(task, flow, text)
        ctx.active_task = res.task
        extra_sources = [s for s in res.sources]
        reply = Reply(
            text=prefix + res.reply_text,
            intent=intent,
            intent_label=INTENT_LABELS.get(intent, "业务办理"),
            session_id=ctx.session_id,
            task_label=res.task.label()
            if res.task
            else ("业务办理完成" if intent == "task" else None),
            sources=extra_sources,
            products=res.products,
            orders=res.orders,
        )
        if res.task is None and ctx.paused_tasks:
            labels = "、".join(t.label() for t in ctx.paused_tasks)
            reply.paused_hint = (
                f"当前任务已办结。你还有暂存任务（{labels}），回复「继续」接着处理。"
            )
        return reply

    # ------------------------------------------------------------------
    # Knowledge & provenance
    # ------------------------------------------------------------------
    def _run_knowledge(
        self,
        ctx: SessionContext,
        text: str,
        *,
        on_token: Callable[[str], None] | None = None,
        trace: TurnTrace | None = None,
    ) -> Reply:
        rt_cfg = get_runtime().snapshot()
        cities = self.index.extract_cities(text)
        hybrid_used = False
        hybrid_note = ""
        hits: list[dict[str, Any]] = []
        confident: list[dict[str, Any]] = []
        if rt_cfg.hybrid_search_enabled:
            try:
                from travel_assistant.embedding_retriever import get_encoder

                hits = self.index.search_hybrid(
                    text, limit=6, city_filter=cities or None, embed_fn=get_encoder().embed
                )
                hybrid_used = True
                confident = filter_hybrid_confident(hits)
            except Exception as exc:  # noqa: BLE001
                hybrid_note = (
                    f"\n\n（向量模型当前不可用：{type(exc).__name__}，本次已自动回退 BM25 检索。）"
                )

        if not hybrid_used:
            hits = self.index.search(text, limit=4, city_filter=cities or None)
            confident = filter_bm25_confident(hits)
        if trace is not None:
            mode_txt = (
                "Hybrid RAG（BM25 + 向量余弦 RRF 融合）" if hybrid_used else "纯 BM25 关键词检索"
            )
            trace.add(
                "retrieval",
                f"{mode_txt}：候选 {len(hits)} 条，按拒识阈值采信 {len(confident)} 条",
            )

        # Live web search (only when the search switch is turned on)
        web_hits: list[dict[str, str]] = []
        web_note = ""
        if rt_cfg.search_enabled:
            try:
                web_hits = search_web(text, limit=3, timeout=rt_cfg.search_timeout)
            except Exception as exc:
                web_note = (
                    f"（联网搜索暂时不可用：{type(exc).__name__}，本次已自动回退到本地资料。）"
                )
            if not web_hits and not web_note:
                web_note = "（联网搜索未返回匹配网页，本次基于本地知识库回答。）"

        # Evidence items are built in exact order so [1]..[n] match sources 1:1
        evidence_items: list[dict[str, str]] = []
        for h in confident:
            evidence_items.append(
                {
                    "title": h["title"],
                    "origin": h["origin"],
                    "url": h["url"],
                    "license": h["license"],
                    "license_url": h["license_url"],
                    "note": h["note"],
                    "snippet": h["snippet"][:240],
                }
            )
        for w in web_hits:
            evidence_items.append(
                {
                    "title": w["title"],
                    "origin": "Bing 联网搜索",
                    "url": w["url"],
                    "license": "第三方网页（版权归原作者）",
                    "license_url": w["url"],
                    "note": "实时网页检索摘要，内容时效与准确性请自行核实；政策与价格以官方公告为准。",
                    "snippet": w["snippet"],
                }
            )
        sources = [{k: v for k, v in item.items() if k != "snippet"} for item in evidence_items]

        # Optional weather/climate quick lookup when user asks weather words
        weather_block = ""
        if cities and re.search(r"天气|气候|温度|冷|热|穿衣|带伞", text):
            try:
                from travel_planning.weather.service import build_trip_weather

                w = build_trip_weather(cities[0], None, 3, allow_network=False)
                weather_block = (
                    f"\n\n**{cities[0]}气候与穿衣参考**：{w.get('summary_text', '')}\n"
                    f"- 穿衣建议：{w.get('clothing_overview', '')}\n"
                    f"- 雨具参考：{w.get('umbrella_overview', '')}"
                )
            except Exception:
                weather_block = ""

        # Spot recommendation requests for a specific city
        sights_block = ""
        if cities and re.search(r"景点|哪里好玩|推荐.*(?:玩|去)|好玩的地方", text):
            sights = self.index.top_sights(cities[0], limit=5)
            if sights:
                sights_block = (
                    f"\n\n**{cities[0]}热门游览点位参考**（来自开放 Wikidata 点位库）：\n"
                    + "\n".join(
                        f"- {s['name']}{'（室内）' if s['indoor'] else ''}：建议游览约 {s['visit_minutes']} 分钟"
                        + (f"，门票估算 ¥{s['ticket']:.0f}" if s["ticket"] else "，免费开放参考")
                        for s in sights
                    )
                )

        if not confident and not weather_block and not sights_block and not web_hits:
            msg = "暂时没有在本地资料库里找到高度匹配的规则或攻略说明，我不想凭猜测给你不准确的信息。\n"
            if web_note:
                msg += web_note + "\n"
            msg += "你可以换个关键词再问我（例如“退款多久到账”“酒店几点入住”“成都景点推荐”），或者直接告诉我目的地，我帮你查攻略并做一份具体行程。"
            if get_runtime().llm_ready():
                llm_free = self._call_runtime_llm(
                    "你是旅游客服。用户问了本地知识库未收录的问题，请给出简短、谨慎的通用旅行建议（100字内），"
                    "明确提示具体政策以官方为准，不要编造数字。",
                    text,
                    timeout=40.0,
                )
                if llm_free:
                    msg = llm_free + (("\n\n" + web_note) if web_note else "")
            if hybrid_note:
                msg += hybrid_note
            return Reply(
                text=msg,
                intent="knowledge",
                intent_label=INTENT_LABELS["knowledge"],
                session_id=ctx.session_id,
            )

        # Compose grounded answer (template by default)
        main = confident[0] if confident else None
        body_parts: list[str] = []
        if main:
            if main["kind"] == "faq":
                body_parts.append(main["snippet"])
            else:
                body_parts.append(
                    f"**{main['title']}**\n{main['snippet']}（来源：{main['origin']}）"
                )
        for h in confident[1:2]:
            short = h["snippet"] if len(h["snippet"]) <= 110 else h["snippet"][:108] + "…"
            body_parts.append(f"**公开攻略参考｜{h['title']}**\n{short}")

        web_block = ""
        if web_hits:
            web_lines = "\n".join(f"- **{w['title']}**：{w['snippet']}" for w in web_hits[:2])
            web_block = (
                "\n\n**🌐 联网检索补充**（网页摘要仅供参考，链接见下方来源）：\n" + web_lines
            )

        body = "\n\n".join(body_parts) + weather_block + sights_block + web_block + hybrid_note
        if web_note:
            body += "\n\n" + web_note

        # Optional LLM synthesis over local + live web evidence
        if get_runtime().llm_ready() and evidence_items:
            ev_text = "\n\n".join(
                f"[{i + 1}] 标题：{e['title']} 来源：{e['origin']}\n片段：{e['snippet']}"
                for i, e in enumerate(evidence_items)
            )
            polished = self._call_runtime_llm(
                "你是严谨的旅游客服。只能根据给定资料片段回答，不得编造政策数字与价格。"
                "引用资料处用 [1]、[2] 标注序号（与资料编号对应），回答控制在 200 字以内，语气自然亲切。",
                f"用户问题：{text}\n\n资料片段：\n{ev_text}",
                timeout=45.0,
                on_token=on_token,
            )
            if polished:
                if on_token:
                    polished = polished + weather_block + sights_block
                    if weather_block or sights_block:
                        on_token(weather_block + sights_block)
                    body = polished
                else:
                    body = polished + weather_block + sights_block
            else:
                body += "\n\n（提示：大模型本次未响应或连接失败，已用本地规则整理资料。）"

        return Reply(
            text=body,
            intent="knowledge",
            intent_label=INTENT_LABELS["knowledge"],
            session_id=ctx.session_id,
            sources=sources,
        )

    @staticmethod
    def _call_runtime_llm(
        system: str,
        user: str,
        timeout: float = 45.0,
        on_token: Callable[[str], None] | None = None,
    ) -> str | None:
        cfg = get_runtime().snapshot()
        if on_token is not None:
            parts: list[str] = []
            for piece in chat_completion_stream(
                system,
                user,
                timeout=timeout,
                api_key=cfg.api_key,
                base_url=cfg.base_url,
                model=cfg.model,
            ):
                parts.append(piece)
                on_token(piece)
            joined = "".join(parts).strip()
            if joined:
                return "".join(parts)
            # Stream produced nothing (e.g. endpoint doesn't stream): fall back once
            fallback = chat_completion(
                system,
                user,
                timeout=timeout,
                api_key=cfg.api_key,
                base_url=cfg.base_url,
                model=cfg.model,
            )
            if fallback and on_token is not None:
                on_token(fallback)
            return fallback
        return chat_completion(
            system,
            user,
            timeout=timeout,
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            model=cfg.model,
        )

    # ------------------------------------------------------------------
    # Planning bridge (uses MIT travel_planning)
    # ------------------------------------------------------------------
    def _run_plan(self, ctx: SessionContext, text: str) -> Reply:
        from travel_planning import plan_from_text

        summary, plan = plan_from_text(text, previous_plan=ctx.plan, allow_network=False)
        if plan and plan.get("status") == "ok":
            ctx.plan = plan
            sources = [
                {
                    "title": "城市与景点点位数据",
                    "origin": "Wikidata / TravelPilot 开放数据集",
                    "url": "https://www.wikidata.org/",
                    "license": "CC0 1.0",
                    "license_url": CC0_URL,
                    "note": "景点开放时间与票价为参考估算，请核对景区最新公告。",
                },
                {
                    "title": "2010–2024 历史同期气候均值",
                    "origin": "Meteostat（及 NOAA、DWD 等原始气象提供方）",
                    "url": "https://meteostat.net/",
                    "license": "CC BY 4.0",
                    "license_url": BY_URL,
                    "note": "未指定出行日期或超出预报期时展示历史气候均值，非实时天气预报。",
                },
            ]
            return Reply(
                text=summary,
                intent="plan",
                intent_label=INTENT_LABELS["plan"],
                session_id=ctx.session_id,
                plan=plan,
                sources=sources,
            )

        # Planner is missing required slots (destination / days) -> honest follow-up question
        return Reply(
            text=summary,
            intent="plan",
            intent_label=INTENT_LABELS["plan"],
            session_id=ctx.session_id,
            plan=ctx.plan,
        )

    # ------------------------------------------------------------------
    # Chitchat
    # ------------------------------------------------------------------
    def _run_chitchat(
        self,
        ctx: SessionContext,
        text: str,
        *,
        on_token: Callable[[str], None] | None = None,
    ) -> Reply:
        llm_failed = False
        if get_runtime().llm_ready():
            llm_reply = self._call_runtime_llm(
                "你是 TravelPilot 旅途小助手的在线客服，语气自然、真诚、简短（60字内）。"
                "不要编造订单或退款结果，可自然引导用户说出目的地、预算或订单需求。",
                text,
                timeout=45.0,
                on_token=on_token,
            )
            if llm_reply:
                return Reply(
                    text=llm_reply,
                    intent="chitchat",
                    intent_label=INTENT_LABELS["chitchat"],
                    session_id=ctx.session_id,
                )
            llm_failed = True

        if re.search(r"你是谁|你叫什么|你会什么|你能做什么", text):
            msg = (
                "我是 **TravelPilot 旅途小助手**（重写版原创对话引擎）。我能帮你：\n"
                "1. 解答退改签、酒店入住、发票、儿童票、高反等规则与常识；\n"
                "2. 查订单、办退款、套餐下单闭环、开发票、修改出行人（支持中途打断与恢复）；\n"
                "3. 筛选套餐、生成每日行程看板，并支持设出发日期/天气、雨天换室内、导出 .md 与 .ics 日历；\n"
                "4. 开启大模型后支持自然语言理解兜底与逐字流式回复。"
            )
        elif re.search(r"谢谢|感谢|多谢|辛苦", text):
            msg = "不客气，这都是我应该做的！祝你旅途顺心～如果还想调整行程或查政策，随时叫我。"
        elif re.search(r"再见|拜拜", text):
            msg = "再见！祝你一路顺风、玩得尽兴，回来有问题也欢迎随时找我。"
        elif re.search(
            r"你好|您好|哈喽|嗨|在吗|早上好|中午好|下午好|晚上好|^hi$|^hello$", text, re.I
        ):
            msg = (
                "你好呀！我是旅途小助手，很高兴为你服务。\n"
                "可以直接对我说：\n"
                "• 「退改签手续费怎么算？」\n"
                "• 「帮我查一下订单」（可试 TP2026001）\n"
                "• 「我要退款」（体验多步确认流）\n"
                "• 「我要预订 PKG-1001」（下单→查单闭环）\n"
                "• 「帮我开发票」或「修改出行人」\n"
                "• 「从上海去成都玩3天，2人预算6000元」"
            )
        else:
            msg = (
                "我在呢～你可以问我出行规则或当地攻略，也可以让我帮你查订单、办退款，"
                "或者规划一份具体的旅行行程。"
            )
        if llm_failed:
            msg += "\n\n（提示：大模型未响应或连接失败，已自动用本地规则回复；可点击顶部开关旁的设置检查接口。）"
        return Reply(
            text=msg,
            intent="chitchat",
            intent_label=INTENT_LABELS["chitchat"],
            session_id=ctx.session_id,
        )
