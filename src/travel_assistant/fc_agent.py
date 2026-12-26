"""Native Function Calling agent loop with host-side guardrails.

Key safety properties (independent of model obedience):
1. The model can *request* tools, but write tools are intercepted by `execute_tool`
   and never mutate data until the human replies with an explicit confirmation.
2. Confirming a pending write executes the frozen argument snapshot locally without
   relying on the model to reproduce the exact arguments a second time.
3. Tool loop rounds are capped; invalid JSON args, unknown tools and model/endpoint
   errors never crash the session (and fall back to the deterministic state machine
   when the first model call fails).
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from typing import Any

from travel_assistant.flows import _is_affirm, _is_cancel
from travel_assistant.llm import chat_completion_messages_stream, chat_completion_tools
from travel_assistant.models import INTENT_LABELS, Reply, SessionContext
from travel_assistant.runtime import get_runtime
from travel_assistant.tools import ToolContext, execute_tool, openai_tools_payload
from travel_assistant.tracer import TurnTrace

MAX_TOOL_ROUNDS = 4

_SYSTEM_PROMPT = """你是 TravelPilot 旅游智能体（Agent），可以通过工具完成行程规划、行程调整、知识检索与订单/售后业务办理。

工作准则：
1. 回答政策、退款规则、发票、出行常识或当地攻略类问题前，优先调用 `search_knowledge` 获取有来源的资料，不要凭记忆编造政策数字；回答中引用资料时用 [1]、[2] 标注来源序号。
2. 用户要求规划行程时调用 `plan_trip`（目的地、天数从用户话里提取；未给出的预算/出发地不必反复追问，可用默认值）。
3. 调整已有行程（换景点、雨天换室内、改出发日期）时直接调用对应工具；查订单调 `query_order`，查套餐调 `search_products`。
4. 写操作工具（退款、下单、开票、改出行人）会被宿主系统的安全护栏拦截并要求用户二次确认。收到 `needs_confirmation` 结果时，不要重复调用，直接用一句话告诉用户“请回复「确认」执行或「取消」放弃”。
5. 工具返回 `error` 时，如实向用户解释原因并给出可行建议（例如换订单号、检查不可退规则），不要假装操作成功。
6. 回答自然简洁（200 字以内），不要向用户暴露原始 JSON 字段名。"""


def _dedup(items: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    seen: set[Any] = set()
    out: list[dict[str, Any]] = []
    for it in reversed(items):
        k = it.get(key)
        if k and k not in seen:
            seen.add(k)
            out.insert(0, it)
    return out


def _fallback_text_from_extra(extra: dict[str, Any], tool_summaries: list[str]) -> str:
    if tool_summaries:
        return "\n".join(f"- {s}" for s in dict.fromkeys(tool_summaries))
    if extra.get("orders"):
        o = extra["orders"][-1]
        return f"订单 {o['order_id']}：{o.get('status', '')}，金额 ¥{o.get('amount', 0)}。"
    if extra.get("products"):
        ps = "、".join(
            f"{p['product_id']}（{p['title']}，¥{p['price']}）" for p in extra["products"][:3]
        )
        return f"为你找到以下套餐：{ps}。"
    if extra.get("sources"):
        s = extra["sources"][0]
        return f"为你查到相关资料：{s['title']}（详情见下方来源卡片）。"
    return "已为你处理完成，如有需要可以继续告诉我。"


def handle_pending_action(
    ctx: SessionContext,
    text: str,
    tctx: ToolContext,
    trace: TurnTrace,
) -> Reply | None:
    """Deterministically confirm or cancel a frozen write-tool request."""
    pending = ctx.pending_action
    if not pending:
        return None
    clean = text.strip()
    if _is_cancel(clean):
        consumed = tctx.storage.consume_pending_action(ctx.session_id, pending.get("action_id"))
        ctx.pending_action = None
        if consumed is None:
            trace.add(
                "guardrail",
                "重复取消已幂等忽略：该待确认写操作此前已被消费",
                status="ok",
            )
            return Reply(
                text="这笔写操作此前已经处理或取消过了，本次未做任何数据修改。",
                intent="task",
                intent_label=INTENT_LABELS["task"],
                session_id=ctx.session_id,
                task_label="重复操作已忽略",
                execution_mode="function_calling",
            )
        trace.add("guardrail", f"用户取消待确认写操作：{consumed['summary']}")
        return Reply(
            text=f"已取消待执行的「{consumed['summary']}」，未做任何数据修改。",
            intent="task",
            intent_label=INTENT_LABELS["task"],
            session_id=ctx.session_id,
            task_label="写操作已取消",
            execution_mode="function_calling",
        )
    if not _is_affirm(clean):
        return None

    consumed = tctx.storage.consume_pending_action(ctx.session_id, pending.get("action_id"))
    ctx.pending_action = None
    if consumed is None:
        trace.add(
            "guardrail",
            "重复确认已幂等拦截：该待确认写操作此前已被消费，未重复执行写工具",
            status="ok",
        )
        return Reply(
            text="这笔写操作此前已经确认或取消过了，为避免重复办理，本次没有再次执行。你可以先对我说「查订单」核实最新状态。",
            intent="task",
            intent_label=INTENT_LABELS["task"],
            session_id=ctx.session_id,
            task_label="重复确认已忽略",
            execution_mode="function_calling",
        )
    tool_name = consumed.get("tool") or ""
    args = dict(consumed.get("args") or {})
    t0 = time.perf_counter()
    res = execute_tool(tool_name, args, tctx, confirmed=True)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    ok = bool(res.get("ok"))
    trace.add(
        "tool_confirmed",
        f"用户确认后确定性执行写工具 {tool_name}（参数快照已冻结）",
        tool=tool_name,
        args=args,
        latency_ms=ms,
        status="ok" if ok else "error",
    )
    extra = tctx.trace_extra
    text_out = res.get("summary") or res.get("error") or "操作已处理。"
    return Reply(
        text=text_out
        + "\n\n（本操作已在本地演示数据库中真实执行；可继续对我说查单或办理其他业务。）",
        intent="task",
        intent_label=INTENT_LABELS["task"],
        session_id=ctx.session_id,
        task_label="业务办理完成" if ok else "办理未通过",
        orders=_dedup(extra.get("orders", []), "order_id")[:4],
        execution_mode="function_calling",
    )


def run_function_calling_turn(
    engine: Any,
    ctx: SessionContext,
    text: str,
    *,
    trace: TurnTrace,
    on_token: Callable[[str], None] | None = None,
) -> Reply | None:
    """Run one Function Calling turn; return None to fall back to the state machine."""
    cfg = get_runtime().snapshot()
    tctx = ToolContext(
        storage=engine.storage,
        session_id=ctx.session_id,
        current_plan=ctx.plan,
        allow_network=cfg.search_enabled,
        index=engine.index,
    )
    trace.mode = "function_calling"
    trace.model = cfg.model

    # 1) Deterministic confirmation of a previously frozen write action
    pending_reply = handle_pending_action(ctx, text, tctx, trace)
    if pending_reply is not None:
        ctx.plan = tctx.current_plan
        pending_reply.trace = trace.to_dict()
        return pending_reply

    trace.add(
        "mode",
        "Function Calling 模式：将 11 个工具的 JSON Schema 交给模型自主选择（写操作受宿主二次确认护栏约束）",
    )

    sys_content = _SYSTEM_PROMPT
    if ctx.plan and ctx.plan.get("status") == "ok":
        req = ctx.plan.get("request") or {}
        sys_content += (
            f"\n\n当前行程上下文：目的地 {req.get('target_city', '')}，"
            f"{req.get('days', '')} 天，出发日期 {req.get('start_date') or '待定'}。"
        )
    if ctx.pending_action:
        sys_content += f"\n（注意：用户还有一项未确认的写操作「{ctx.pending_action['summary']}」，不要替用户做决定。）"

    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_content}]
    for h in ctx.history[:-1][-6:]:
        if h.get("role") in ("user", "assistant") and h.get("text"):
            messages.append({"role": h["role"], "content": str(h["text"])[:500]})
    messages.append({"role": "user", "content": text})

    tools = openai_tools_payload()
    tool_summaries: list[str] = []
    extra = tctx.trace_extra

    def build_reply(body_text: str) -> Reply:
        sources = _dedup(extra.get("sources", []), "title")
        intent = "knowledge"
        if extra.get("plan"):
            intent = "plan"
        elif extra.get("orders") or extra.get("products") or tool_summaries:
            intent = "task"
        return Reply(
            text=body_text.strip() or _fallback_text_from_extra(extra, tool_summaries),
            intent=intent,
            intent_label=INTENT_LABELS.get(intent, "助手回复"),
            session_id=ctx.session_id,
            task_label="Function Calling 工具调用" if intent == "task" and tool_summaries else None,
            sources=sources[:4],
            products=extra.get("products", [])[:4],
            orders=_dedup(extra.get("orders", []), "order_id")[:4],
            plan=ctx.plan if intent == "plan" else None,
            execution_mode="function_calling",
            trace=trace.to_dict(),
        )

    for round_idx in range(MAX_TOOL_ROUNDS):
        t0 = time.perf_counter()
        resp = chat_completion_tools(
            messages,
            tools,
            timeout=45.0,
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            model=cfg.model,
        )
        ms = round((time.perf_counter() - t0) * 1000, 1)
        if resp is None:
            if round_idx == 0:
                trace.add(
                    "fallback",
                    f"第 {round_idx + 1} 轮 Function Calling 请求无响应或接口不支持 tools 参数，回退状态机模式",
                    latency_ms=ms,
                )
                return None
            # Mid-loop failure after tools already ran: keep the collected tool outputs
            # and summarize them instead of restarting in the state machine.
            trace.add(
                "fallback",
                f"第 {round_idx + 1} 轮 FC 请求失败，保留已获取的工具结果进行收尾总结（不重复执行工具）",
                latency_ms=ms,
            )
            final_messages = messages + [
                {
                    "role": "system",
                    "content": (
                        "后续模型调用暂时不可用。请仅根据以上已经返回的工具结果直接总结回答用户，"
                        "不要再请求调用工具；未完成的步骤如实说明。"
                    ),
                }
            ]
            parts: list[str] = []
            for piece in chat_completion_messages_stream(
                final_messages,
                timeout=45.0,
                api_key=cfg.api_key,
                base_url=cfg.base_url,
                model=cfg.model,
            ):
                parts.append(piece)
                if on_token is not None:
                    on_token(piece)
            ctx.plan = tctx.current_plan
            summary_text = "".join(parts).strip() or _fallback_text_from_extra(
                extra, tool_summaries
            )
            return build_reply(summary_text)

        calls = resp["tool_calls"]
        if not calls:
            content = (resp.get("content") or "").strip()
            trace.add(
                "reply", f"模型生成最终回复（第 {round_idx + 1} 轮无工具调用）", latency_ms=ms
            )
            if content and on_token is not None:
                on_token(content)
            ctx.plan = tctx.current_plan
            return build_reply(content)

        trace.add(
            "plan_tools", f"模型请求调用 {len(calls)} 个工具：{', '.join(c['name'] for c in calls)}"
        )
        messages.append(
            {
                "role": "assistant",
                "content": resp["content"] or None,
                "tool_calls": [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": c["raw_arguments"]},
                    }
                    for c in calls
                ],
            }
        )

        for c in calls:
            name, args = c["name"], c["arguments"]
            t_tool = time.perf_counter()
            result = execute_tool(name, args, tctx)
            tool_ms = round((time.perf_counter() - t_tool) * 1000, 1)
            if result.get("needs_confirmation"):
                ctx.pending_action = {
                    "action_id": uuid.uuid4().hex,
                    "tool": name,
                    "args": result["confirmed_args"],
                    "summary": result["summary"],
                }
                trace.add(
                    "guardrail",
                    f"写工具 {name} 被安全护栏拦截：已冻结参数快照并等待用户二次确认",
                    tool=name,
                    args=args,
                    latency_ms=tool_ms,
                    status="need_confirmation",
                )
                ctx.plan = tctx.current_plan
                msg = result["message"]
                return build_reply(msg)
            ok = bool(result.get("ok"))
            status = "ok" if ok else "error"
            fallback_summary = (
                f"返回 {result['count']} 条记录"
                if result.get("count") is not None
                else "工具执行完成"
            )
            trace.add(
                "tool_call",
                f"执行工具 {name}：{result.get('summary') or result.get('error') or fallback_summary}",
                tool=name,
                args=args,
                latency_ms=tool_ms,
                status=status,
            )
            if result.get("summary"):
                tool_summaries.append(result["summary"])
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": c["id"],
                    "content": json.dumps(result, ensure_ascii=False, default=str)[:4000],
                }
            )

    # Exceeded max tool rounds -> one final summary without tools
    trace.add(
        "guardrail", f"达到最大工具调用轮数上限 {MAX_TOOL_ROUNDS}，禁止继续调用工具并强制总结"
    )
    final_messages = messages + [
        {
            "role": "system",
            "content": "已达到工具调用次数上限，请根据以上工具返回结果直接总结回答用户，不要再请求工具。",
        }
    ]
    parts: list[str] = []
    for piece in chat_completion_messages_stream(
        final_messages,
        timeout=45.0,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        model=cfg.model,
    ):
        parts.append(piece)
        if on_token is not None:
            on_token(piece)
    ctx.plan = tctx.current_plan
    return build_reply("".join(parts).strip())
