"""Deterministic multi-intent router with an optional LLM tie-breaker.

Returns `(intent, flow)` where intent is one of chitchat / knowledge / task / plan
and `flow` is populated when intent == "task".
"""

from __future__ import annotations

import json
import re
from typing import Any

from travel_assistant.llm import chat_completion
from travel_assistant.models import FLOW_LABELS, INTENT_LABELS

_NEW_ROUTE_PLAN = re.compile(
    r"(?:去|到|前往)\s*[一-鿿]{2,8}\s*(?:玩|旅游|旅行|游玩|度假|逛)|"
    r"[一-鿿]{2,8}\s*(?:到|→|->)\s*[一-鿿]{2,8}|"
    r"(?:帮我|给我|请)?(?:规划|安排|做个|做份|排个|生成).*(?:行程|攻略|路线)|"
    r"(?:玩|旅游)\s*(?:\d+|[一二两三四五六七八九十]+)\s*天"
)

_PLAN_EDIT = re.compile(
    r"预算.*(?:改|调|降|加|减|变)|改成\s*\d|改为\s*\d|调成\s*\d|"
    r"轻松一点|轻松一些|慢一点|紧凑一点|紧凑一些|节奏.*(?:快|慢|轻松|紧凑)|"
    r"增加一天|减少一天|多加一天|少一天|多玩一天|酒店.*(?:换成|升级|改成)|"
    r"换成.*(?:经济型|舒适型|豪华型)"
)

_EXPLICIT_REFUND = re.compile(
    r"我要退款|我要申请退款|申请退款|帮我退款|给我退款|办理退款|退款申请|"
    r"我要退订|帮我退订|给我退订|退掉(?:这个|该)?订单|退掉.{1,10}|办理退订|我要退单"
)

_ORDER_QUERY = re.compile(
    r"查(?:一下|下|询)?(?:我的)?订单|订单(?:查询|状态|进度|详情)|我的订单|看看订单|查订单号|查一下我的单"
)

_ORDER_CREATE = re.compile(
    r"(?:预订|订购|下单|购买).*(?:PKG-\d{4}|这个套餐|该套餐)|"
    r"^(?:我要|帮我)?(?:预订|下单)(?:这个|该)?(?:套餐|产品)?\s*$",
    re.IGNORECASE,
)

_PRODUCT_FLOW = re.compile(
    r"(?:旅游产品|旅游套餐|套餐|跟团游|自由行套餐|周边游套餐|线路产品|有什么线路|推荐.*(?:套餐|线路|产品)|"
    r"报名.*(?:游|团)|想买.*(?:套餐|产品)|有什么.*(?:线路|套餐))"
)

_POLICY_QUESTION = re.compile(
    r"退改|退票|退款.*(?:政策|规则|流程|手续费|多久|条件|标准|怎么|如何|吗)|"
    r"(?:取消|退款).*(?:收多少|扣多少|政策|规则|手续费)|"
    r"政策|规则|发票|开票|入住|退房|几点入住|高反|行李|儿童.*(?:票|收费|证件)|"
    r"忘带身份证|博物馆.*(?:预约|闭馆|开放)|不可抗力|航班取消|身份证.*(?:火车|乘车)|"
    r"姓名.*(?:错|改)|填错|换.*(?:姓名|名字)|改.*(?:姓名|名字).*(?:吗|怎么|可以)"
)

_QUESTION_GUARD = re.compile(r"怎么|如何|吗|政策|规则|流程|材料|需要什么|哪些|能不能|可不可以")

_INVOICE_VERB = re.compile(
    r"(?:帮我|给我|我要|申请|办理).{0,8}(?:开发票|开票|发票)|"
    r"^(?:开发票|开票|申请开票|申请发票|发票申请)(?:\s|[A-Za-z0-9，,。:：]|$)|"
    r"(?:开一张|开个|开张).{0,4}发票|把.{0,8}(?:发票开一下|票开出来)"
)

_TRAVELER_VERB = re.compile(
    r"(?:修改|改一下|更改|更换|变更|改掉|换成|改成).{0,6}(?:出行人|乘车人|入住人|旅客|名字|姓名|证件号)|"
    r"^(?:修改出行人|改出行人|更换出行人|改名字)(?:\s|[A-Za-z0-9，,。:：]|$)|"
    r"我要改.{0,4}(?:名字|姓名|出行人)|帮我改.{0,4}(?:名字|姓名|出行人)"
)

_PLAN_KEYWORDS = re.compile(r"行程|路线|规划|攻略安排|每日安排|时间轴|第\s*\d+\s*天")

_KNOWLEDGE_HINT = re.compile(
    r"攻略|怎么玩|好玩吗|有什么好玩|门票|开放时间|最佳.*(?:季节|月份|时间)|气候|天气|穿衣|"
    r"美食.*(?:推荐|特色|哪里)|交通.*(?:怎么|地铁|公交)|注意事项|避坑"
)

_CHITCHAT = re.compile(
    r"^(?:你好|您好|哈喽|嗨|hi|hello|在吗|在不在|早上好|中午好|下午好|晚上好|谢谢|感谢|多谢|"
    r"辛苦了|你是谁|你叫什么|你会什么|你能做什么|再见|拜拜)[\s~～!！?？。，,.]*$",
    re.IGNORECASE,
)


def detect_task_flow(text: str) -> str | None:
    t = text.strip()
    if _EXPLICIT_REFUND.search(t):
        return "refund_apply"
    if _ORDER_QUERY.search(t):
        return "order_query"
    if _INVOICE_VERB.search(t) and not _QUESTION_GUARD.search(t):
        return "invoice_apply"
    if _TRAVELER_VERB.search(t) and not (_QUESTION_GUARD.search(t) and "TP" not in t.upper()):
        return "change_traveler"
    if _ORDER_CREATE.search(t):
        return "order_create"
    if _PRODUCT_FLOW.search(t) and not _POLICY_QUESTION.search(t):
        return "product_consult"
    # Bare short forms
    if t in ("退款", "我要退款", "退钱", "申请退单"):
        return "refund_apply"
    if t in ("查订单", "我的订单", "订单"):
        return "order_query"
    return None


def classify_intent(text: str, has_plan: bool = False) -> tuple[str, str | None]:
    """Classify user message into (intent, task_flow)."""
    t = text.strip()
    if not t:
        return "chitchat", None

    flow = detect_task_flow(t)
    if flow:
        # If message simultaneously requests a new trip plan, plan dominates;
        # refund/order actions remain unambiguous task intents.
        if _NEW_ROUTE_PLAN.search(t) and flow == "product_consult":
            return "plan", None
        return "task", flow

    if _NEW_ROUTE_PLAN.search(t):
        return "plan", None

    if _POLICY_QUESTION.search(t):
        return "knowledge", None

    if has_plan and _PLAN_EDIT.search(t):
        return "plan", None

    if has_plan and re.search(r"第\s*\d+\s*天", t) and re.search(r"换|锁|去掉|不去|调整", t):
        return "plan", None

    if _CHITCHAT.match(t):
        return "chitchat", None

    if _KNOWLEDGE_HINT.search(t) or _PLAN_KEYWORDS.search(t):
        # "XX三日游攻略" with travel planning words but no clear route -> plan if 规划/行程
        if re.search(r"行程|规划|路线安排", t) and re.search(r"去|到|玩", t):
            return "plan", None
        return "knowledge", None

    # Fallback: interrogative -> knowledge lookup, short casual utterance -> chitchat
    if re.search(r"[吗呢？?]|什么|怎么|如何|哪里|哪个|多少|为什么", t):
        return "knowledge", None
    if len(t) <= 8:
        return "chitchat", None
    return "knowledge", None


def llm_refine_intent(text: str, current_intent: str) -> str:
    """Optional LLM re-check for ambiguous utterances; silently returns rule result on error."""
    raw = chat_completion(
        "你是旅游客服意图分类器。只输出四个英文标签之一：chitchat、knowledge、task、plan。",
        f"用户输入：{text}\n规则初判：{current_intent}\n请只回复一个标签。",
        timeout=8.0,
    )
    if raw:
        label = raw.strip().lower()
        if label in ("chitchat", "knowledge", "task", "plan"):
            return label
    return current_intent


_NLU_SYSTEM = (
    "你是旅游客服语义理解模块。只输出一个合法 JSON 对象，不要输出任何解释或 markdown 代码围栏。"
    "字段：intent（只能是 chitchat/knowledge/task/plan 之一）、"
    "flow（intent 为 task 时只能是 order_query/refund_apply/product_consult/order_create/"
    "invoice_apply/change_traveler 之一，否则为 null）、"
    "slots（对象，可含 order_id、product_id、travelers、target_city、budget，没有则为 {}）。"
    "判定准则：询问政策/规则/能不能办（如“可以开发票吗”“姓名填错能改吗”）是 knowledge；"
    "明确要求办理动作（如“把那笔钱给我退回来吧”“帮我开张发票”“把出行人换成张三”）是 task 并给出对应 flow；"
    "“去某城市玩/安排行程”是 plan；寒暄聊天是 chitchat。订单号形如 TP2026001，套餐号形如 PKG-1001。"
)


def parse_nlu_json(raw: str | None) -> dict[str, Any] | None:
    """Safely extract and validate an NLU JSON object from model output."""
    if not raw:
        return None
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s.strip())
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(s[i : j + 1])
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict):
        return None
    intent = str(obj.get("intent") or "").strip()
    if intent not in INTENT_LABELS:
        return None
    flow = obj.get("flow")
    flow = str(flow).strip() if flow is not None else None
    if flow in ("", "none", "null"):
        flow = None
    if intent != "task":
        flow = None
    elif flow not in FLOW_LABELS:
        return None
    slots_in = obj.get("slots") if isinstance(obj.get("slots"), dict) else {}
    slots: dict[str, Any] = {}
    for k, v in slots_in.items():
        if isinstance(v, (str, int, float)) and str(v).strip():
            slots[str(k)] = v
    return {"intent": intent, "flow": flow, "slots": slots}


def llm_nlu_fallback(
    text: str,
    *,
    has_active_task: bool = False,
    has_plan: bool = False,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Call configured LLM to parse ambiguous/colloquial utterances into intent + flow + slots.

    Only called when runtime LLM switch is enabled and ready. Never raises.
    """
    from travel_assistant.runtime import get_runtime

    rt = get_runtime()
    if not rt.llm_ready():
        return None
    cfg = rt.snapshot()
    user = (
        f"用户消息：{text}\n"
        f"上下文提示：当前是否有进行中任务={has_active_task}，是否已有行程={has_plan}\n"
        "请输出 JSON："
    )
    try:
        raw = chat_completion(
            _NLU_SYSTEM,
            user,
            timeout=timeout,
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            model=cfg.model,
        )
    except Exception:
        return None
    return parse_nlu_json(raw)
