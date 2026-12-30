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
    r"[一-鿿]{2,6}\s*(?:→|->)\s*[一-鿿]{2,6}|"
    r"(?:从[一-鿿]{2,4}(?:出发)?)?[一-鿿]{2,4}\s*到\s*[一-鿿]{2,6}(?:玩|旅游|旅行|的行程)|"
    r"(?:帮我|给我|请|求)?(?:规划|安排|做个|做份|做一份|排个|排一份|生成|求一份|来一份)"
    r".{0,20}(?:行程|攻略|路线|之旅|[一二两三四五六七八九十\d]+日游)|"
    r"(?:玩|旅游)\s*(?:\d+|[一二两三四五六七八九十]+)\s*天|"
    r"[一二两三四五六七八九十\d]+日游.{0,8}行程|行程.{0,6}(?:怎么安排|如何安排|怎么排)|"
    r"[一二两三四五六七八九十\d]+日游.{0,6}(?:怎么安排|如何安排|怎么玩)|"
    r"[一-鿿]{2,6}(?:\d+|[一二两三四五六七八九十]+)\s*天(?:怎么玩|怎么安排|如何安排)"
)

_PLAN_EDIT = re.compile(
    r"预算.*(?:改|调|降|加|减|变)|改成\s*\d|改为\s*\d|调成\s*\d|"
    r"轻松一点|轻松一些|轻松点|慢一点|紧凑一点|紧凑一些|节奏.*(?:快|慢|轻松|紧凑)|"
    r"太赶|太满|精简|放慢|重新排|重排|重新规划|重新安排|再加|加一个|加个|增加.*景点|"
    r"增加一天|减少一天|多加一天|少一天|多玩一天|酒店.*(?:换成|升级|改成)|"
    r"换成.*(?:经济型|舒适型|豪华型)|不想去.*(?:换|了)"
)

_EXPLICIT_REFUND = re.compile(
    r"我要退款|我要申请退款|申请退款|帮我退款|给我退款|办理退款|退款申请|"
    r"我要退订|帮我退订|给我退订|退掉(?:这个|该)?订单|退掉.{1,10}|办理退订|我要退单|"
    r"帮我退票|我要退票|办理退票|给我退票|办退单|给我退单|帮我退单"
)

_ORDER_QUERY = re.compile(
    r"查(?:一下|下|询)?(?:我的)?订单|订单(?:查询|状态|进度|详情|列表)|我的订单|看看订单|查订单号|"
    r"查一下我的单|(?:看看|看一下|看下|列出|列出来).*(?:订单|我订的)|我(?:订|买)了哪些|"
    r"名下有哪.*订单|全部订单|所有订单|哪几笔订单|订单.*(?:进行|哪一步)"
)

_ORDER_CREATE = re.compile(
    r"(?:预订|预定|订购|下单|购买|买|订).{0,16}(?:PKG-\d{4}|套餐|线路产品)|"
    r"^(?:我要|帮我)?(?:预订|预定|下单)(?:这个|该)?(?:套餐|产品)?\s*$",
    re.IGNORECASE,
)

_PRODUCT_FLOW = re.compile(
    r"(?:旅游产品|旅游套餐|跟团游|自由行套餐|周边游套餐|线路产品|有什么线路|有什么产品|"
    r"有哪些.*(?:产品|线路|套餐|团)|有什么.*(?:产品|线路|套餐)|推荐.*(?:套餐|线路|产品|团)|"
    r"报名.*(?:游|团)|跟团(?:产品|游)|适合.*(?:跟团|套餐)|套餐.*(?:推荐|报价))"
)

_POLICY_QUESTION = re.compile(
    r"退改|退票.*(?:政策|规则|手续费|怎么)|"
    r"(?:退款|退费).*(?:政策|规则|流程|手续费|多久|几天|条件|标准|怎么|如何|吗|多少|审核|到账|违约)|"
    r"(?:取消|退款).*(?:收多少|扣多少|政策|规则|手续费|违约金)|"
    r"政策|规则|手续费|违约金|入住|退房|高反|高原反应|"
    r"行李.*(?:带|清单|哪些)|儿童.*(?:票|收费|证件|户口本)|"
    r"(?:忘带|没带)身份证|博物馆.*(?:预约|闭馆|开放|开门|门票)|不可抗力|航班取消|"
    r"身份证.*(?:火车|乘车|坐高铁)|"
    r"(?:发票|开票).*(?:吗|怎么|如何|内容|抬头|重开|换|什么)|怎么.*(?:开发票|开票)|可以开发票|"
    r"(?:姓名|名字|预订人|信息).*(?:填错|写错)|改.*(?:姓名|名字|出行人).*(?:吗|怎么|可以|能)|"
    r"需要.*(?:提前几天|身份证原件|户口本|什么材料)|预订.*需要|订单状态有哪些|"
    r"(?:包含|有哪些).*费用|费用.*包含|强制购物|隐形消费"
)

_POLICY_OVERRIDE = re.compile(r"直接.*(?:帮我|给我)|别跟我说规则|不要讲规则")

_QUESTION_GUARD = re.compile(r"怎么|如何|吗|政策|规则|流程|材料|需要什么|哪些|能不能|可不可以")

_INVOICE_VERB = re.compile(
    r"(?:帮我|给我|我要|申请|办理|麻烦).{0,12}(?:开发票|开票|发票|开.{0,4}票)|"
    r"^(?:开发票|开票|申请开票|申请发票|发票申请)(?:\s|[A-Za-z0-9，,。:：]|$)|"
    r"(?:开一张|开个|开张).{0,4}发票|把.{0,10}(?:发票开|票开)"
)

_TRAVELER_VERB = re.compile(
    r"(?:修改|改一下|更改|更换|变更|改掉|换成|改成|改).{0,8}"
    r"(?:出行人|乘车人|入住人|旅客|乘客|名单|名字|姓名|证件号)|"
    r"(?:出行人|名字|姓名|旅客|乘客|名单)(?:信息)?(?:改成|换成|修改为|更换为)|"
    r"^(?:修改出行人|改出行人|更换出行人|改名字)(?:\s|[A-Za-z0-9，,。:：]|$)|"
    r"我要改.{0,4}(?:名字|姓名|出行人)|帮我改.{0,4}(?:名字|姓名|出行人)"
)

_PLAN_KEYWORDS = re.compile(
    r"行程|路线|规划|攻略安排|每日安排|时间轴|第\s*[0-9一二两三四五六七八九十]+\s*天"
)

_KNOWLEDGE_QUESTION = re.compile(
    r"怎么预防|如何预防|怎么避开|怎么错峰|注意什么|注意事项|"
    r"有什么.*(?:好玩|必看|推荐|特色|小吃|避坑|景点)|有哪些.*(?:景点|小吃|美食|避坑|经验)|"
    r"冷不冷|穿什么|带什么衣服|好玩吗|值得去吗"
)

_KNOWLEDGE_HINT = re.compile(
    r"攻略|怎么玩|好玩吗|有什么好玩|门票|开放时间|最佳.*(?:季节|月份|时间)|气候|天气|穿衣|"
    r"美食.*(?:推荐|特色|哪里)|交通.*(?:怎么|地铁|公交)|注意事项|避坑|必看景点"
)

_CHITCHAT = re.compile(
    r"^(?:"
    r"(?:你好|您好|哈喽(?:呀)?|嗨|hi|hello|在吗|在不在|早上好|中午好|下午好|晚上好|晚安|谢谢|感谢|多谢|"
    r"辛苦了|你是谁|你叫什么(?:名字)?|你会(?:做)?什么|你能做什么|再见|拜拜)(?:呀|呢|啊|嘛)?|"
    r"今天天气真不错.*|(?:你)?太棒了.*|晚安.*"
    r")[\s~～!！?？。，,.]*$",
    re.IGNORECASE,
)


def _is_policy_question(t: str) -> bool:
    return bool(_POLICY_QUESTION.search(t)) and not _POLICY_OVERRIDE.search(t)


def detect_task_flow(text: str) -> str | None:
    t = text.strip()
    if _is_policy_question(t):
        return None
    clean = re.sub(r"\s+", "", re.sub(r"TP\d{5,8}", "订单", t, flags=re.I))
    if _EXPLICIT_REFUND.search(clean):
        return "refund_apply"
    if (_INVOICE_VERB.search(clean) or _INVOICE_VERB.search(t)) and not _QUESTION_GUARD.search(
        clean
    ):
        return "invoice_apply"
    if _TRAVELER_VERB.search(clean) and not (_QUESTION_GUARD.search(clean) and "订单" not in clean):
        return "change_traveler"
    if _ORDER_QUERY.search(clean) or (
        re.search(r"TP\d{5,8}", t, re.I) and re.search(r"状态|进度|进行|哪一步|查到哪", t)
    ):
        return "order_query"
    if _ORDER_CREATE.search(t) and not re.search(r"哪个|哪种|怎么|吗", t):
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

    if _POLICY_QUESTION.search(t):
        return "knowledge", None

    if _KNOWLEDGE_QUESTION.search(t):
        return "knowledge", None

    if _NEW_ROUTE_PLAN.search(t):
        return "plan", None

    if has_plan and _PLAN_EDIT.search(t):
        return "plan", None

    if (
        has_plan
        and re.search(r"第\s*[0-9一二两三四五六七八九十]+\s*天", t)
        and re.search(r"换|锁|去掉|不去|调整|精简", t)
    ):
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
