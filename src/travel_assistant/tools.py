"""Unified tool registry shared by Function Calling and the MCP server.

Design principles:
- Single source of truth: Pydantic input models generate JSON Schema for both
  OpenAI-compatible `tools` payloads and MCP tool descriptors.
- Guardrails: unknown tool names are rejected, arguments are schema-validated,
  and side-effecting (write) tools never run without `confirmed=True`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from travel_assistant.demo_seed import PRODUCTS
from travel_assistant.flows import enrich_order
from travel_assistant.retrieval import KnowledgeIndex, get_index
from travel_assistant.storage import Storage


class PlanTripArgs(BaseModel):
    destination: str = Field(description="旅行目的地城市名，如 成都、杭州、西安")
    origin: str = Field(default="", description="出发城市，未指定时可留空")
    days: int = Field(default=3, ge=1, le=14, description="行程天数（1–14）")
    travelers: int = Field(default=2, ge=1, le=20, description="出行人数")
    budget: float | None = Field(default=None, description="总预算（人民币元），未指定留空")
    interests: list[str] = Field(
        default_factory=list, description="兴趣标签，如 美食、历史文化、自然风光"
    )
    start_date: str | None = Field(default=None, description="出发日期 YYYY-MM-DD，可选")
    pace: str = Field(default="balanced", description="节奏：relaxed / balanced / packed")


class ReplaceSpotArgs(BaseModel):
    spot_name: str = Field(description="当前行程中要替换掉的景点名称")
    day_number: int = Field(
        default=0, ge=0, description="第几天（从 1 开始）；0 表示自动定位该景点所在天"
    )


class RainySwapArgs(BaseModel):
    day_number: int | None = Field(
        default=None, description="只调整某一天（从 1 开始），留空则调整全部天数"
    )


class SetPlanDateArgs(BaseModel):
    start_date: str = Field(description="新的出发日期，格式 YYYY-MM-DD")


class QueryOrderArgs(BaseModel):
    order_id: str = Field(default="", description="订单号（如 TP2026001），留空则列出全部演示订单")


class SearchProductsArgs(BaseModel):
    city: str = Field(default="", description="按城市筛选，如 成都、三亚；留空为全部城市")
    max_price: float | None = Field(default=None, description="单人最高预算（元）")
    keyword: str = Field(default="", description="关键词，匹配套餐名称或亮点")


class ApplyRefundArgs(BaseModel):
    """Business-only schema exposed to the model.

    Confirmation is NOT a model-controllable field: `confirmed` is deliberately omitted
    from all write schemas so a model cannot self-authorize by passing confirmed=true.
    Host code must pass the `confirmed=True` keyword argument to `execute_tool` after
    consuming a verified human confirmation snapshot.
    """

    model_config = ConfigDict(extra="ignore")

    order_id: str = Field(description="需要申请退款的订单号")


class CreateOrderArgs(BaseModel):
    model_config = ConfigDict(extra="ignore")

    product_id: str = Field(description="套餐编号，形如 PKG-1001")
    travelers: int = Field(default=1, ge=1, le=20, description="预订人数")
    travel_date: str | None = Field(default=None, description="出行日期 YYYY-MM-DD，默认 14 天后")


class ApplyInvoiceArgs(BaseModel):
    model_config = ConfigDict(extra="ignore")

    order_id: str = Field(description="关联订单号")
    title: str = Field(description="发票抬头：个人 或 公司全称")
    tax_no: str = Field(default="", description="企业税号（个人抬头可留空）")


class ChangeTravelerArgs(BaseModel):
    model_config = ConfigDict(extra="ignore")

    order_id: str = Field(description="需要修改出行人的订单号")
    new_name: str = Field(description="新出行人姓名")
    traveler_id: str = Field(description="新出行人 18 位身份证号或护照号")


class SearchKnowledgeArgs(BaseModel):
    query: str = Field(description="要检索的政策、攻略或常识关键词")
    limit: int = Field(default=3, ge=1, le=6, description="返回条数上限")


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    is_write: bool = False

    def parameters_schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return schema

    def openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema(),
            },
        }


TOOL_SPECS: dict[str, ToolSpec] = {
    s.name: s
    for s in [
        ToolSpec(
            "plan_trip",
            "根据目的地、天数、预算、兴趣等参数生成确定性每日行程规划。当用户想安排新行程或修改整体预算/天数时调用。",
            PlanTripArgs,
        ),
        ToolSpec(
            "replace_spot",
            "在当前已生成的行程中替换一个指定景点，保持其余未调整点位不变且不超时间窗。",
            ReplaceSpotArgs,
        ),
        ToolSpec(
            "rainy_indoor_swap",
            "把当前行程中的未锁定户外景点替换为同城室内点位（雨天方案）。",
            RainySwapArgs,
        ),
        ToolSpec(
            "set_plan_date",
            "修改当前行程的出发日期并重新排定每日天气与时间轴。",
            SetPlanDateArgs,
        ),
        ToolSpec(
            "query_order",
            "查询本地演示订单的状态、金额、出行人与发票状态（只读，敏感证件号脱敏）。",
            QueryOrderArgs,
        ),
        ToolSpec(
            "search_products",
            "按城市、预算或关键词筛选演示旅游套餐产品。",
            SearchProductsArgs,
        ),
        ToolSpec(
            "search_knowledge",
            "检索本地原创政策 FAQ、维基导游攻略与时令建议（带来源与许可证）。回答政策/规则/攻略问题前优先调用。",
            SearchKnowledgeArgs,
        ),
        ToolSpec(
            "apply_refund",
            "发起指定订单的退款申请流程（本地演示库）。当用户要求退款/退订且已知订单号时立即调用本工具"
            "（本工具只登记待确认申请、不会立即执行退款，宿主护栏自动冻结参数等待用户确认）。"
            "如果用户只是询问退款规则或手续费，改用 search_knowledge。",
            ApplyRefundArgs,
            is_write=True,
        ),
        ToolSpec(
            "create_order",
            "发起预订指定套餐的下单流程（本地演示库）。当用户明确要预订/购买某个套餐"
            "（已知 product_id 与人数）时立即调用（本工具只登记待确认订单，用户确认后才真正下单）。",
            CreateOrderArgs,
            is_write=True,
        ),
        ToolSpec(
            "apply_invoice",
            "发起为指定订单开具发票的申请（个人抬头免填税号，企业抬头必填税号）。"
            "用户要求开票且信息齐全时立即调用（只登记待确认申请，用户确认后执行）。",
            ApplyInvoiceArgs,
            is_write=True,
        ),
        ToolSpec(
            "change_traveler",
            "发起修改「待出行」订单出行人姓名与证件号的申请。"
            "用户提供新姓名与证件号后应立即调用（只登记待确认申请，用户确认后执行）。",
            ChangeTravelerArgs,
            is_write=True,
        ),
    ]
}


def openai_tools_payload() -> list[dict[str, Any]]:
    """Return the OpenAI `tools` array (sorted for deterministic caching)."""
    return [TOOL_SPECS[k].openai_tool() for k in sorted(TOOL_SPECS)]


@dataclass
class ToolContext:
    storage: Storage
    session_id: str
    current_plan: dict | None = None
    allow_network: bool = False
    index: KnowledgeIndex | None = None
    trace_extra: dict[str, Any] = field(default_factory=dict)


def _summary_for_confirmation(name: str, data: dict[str, Any]) -> str:
    if name == "apply_refund":
        return f"为订单 {data['order_id']} 提交退款申请"
    if name == "create_order":
        extra = f"，出行日期 {data['travel_date']}" if data.get("travel_date") else ""
        return f"预订套餐 {data['product_id']}（{data['travelers']} 人{extra}）"
    if name == "apply_invoice":
        return f"为订单 {data['order_id']} 开具发票（抬头：{data['title']}）"
    if name == "change_traveler":
        return f"把订单 {data['order_id']} 的出行人改为 {data['new_name']}"
    return f"执行 {name}"


def execute_tool(
    name: str,
    raw_args: dict[str, Any] | None,
    ctx: ToolContext,
    *,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Validate and execute a registered tool with guardrails.

    Returns a JSON-serializable dict. Write tools return `needs_confirmation=True`
    instead of mutating anything unless the *host* passes `confirmed=True` as a Python
    keyword argument. `confirmed` inside `raw_args` is stripped by the business-only
    Pydantic schema and can never self-authorize a model tool call.
    """
    spec = TOOL_SPECS.get(name)
    if spec is None:
        return {"ok": False, "error": f"未知工具：{name}（不在工具白名单内）"}
    try:
        parsed = spec.args_model.model_validate(raw_args or {})
    except ValidationError as exc:
        msgs = [f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()[:3]]
        return {"ok": False, "error": "参数校验失败：" + "；".join(msgs)}

    data = parsed.model_dump()
    if spec.is_write and not confirmed:
        return {
            "ok": False,
            "needs_confirmation": True,
            "tool": name,
            "summary": _summary_for_confirmation(name, data),
            "confirmed_args": dict(data),
            "message": (
                f"即将{_summary_for_confirmation(name, data)}。"
                "请确认是否执行（回复「确认」执行，回复「取消」放弃）。"
            ),
        }

    index = ctx.index or get_index()
    try:
        if name == "plan_trip":
            from travel_planning import TripRequest, plan_trip

            city = data["destination"].strip()
            if not city:
                return {"ok": False, "error": "destination 不能为空"}
            req = TripRequest(
                target_city=city,
                start_city=(data.get("origin") or "上海").strip(),
                days=data["days"],
                travelers=data["travelers"],
                budget=data.get("budget"),
                interests=data.get("interests") or ["历史文化"],
                start_date=data.get("start_date") or None,
                pace=data.get("pace") or "balanced",
            )
            plan = plan_trip(req, allow_network=ctx.allow_network)
            if plan.get("status") != "ok":
                return {"ok": False, "error": "该目的地暂不支持完整规划或参数不可行"}
            ctx.current_plan = plan
            ctx.trace_extra["plan"] = plan
            summary = (
                f"已生成 {city} {data['days']} 天行程（{data['travelers']} 人），"
                f"预算明细合计约 ¥{(plan.get('budget_detail') or {}).get('total', 0):.0f}。"
            )
            # Send a compact representation to the model to avoid huge contexts
            days_brief = [
                {
                    "day": d["day"],
                    "theme": d.get("theme") or d.get("title") or "",
                    "spots": [i["name"] for i in d.get("items", []) if i.get("type") == "spot"],
                }
                for d in plan.get("days", [])
            ]
            return {"ok": True, "summary": summary, "days": days_brief, "plan_status": "ok"}

        if name == "replace_spot":
            from travel_planning import replace_spot_in_plan

            cur = ctx.current_plan
            if not cur or cur.get("status") != "ok":
                return {
                    "ok": False,
                    "error": "当前还没有可调整的行程，请先调用 plan_trip 生成行程。",
                }
            day_no = data["day_number"] or next(
                (
                    d["day"]
                    for d in cur.get("days", [])
                    for it in d.get("items", [])
                    if it.get("type") == "spot" and it.get("name") == data["spot_name"]
                ),
                1,
            )
            plan = replace_spot_in_plan(
                cur,
                day_no,
                data["spot_name"],
                cur.get("request") or {},
                allow_network=False,
            )
            ctx.current_plan = plan
            ctx.trace_extra["plan"] = plan
            le = plan.get("last_edit") or {}
            return {
                "ok": True,
                "summary": f"已将第 {le.get('day', day_no)} 天「{le.get('from', data['spot_name'])}」替换为「{le.get('to', '')}」。",
            }

        if name == "rainy_indoor_swap":
            from travel_assistant.plan_tools import rainy_indoor_swap

            cur = ctx.current_plan
            if not cur or cur.get("status") != "ok":
                return {"ok": False, "error": "当前还没有行程，请先调用 plan_trip。"}
            plan, swapped = rainy_indoor_swap(cur, data.get("day_number"))
            if swapped:
                ctx.current_plan = plan
                ctx.trace_extra["plan"] = plan
            lines = [f"第 {s['day']} 天：{s['from']} → {s['to']}" for s in swapped]
            return {
                "ok": True,
                "summary": (
                    "雨天换室内完成：" + "；".join(lines)
                    if lines
                    else "没有需要替换的未锁定户外景点（或已全部为室内/锁定）。"
                ),
                "swapped_count": len(swapped),
            }

        if name == "set_plan_date":
            from travel_assistant.plan_tools import set_plan_date, weather_mode_label

            cur = ctx.current_plan
            if not cur or cur.get("status") != "ok":
                return {"ok": False, "error": "当前还没有行程，请先调用 plan_trip。"}
            plan = set_plan_date(cur, data["start_date"], allow_network=ctx.allow_network)
            ctx.current_plan = plan
            ctx.trace_extra["plan"] = plan
            return {
                "ok": True,
                "summary": f"出发日期已改为 {data['start_date']}。{weather_mode_label(plan)}",
            }

        if name == "query_order":
            oid = data["order_id"].strip()
            if oid:
                order = ctx.storage.get_order(oid)
                if not order:
                    return {"ok": False, "error": f"未查到订单 {oid}"}
                inv = ctx.storage.get_invoice_for_order(order["order_id"])
                info = dict(enrich_order(order))
                info["invoice_status"] = inv["status"] if inv else "未开票"
                ctx.trace_extra.setdefault("orders", []).append(info)
                return {
                    "ok": True,
                    "summary": (
                        f"已查到订单 {oid}，当前状态「{info.get('status')}」，"
                        f"金额 ¥{info.get('amount')}。"
                    ),
                    "orders": [info],
                }
            orders = ctx.storage.list_orders()
            ctx.trace_extra["orders"] = orders
            return {
                "ok": True,
                "count": len(orders),
                "summary": f"共查到 {len(orders)} 笔订单。",
                "orders": orders,
            }

        if name == "search_products":
            city = data["city"].strip()
            kw = data["keyword"].strip()
            max_price = data.get("max_price")
            hits = [
                p
                for p in PRODUCTS
                if (not city or p["city"] == city)
                and (max_price is None or p["price"] <= max_price)
                and (not kw or kw in p["title"] or kw in " ".join(p.get("highlights", [])))
            ]
            ctx.trace_extra["products"] = hits
            return {
                "ok": True,
                "count": len(hits),
                "products": [
                    {
                        "product_id": p["product_id"],
                        "title": p["title"],
                        "city": p["city"],
                        "days": p["days"],
                        "price": p["price"],
                        "refundable": p["refundable"],
                        "highlights": p.get("highlights", [])[:3],
                    }
                    for p in hits
                ],
            }

        if name == "search_knowledge":
            cities = index.extract_cities(data["query"])
            hits = index.search(data["query"], limit=data["limit"], city_filter=cities or None)
            sources = [
                {
                    "title": h["title"],
                    "origin": h["origin"],
                    "url": h["url"],
                    "license": h["license"],
                    "license_url": h["license_url"],
                    "note": h["note"],
                }
                for h in hits
            ]
            ctx.trace_extra.setdefault("sources", []).extend(sources)
            return {
                "ok": True,
                "count": len(hits),
                "summary": f"本地知识库检索到 {len(hits)} 条相关资料。",
                "items": [
                    {
                        "title": h["title"],
                        "snippet": h["snippet"][:400],
                        "origin": h["origin"],
                        "license": h["license"],
                    }
                    for h in hits
                ],
            }

        # ---- Side-effecting write tools (only reached with confirmed=True) ----
        if name == "apply_refund":
            oid = data["order_id"].strip().upper()
            order = ctx.storage.get_order(oid)
            if not order:
                return {"ok": False, "error": f"未找到订单 {oid}"}
            if not enrich_order(order).get("refundable"):
                return {"ok": False, "error": "该订单为特价不可退产品，按规则不支持退款"}
            refund = ctx.storage.apply_refund(oid)
            ctx.trace_extra.setdefault("orders", []).append(refund["order"])
            return {
                "ok": True,
                "refund": refund,
                "summary": f"退款申请已提交（{refund['refund_id']}），预计 {refund['expected_arrival']} 到账。",
            }

        if name == "create_order":
            order = ctx.storage.create_order(
                data["product_id"], data["travelers"], data.get("travel_date")
            )
            ctx.trace_extra.setdefault("orders", []).append(order)
            return {
                "ok": True,
                "order_id": order["order_id"],
                "orders": [order],
                "summary": f"已创建演示订单 {order['order_id']}，金额 ¥{order['amount']}，状态：{order['status']}。",
            }

        if name == "apply_invoice":
            inv = ctx.storage.apply_invoice(data["order_id"], data["title"], data["tax_no"])
            return {
                "ok": True,
                "invoice": inv,
                "summary": f"发票申请已受理（{inv['invoice_id']}）。",
            }

        if name == "change_traveler":
            updated = ctx.storage.change_traveler(
                data["order_id"], data["new_name"], data["traveler_id"]
            )
            ctx.trace_extra.setdefault("orders", []).append(updated)
            return {
                "ok": True,
                "order": updated,
                "summary": f"订单 {updated['order_id']} 出行人已更新为 {updated['user_name']}（证件号脱敏展示）。",
            }
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"工具执行异常：{type(exc).__name__}: {exc}"}

    return {"ok": False, "error": f"未实现的工具分支：{name}"}
