"""Slot-filling business flows for order query, refund requests and product consultation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from travel_assistant.demo_seed import PRODUCTS
from travel_assistant.models import TaskFrame
from travel_assistant.retrieval import get_index
from travel_assistant.storage import Storage, mask_id_number

_ORDER_RE = re.compile(r"(?<![A-Za-z0-9])(?:TP\d{5,}|tp\d{5,})(?![A-Za-z0-9])")
_ORDER_LABEL_RE = re.compile(r"订单号?\s*[是为：:：]?\s*([A-Za-z]{2}\d{5,}|\d{6,12})")
_BUDGET_RE = re.compile(r"(?<![A-Za-z0-9])(\d{3,6})\s*(?:元|块)?\s*(?:以内|以下|左右|预算)?")

PRODUCT_CITIES = sorted({p["city"] for p in PRODUCTS})


@dataclass
class FlowResult:
    reply_text: str
    task: TaskFrame | None = None  # None means flow finished or cancelled
    orders: list[dict[str, Any]] = field(default_factory=list)
    products: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, str]] = field(default_factory=list)


def _product_map() -> dict[str, dict]:
    return {p["product_id"]: p for p in PRODUCTS}


def enrich_order(order: dict[str, Any]) -> dict[str, Any]:
    pmap = _product_map()
    prod = pmap.get(order["product_id"])
    out = dict(order)
    out["product_title"] = prod["title"] if prod else order["product_id"]
    out["days"] = prod["days"] if prod else None
    out["refundable"] = prod["refundable"] if prod else True
    return out


def _extract_order_id(text: str) -> str | None:
    m = _ORDER_RE.search(text)
    if m:
        return m.group(0).upper()
    m2 = _ORDER_LABEL_RE.search(text)
    if m2:
        return m2.group(1).upper()
    return None


def _wants_all(text: str) -> bool:
    return bool(re.search(r"全部|所有|有哪些订单|订单列表|查所有|都列出来", text))


def _is_affirm(text: str) -> bool:
    t = text.strip()
    return bool(
        re.match(r"^(确认|是的|对|好|好的|确定|同意|提交|没问题|可以|yes|ok)", t, re.I)
    ) and not re.search(r"取消|不要|算了|先别", t)


def _is_cancel(text: str) -> bool:
    return bool(re.search(r"取消|算了|不退了|放弃|不办了|先不用", text))


class FlowEngine:
    def __init__(self, storage: Storage) -> None:
        self.storage = storage

    def advance(self, task: TaskFrame | None, flow: str, text: str) -> FlowResult:
        if flow == "order_query":
            return self._order_query(task, text)
        if flow == "refund_apply":
            return self._refund_apply(task, text)
        if flow == "product_consult":
            return self._product_consult(task, text)
        if flow == "order_create":
            return self._order_create(task, text)
        if flow == "invoice_apply":
            return self._invoice_apply(task, text)
        if flow == "change_traveler":
            return self._change_traveler(task, text)
        raise ValueError(f"未知任务流: {flow}")

    def current_prompt(self, task: TaskFrame) -> str:
        """Re-prompt string when a side question was answered mid-task."""
        s = task.slots
        if task.flow == "order_query":
            return "请告诉我订单号（或说「查全部订单」）。"
        if task.flow == "refund_apply":
            if task.awaiting_confirm:
                return "请回复「确认退款」提交申请，或回复「取消」放弃。"
            return "请告诉我需要退款的订单号（如 TP2026001）。"
        if task.flow == "order_create":
            if task.awaiting_confirm:
                return "请回复「确认预订」生成演示订单，或回复「取消」放弃。"
            if not s.get("product_id"):
                return "请告诉我要预订的套餐编号（如 PKG-1001）。"
            return "请告诉我出行人数（例如「2人」），以及可选的出发日期（YYYY-MM-DD）。"
        if task.flow == "invoice_apply":
            if task.awaiting_confirm:
                return "请回复「确认开票」提交申请，或回复「取消」放弃。"
            if not s.get("order_id"):
                return "请告诉我需要开票的订单号（如 TP2026001）。"
            if not s.get("invoice_title"):
                return "请告诉我发票抬头（个人回复「个人」，企业发送公司全称）。"
            return "企业抬头开票请发送纳税人识别号（15–20 位数字或大写字母）。"
        if task.flow == "change_traveler":
            if task.awaiting_confirm:
                return "请回复「确认修改」保存变更，或回复「取消」放弃。"
            if not s.get("order_id"):
                return "请告诉我要修改出行人的订单号（如 TP2026001）。"
            if not s.get("new_name"):
                return "请告诉我新的出行人姓名（如「王小明」）。"
            return "请告诉我新出行人的 18 位身份证号或护照号（界面将脱敏显示）。"
        return "你想了解哪个城市或价位的旅游产品？"

    def _order_query(self, task: TaskFrame | None, text: str) -> FlowResult:
        task = task or TaskFrame(flow="order_query")
        oid = _extract_order_id(text)
        if oid:
            order = self.storage.get_order(oid)
            if not order:
                return FlowResult(
                    reply_text=(
                        f"没有找到订单号 **{oid}** 对应的订单，可能是号码输错了。\n"
                        "你可以再发一次正确订单号，或者说「查全部订单」查看演示订单列表。"
                    ),
                    task=task,
                )
            eo = enrich_order(order)
            extra = ""
            sources = []
            if eo["status"] == "退款审核中":
                extra = "\n该订单退款正在审核中：一般提交后 24 小时内审核，审核通过后 3–7 个工作日原路到账。"
                ref = get_index().faq_by_id("FAQ-001")
                if ref:
                    sources.append(ref)
            inv = self.storage.get_invoice_for_order(eo["order_id"])
            inv_line = (
                f"\n- 发票记录：{inv['status']}（{inv['title']}，申请单号 {inv['invoice_id']}）"
                if inv
                else "\n- 发票状态：暂未开票（需要可对我说「帮我开发票」）"
            )
            traveler_line = f"\n- 出行人：{eo.get('user_name', '')}"
            if eo.get("traveler_id_masked"):
                traveler_line += f"（证件号 {eo['traveler_id_masked']}）"
            text_out = (
                f"已查到订单 **{eo['order_id']}**（{eo['product_title']}）：\n"
                f"- 当前状态：**{eo['status']}**\n"
                f"- 目的地与团期：{eo['city']} · {eo['travel_date']} 出发\n"
                f"- 人数与金额：{eo['travelers']} 人 · 实付 ¥{eo['amount']:,}\n"
                f"{traveler_line}\n"
                f"- 下单时间：{eo['paid_at']}{inv_line}{extra}"
            )
            if eo["status"] == "待出行":
                text_out += "\n如需取消，可以直接对我说「我要退款」办理。"
            return FlowResult(reply_text=text_out, task=None, orders=[eo], sources=sources)

        if _wants_all(text):
            orders = [enrich_order(o) for o in self.storage.list_orders()]
            lines = "\n".join(
                f"- **{o['order_id']}**｜{o['product_title']}｜{o['travel_date']}｜¥{o['amount']:,}｜{o['status']}"
                for o in orders
            )
            return FlowResult(
                reply_text=f"为你找到 {len(orders)} 笔演示订单：\n{lines}\n告诉我订单号即可查看详情或申请退款。",
                task=None,
                orders=orders,
            )

        if re.search(r"不知道|忘了|不记得|没有订单号|查不到", text):
            orders = [enrich_order(o) for o in self.storage.list_orders()]
            return FlowResult(
                reply_text=(
                    "没问题，先把当前演示订单列给你参考：\n"
                    + "\n".join(f"- {o['order_id']}（{o['city']}，{o['status']}）" for o in orders)
                    + "\n直接回复订单号即可查询对应详情。"
                ),
                task=None,
                orders=orders,
            )

        # Repeated query command without new order number: re-ask politely without ending flow
        repeat = bool(re.search(r"查.*订单|订单.*查|查询", text))
        prefix = "好的，" if repeat or not task.context_note else "还是没有识别到订单号，"
        task.context_note = "asked_once"
        if not repeat and prefix != "好的，":
            orders = [enrich_order(o) for o in self.storage.list_orders()]
            return FlowResult(
                reply_text=(
                    "没识别到有效订单号（示例格式 `TP2026001`）。你可以参考下面任意一笔演示订单，或直接复制订单号发给我：\n"
                    + "\n".join(
                        f"- `{o['order_id']}`（{o['city']}，{o['status']}）" for o in orders
                    )
                ),
                task=task,
                orders=orders,
            )
        return FlowResult(
            reply_text=(
                f"{prefix}为你办理**订单查询**。请告诉我订单号：\n"
                "- 演示订单可试 `TP2026001`、`TP2026002`（待出行）、`TP2026004`（特价不可退）\n"
                "- 如果忘记订单号，也可以直接回复「**查全部订单**」"
            ),
            task=task,
        )

    def _refund_apply(self, task: TaskFrame | None, text: str) -> FlowResult:
        task = task or TaskFrame(flow="refund_apply")
        idx = get_index()

        if task.awaiting_confirm:
            if _is_cancel(text):
                return FlowResult(
                    reply_text="已取消本次退款申请，订单状态保持不变。如果之后还想办理，随时告诉我。",
                    task=None,
                )
            new_oid = _extract_order_id(text)
            if new_oid and new_oid != task.slots.get("order_id"):
                task.awaiting_confirm = False
                task.slots["order_id"] = new_oid
                return self._refund_apply(task, new_oid)
            if _is_affirm(text):
                oid = str(task.slots["order_id"])
                try:
                    res = self.storage.apply_refund(oid)
                except ValueError as exc:
                    return FlowResult(reply_text=f"提交未成功：{exc}", task=None)
                eo = enrich_order(res["order"])
                ref = idx.faq_by_id("FAQ-001")
                sources = [ref] if ref else []
                return FlowResult(
                    reply_text=(
                        f"已为你提交订单 **{oid}** 的退款申请（本地演示环境模拟处理）：\n"
                        f"- 退款单号：`{res['refund_id']}`\n"
                        f"- 申请退款金额：¥{res['amount']:,}\n"
                        f"- 当前状态：**{res['status']}**（可在订单查询中看到状态已同步更新）\n"
                        f"- 参考到账时间：预计 **{res['expected_arrival']}** 原路退回"
                    ),
                    task=None,
                    orders=[eo],
                    sources=sources,
                )
            return FlowResult(
                reply_text="为避免误操作，请明确回复「**确认退款**」提交申请，或回复「**取消**」放弃本次退款。",
                task=task,
            )

        oid = _extract_order_id(text) or task.slots.get("order_id")
        if not oid:
            task.slots.pop("order_id", None)
            return FlowResult(
                reply_text=(
                    "办理**退款申请**需要订单号。请告诉我需要退款的订单号（例如 `TP2026001`）。\n"
                    "提示：也可以直接回复「查全部订单」先查看订单列表，当前退款任务会自动暂存。"
                ),
                task=task,
            )

        order = self.storage.get_order(oid)
        if not order:
            return FlowResult(
                reply_text=f"未查到订单 **{oid}**，请核对订单号后再发给我（演示订单如 TP2026001）。",
                task=task,
            )
        if order["status"] in ("已退款", "退款审核中"):
            return FlowResult(
                reply_text=f"订单 **{oid}** 当前已是「{order['status']}」状态，无需重复申请退款。",
                task=None,
                orders=[enrich_order(order)],
            )
        if order["status"] == "已完成":
            return FlowResult(
                reply_text=f"订单 **{oid}** 已完成行程（已完成订单不支持整单退款）。如有行程中未履约问题，请联系人工客服反馈核实。",
                task=None,
                orders=[enrich_order(order)],
            )

        eo = enrich_order(order)
        if not eo["refundable"]:
            ref = idx.faq_by_id("FAQ-003")
            return FlowResult(
                reply_text=(
                    f"抱歉，订单 **{oid}**（{eo['product_title']}）属于标注**不可退**的特价产品，暂不支持自助退款。\n"
                    "如因航班大面积取消、目的地突发灾害等不可抗力无法出行，可保留官方证明材料联系我们协商特殊退改。"
                ),
                task=None,
                orders=[eo],
                sources=[ref] if ref else [],
            )

        task.slots["order_id"] = oid
        task.awaiting_confirm = True
        rule_ref = idx.faq_by_id("FAQ-002")
        return FlowResult(
            reply_text=(
                f"请核对退款申请信息：\n"
                f"- 订单号：**{oid}**\n"
                f"- 产品：{eo['product_title']}\n"
                f"- 出行日期：{eo['travel_date']}（{eo['travelers']} 人）\n"
                f"- 订单实付：¥{eo['amount']:,}\n\n"
                "本次为演示环境，确认后将在本地数据库把订单标记为「退款审核中」。"
                "手续费与最终退款金额按退改规则审核为准（出发前 7 天以上通常可全额退）。\n"
                "请回复「**确认退款**」提交，或回复「**取消**」。"
            ),
            task=task,
            orders=[eo],
            sources=[rule_ref] if rule_ref else [],
        )

    def _product_consult(self, task: TaskFrame | None, text: str) -> FlowResult:
        cities = get_index().extract_cities(text)
        p_city = next((c for c in cities if c in PRODUCT_CITIES), cities[0] if cities else None)
        m_b = _BUDGET_RE.search(text)
        budget = int(m_b.group(1)) if m_b else None
        m_d = re.search(r"(\d+)\s*天", text)
        days = int(m_d.group(1)) if m_d else None

        pool = PRODUCTS
        notes: list[str] = []
        if p_city:
            city_pool = [p for p in pool if p["city"] == p_city]
            if city_pool:
                pool = city_pool
            else:
                notes.append(
                    f"目前演示库暂未上架「{p_city}」的固定套餐，先为你推荐其他热门城市的套餐。"
                )
        if days:
            day_pool = [p for p in pool if p["days"] == days]
            if day_pool:
                pool = day_pool
        if budget:
            budget_pool = [p for p in pool if p["price"] <= budget]
            if budget_pool:
                pool = budget_pool
            else:
                notes.append(
                    f"预算 ¥{budget} 以内暂无完全匹配的套餐，以下按起售价从低到高展示供参考。"
                )
                pool = sorted(pool, key=lambda p: p["price"])

        pool = sorted(pool, key=lambda p: p["price"])[:4]
        summary_bits = [f"共找到 {len(pool)} 款匹配套餐"]
        if p_city and pool and pool[0]["city"] == p_city:
            summary_bits.append(f"目的地：{p_city}")
        if days:
            summary_bits.append(f"天数：{days} 天")
        if budget:
            summary_bits.append(f"预算上限：¥{budget}/人")
        text_out = (
            "已为你筛选旅游产品（"
            + "，".join(summary_bits)
            + "）。价格均为**套餐起售价/人**，详细亮点见下方卡片。\n"
            + "\n".join(
                f"- **{p['title']}**：¥{p['price']}/人，{p['days']} 天，{p['hotel_label']}"
                for p in pool
            )
            + "\n\n看中哪款可以直接对我说「**我要预订 PKG-xxxx**」，或点击产品卡片上的「预订」按钮；"
            "想基于目的地排个性化每日行程则告诉我「从X去Y玩N天，预算Z元」。"
        )
        if notes:
            text_out = "\n".join(notes) + "\n\n" + text_out
        return FlowResult(reply_text=text_out, task=None, products=pool)

    # ------------------------------------------------------------------
    # Order creation, invoice request and traveler change flows
    # ------------------------------------------------------------------
    def _order_create(self, task: TaskFrame | None, text: str) -> FlowResult:
        task = task or TaskFrame(flow="order_create")
        s = task.slots
        m_prod = re.search(r"(?i)PKG-\d{4}", text)
        found_prod = m_prod.group(0).upper() if m_prod else None
        found_trav = _extract_travelers(text)
        found_date = _extract_iso_date(text)

        if task.awaiting_confirm:
            if _is_cancel(text):
                return FlowResult(reply_text="已取消本次套餐预订，没有生成任何订单。", task=None)
            if found_prod:
                s["product_id"] = found_prod
            if found_trav:
                s["travelers"] = found_trav
            if found_date:
                s["travel_date"] = found_date
            if _is_affirm(text):
                try:
                    order = self.storage.create_order(
                        str(s["product_id"]),
                        int(s["travelers"]),
                        s.get("travel_date"),
                    )
                except ValueError as exc:
                    return FlowResult(reply_text=f"预订未成功：{exc}", task=None)
                eo = enrich_order(order)
                refund_note = (
                    "该产品支持按退改规则退款，可直接对我说「我要退款」测试。"
                    if eo["refundable"]
                    else "注意：该套餐为不可退特价产品，请谨慎下单。"
                )
                return FlowResult(
                    reply_text=(
                        f"已完成模拟下单，生成新的演示订单 **{eo['order_id']}**：\n"
                        f"- 产品：{eo['product_title']}\n"
                        f"- 团期与人数：{eo['travel_date']} 出发 · {eo['travelers']} 人\n"
                        f"- 订单金额：¥{eo['amount']:,}（状态：**{eo['status']}**）\n\n"
                        f"{refund_note}\n你可以继续对我说：「查一下订单 {eo['order_id']}」"
                        f"「对订单 {eo['order_id']} 开发票」或「修改订单 {eo['order_id']} 的出行人」。"
                    ),
                    task=None,
                    orders=[eo],
                )
            return FlowResult(
                reply_text="请明确回复「**确认预订**」生成演示订单，或回复「**取消**」。",
                task=task,
            )

        if found_prod:
            s["product_id"] = found_prod
        prod_id = s.get("product_id")
        prod = next((p for p in PRODUCTS if p["product_id"] == prod_id), None)
        if not prod:
            s.pop("product_id", None)
            picks = sorted(PRODUCTS, key=lambda p: p["price"])[:4]
            return FlowResult(
                reply_text=(
                    "办理**套餐预订**请先告诉我要订哪款套餐编号（例如 `PKG-1001`）。\n"
                    "参考编号：\n"
                    + "\n".join(
                        f"- `{p['product_id']}` {p['title']}（¥{p['price']}/人，{p['days']} 天）"
                        for p in picks
                    )
                ),
                task=task,
            )

        if found_trav:
            s["travelers"] = found_trav
        if found_date:
            s["travel_date"] = found_date

        travelers = s.get("travelers")
        if not travelers:
            return FlowResult(
                reply_text=(
                    f"已选中 **{prod['product_id']} · {prod['title']}**（¥{prod['price']}/人，{prod['days']} 天）。\n"
                    "请告诉我**出行人数**（如「2人」），可顺便带上出发日期（如「2027-05-01」，不填则默认 14 天后）。"
                ),
                task=task,
            )

        if "travel_date" not in s:
            s["travel_date"] = (datetime.now() + timedelta(days=14)).strftime("%Y-%m-%d")
        total = int(prod["price"]) * int(travelers)
        task.awaiting_confirm = True
        non_refund = (
            "\n⚠️ 注意：该产品标注为**不可退特价套餐**，下单后将不支持自助退款。"
            if not prod["refundable"]
            else ""
        )
        return FlowResult(
            reply_text=(
                "请核对以下预订信息（本地模拟下单，不产生真实扣款）：\n"
                f"- 套餐：**{prod['title']}**（`{prod['product_id']}`）\n"
                f"- 出发日期：{s['travel_date']} · 出行人数：**{travelers} 人**\n"
                f"- 单价 ¥{prod['price']:,} × {travelers} ＝ 应付 **¥{total:,}**{non_refund}\n\n"
                "请回复「**确认预订**」立即生成订单，或回复「**取消**」。"
            ),
            task=task,
        )

    def _invoice_apply(self, task: TaskFrame | None, text: str) -> FlowResult:
        task = task or TaskFrame(flow="invoice_apply")
        s = task.slots

        if task.awaiting_confirm:
            if _is_cancel(text):
                return FlowResult(reply_text="已取消本次发票申请，未写入任何开票记录。", task=None)
            if _is_affirm(text):
                try:
                    inv = self.storage.apply_invoice(
                        str(s["order_id"]), str(s["invoice_title"]), str(s.get("tax_no") or "")
                    )
                except ValueError as exc:
                    return FlowResult(reply_text=f"提交未成功：{exc}", task=None)
                return FlowResult(
                    reply_text=(
                        f"发票申请已提交（本地演示记录）：\n"
                        f"- 开票申请单号：`{inv['invoice_id']}`\n"
                        f"- 关联订单：**{inv['order_id']}**\n"
                        f"- 发票抬头：{inv['title']}"
                        + (f"（税号 {inv['tax_no']}）" if inv["tax_no"] else "（个人抬头免填税号）")
                        + f"\n- 开票金额：¥{inv['amount']:,}\n- 状态：{inv['status']}\n\n"
                        f"你可以发送「查一下订单 {inv['order_id']}」查看订单下的发票记录。"
                    ),
                    task=None,
                )
            return FlowResult(
                reply_text="为避免开错抬头，请回复「**确认开票**」提交，或回复「**取消**」。",
                task=task,
            )

        oid = _extract_order_id(text) or s.get("order_id")
        if oid and oid != s.get("order_id"):
            s.pop("invoice_title", None)
            s.pop("tax_no", None)
        if oid:
            s["order_id"] = oid

        if not s.get("order_id"):
            return FlowResult(
                reply_text="办理**发票申请**需要关联订单号。请告诉我订单号（如 `TP2026001`，或新下单生成的 TP 订单号）。",
                task=task,
            )
        order = self.storage.get_order(str(s["order_id"]))
        if not order:
            s.pop("order_id", None)
            return FlowResult(
                reply_text=f"没有找到订单 **{oid}**，请核对订单号后重新发送。",
                task=task,
            )
        if order["status"] in ("已退款", "退款审核中"):
            return FlowResult(
                reply_text=f"订单 **{order['order_id']}** 当前为「{order['status']}」，无法开具发票。",
                task=None,
                orders=[enrich_order(order)],
            )
        if self.storage.get_invoice_for_order(order["order_id"]):
            return FlowResult(
                reply_text=f"订单 **{order['order_id']}** 已经提交过发票申请，无需重复开票。",
                task=None,
                orders=[enrich_order(order)],
            )

        if not s.get("invoice_title"):
            title = _extract_invoice_title(text)
            if title:
                s["invoice_title"] = title

        title_val = s.get("invoice_title")
        if not title_val:
            return FlowResult(
                reply_text=(
                    f"已关联订单 **{order['order_id']}**（可开票金额 ¥{order['amount']:,}）。\n"
                    "请告诉我**发票抬头**：个人抬头回复「**个人**」，企业抬头请发送公司全称（如「北京星辰科技有限公司」）。"
                ),
                task=task,
            )

        if title_val != "个人":
            m_tax = re.search(r"(?<![0-9A-Za-z])([0-9A-Za-z]{15,20})(?![0-9A-Za-z])", text)
            if m_tax and "order_id" in s and m_tax.group(1).upper() not in order["order_id"]:
                s["tax_no"] = m_tax.group(1).upper()
            if not s.get("tax_no"):
                return FlowResult(
                    reply_text=f"企业抬头「**{title_val}**」需要填写**纳税人识别号（税号）**，请发送 15–20 位数字或大写字母组合（界面将脱敏显示）。",
                    task=task,
                )

        tax_masked = mask_id_number(str(s["tax_no"])) if s.get("tax_no") else ""
        task.awaiting_confirm = True
        return FlowResult(
            reply_text=(
                "请核对发票信息（演示环境仅生成本地开票记录）：\n"
                f"- 关联订单：**{order['order_id']}**\n"
                f"- 发票抬头：{title_val}\n"
                f"- 税号：{tax_masked or '无需填写（个人抬头）'}\n"
                f"- 开票金额：¥{order['amount']:,}\n\n"
                "请回复「**确认开票**」提交申请，或回复「**取消**」。"
            ),
            task=task,
        )

    def _change_traveler(self, task: TaskFrame | None, text: str) -> FlowResult:
        task = task or TaskFrame(flow="change_traveler")
        s = task.slots

        if task.awaiting_confirm:
            if _is_cancel(text):
                return FlowResult(
                    reply_text="已取消本次出行人修改，原订单信息保持不变。", task=None
                )
            if _is_affirm(text):
                try:
                    updated = self.storage.change_traveler(
                        str(s["order_id"]), str(s["new_name"]), str(s["traveler_id"])
                    )
                except ValueError as exc:
                    return FlowResult(reply_text=f"修改未成功：{exc}", task=None)
                eo = enrich_order(updated)
                return FlowResult(
                    reply_text=(
                        f"已修改订单 **{eo['order_id']}** 的出行人信息（本地演示库已同步更新）：\n"
                        f"- 新出行人：**{eo['user_name']}**\n"
                        f"- 新证件号：{eo['traveler_id_masked']}\n"
                        f"- 团期与人数：{eo['travel_date']} · {eo['travelers']} 人\n\n"
                        f"可发送「查一下订单 {eo['order_id']}」核对最新订单信息。"
                    ),
                    task=None,
                    orders=[eo],
                )
            return FlowResult(
                reply_text="请回复「**确认修改**」保存新的出行人信息，或回复「**取消**」。",
                task=task,
            )

        oid = _extract_order_id(text) or s.get("order_id")
        if oid and oid != s.get("order_id"):
            s.pop("new_name", None)
            s.pop("traveler_id", None)
        if oid:
            s["order_id"] = oid
        if not s.get("order_id"):
            return FlowResult(
                reply_text="办理**修改出行人**请先告诉我订单号（如 `TP2026001`）。",
                task=task,
            )
        order = self.storage.get_order(str(s["order_id"]))
        if not order:
            s.pop("order_id", None)
            return FlowResult(
                reply_text=f"没有找到订单 **{oid}**，请核对后重新发送订单号。",
                task=task,
            )
        if order["status"] != "待出行":
            return FlowResult(
                reply_text=f"订单 **{order['order_id']}** 当前状态为「{order['status']}」，仅「待出行」订单支持自助修改出行人。",
                task=None,
                orders=[enrich_order(order)],
            )

        if not s.get("new_name"):
            name = _extract_person_name(text)
            if name:
                s["new_name"] = name
        if not s.get("new_name"):
            return FlowResult(
                reply_text=(
                    f"订单 **{order['order_id']}**（{order['city']}，原出行人 {order['user_name']}）。\n"
                    "请发送**新出行人姓名**（2–6 个汉字，如「王小明」或「姓名：王小明」）。"
                ),
                task=task,
            )

        m_id = re.search(r"(?<![0-9A-Za-z])(\d{17}[\dXx]|[A-Za-z]\d{7,14})(?![0-9A-Za-z])", text)
        if m_id:
            s["traveler_id"] = m_id.group(1).upper()
        if not s.get("traveler_id"):
            return FlowResult(
                reply_text=f"新出行人已记为 **{s['new_name']}**，请继续发送其**身份证号（18 位）或护照号**（仅本地演示保存，展示时脱敏）。",
                task=task,
            )

        task.awaiting_confirm = True
        return FlowResult(
            reply_text=(
                "请核对出行人变更信息：\n"
                f"- 订单号：**{order['order_id']}**\n"
                f"- 原出行人：{order['user_name']}\n"
                f"- 新出行人：**{s['new_name']}**\n"
                f"- 新证件号：{mask_id_number(s['traveler_id'])}\n\n"
                "请回复「**确认修改**」保存，或回复「**取消**」。"
            ),
            task=task,
        )


_CN_DIGIT = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


def _extract_travelers(text: str) -> int | None:
    m = re.search(r"(\d{1,2})\s*(?:人|位|名)", text)
    if m:
        v = int(m.group(1))
        return v if 1 <= v <= 20 else None
    m2 = re.fullmatch(r"\s*(\d{1,2})\s*", text)
    if m2:
        v = int(m2.group(1))
        return v if 1 <= v <= 20 else None
    for cn, val in _CN_DIGIT.items():
        if re.search(rf"{cn}\s*(?:个人|人|位|名)", text):
            return val
    return None


def _extract_iso_date(text: str) -> str | None:
    m = re.search(r"(20\d{2})[-年](\d{1,2})[-月](\d{1,2})[日号]?", text)
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        return datetime(y, mo, d).strftime("%Y-%m-%d")
    except ValueError:
        return None


def _extract_invoice_title(text: str) -> str | None:
    t = text.strip()
    m = re.search(r"抬头(?:是|为|写)?\s*[:：]?\s*[“\"]?([^”\"\s，,。；;]+)", t)
    if m:
        cand = m.group(1).strip()
    else:
        cand = t.strip("“”\"' ，,。.;；")
        for prefix in ("开个人", "开企业", "开公司"):
            if cand.startswith(prefix):
                cand = cand[len(prefix) :]
    if cand in ("个人", "个人抬头"):
        return "个人"
    if re.fullmatch(r"[一-鿿A-Za-z0-9（）()·]{4,40}(?:公司|中心|工作室|集团|厂|店|院|校|社)", cand):
        return cand
    return None


_NAME_STOP = {"继续", "好的", "确认", "取消", "可以", "是的", "明天", "后天", "一下", "什么"}


def _extract_person_name(text: str) -> str | None:
    m = re.search(r"(?:姓名|名字|出行人)(?:改为|改成|是|写)?\s*[:：]?\s*([一-鿿·]{2,12})", text)
    if m:
        cand = m.group(1)
        if cand not in _NAME_STOP:
            return cand
    m2 = re.search(r"(?:改成|改为|换成)\s*([一-鿿·]{2,4})(?=$|[\s，,。])", text)
    if m2 and m2.group(1) not in _NAME_STOP:
        return m2.group(1)
    bare = text.strip().strip("“”\"'")
    if re.fullmatch(r"[一-鿿]{2,4}", bare) and bare not in _NAME_STOP:
        return bare
    return None
