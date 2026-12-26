"""MCP Server exposing TravelPilot tools via the Model Context Protocol (stdio / HTTP).

Compatible with the official `mcp` Python SDK v2 (`mcp.server.mcpserver.MCPServer`).
Run locally:
    python -m travel_assistant.mcp_server                 # stdio (for Claude Desktop / Cursor)
    python -m travel_assistant.mcp_server --http --port 18084   # Streamable HTTP

State is isolated per MCP server process in its own local SQLite database
(default `mcp_local.db`, gitignored, or `ASSISTANT_MCP_DB` env override). All data is
simulated demo data; write tools require `confirmed=True`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

_INSTRUCTIONS = (
    "TravelPilot 旅游智能体工具集：提供确定性行程规划、行程调整（单点替换/雨天换室内/改出发日期）、"
    "本地政策与攻略检索（带来源许可证）、套餐筛选与订单/售后模拟办理。"
    "所有业务数据均为本地演示数据。写操作工具（退款/下单/开票/改出行人）首次不带 confirmed 调用"
    "会返回确认提示，必须向用户确认后再带 confirmed=true 调用才会真正执行。"
)


def _make_ctx(db_path: str | None = None):
    from travel_assistant.storage import Storage
    from travel_assistant.tools import ToolContext

    path = db_path or os.environ.get("ASSISTANT_MCP_DB") or str(ROOT / "mcp_local.db")
    storage = Storage(path)
    # Per-process cache of current plan for itinerary adjustment tools
    return storage, ToolContext(storage=storage, session_id="mcp_default")


def create_mcp_server(db_path: str | None = None) -> Any:
    """Build and return a configured MCPServer instance (requires `mcp` package)."""
    from mcp.server.mcpserver import MCPServer

    server: MCPServer = MCPServer(
        name="travelpilot-agent",
        description="TravelPilot 开源行程规划与旅游业务工具集（MIT）",
        instructions=_INSTRUCTIONS,
    )
    storage, base_ctx = _make_ctx(db_path)

    from travel_assistant.tools import TOOL_SPECS, execute_tool

    def run_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
        # Keep itinerary continuity across calls within this MCP server process.
        # `confirmed` is accepted only as an MCP host parameter (not in model FC schemas)
        # and defaults to isolated demo DB `mcp_local.db`.
        ctx = base_ctx
        ctx.storage = storage
        host_confirmed = bool(args.get("confirmed")) if TOOL_SPECS[name].is_write else False
        res = execute_tool(name, args, ctx, confirmed=host_confirmed)
        if ctx.trace_extra.get("plan") is not None:
            base_ctx.current_plan = ctx.trace_extra["plan"]
        return res

    @server.tool(
        description="根据目的地、天数、预算、兴趣等生成确定性每日行程规划，支持公交与天气参考。"
    )
    def plan_trip(
        destination: str,
        origin: str = "",
        days: int = 3,
        travelers: int = 2,
        budget: float | None = None,
        interests: list[str] | None = None,
        start_date: str | None = None,
        pace: str = "balanced",
    ) -> dict[str, Any]:
        return run_tool(
            "plan_trip",
            {
                "destination": destination,
                "origin": origin,
                "days": days,
                "travelers": travelers,
                "budget": budget,
                "interests": interests or [],
                "start_date": start_date,
                "pace": pace,
            },
        )

    @server.tool(description="在当前行程中替换指定景点，保持其余点位不动且不超时间窗。")
    def replace_spot(spot_name: str, day_number: int = 0) -> dict[str, Any]:
        return run_tool("replace_spot", {"spot_name": spot_name, "day_number": day_number})

    @server.tool(description="把当前行程中未锁定的户外景点替换为同城室内点位（雨天方案）。")
    def rainy_indoor_swap(day_number: int | None = None) -> dict[str, Any]:
        return run_tool("rainy_indoor_swap", {"day_number": day_number})

    @server.tool(description="修改当前行程的出发日期（YYYY-MM-DD）并重算天气与时间轴。")
    def set_plan_date(start_date: str) -> dict[str, Any]:
        return run_tool("set_plan_date", {"start_date": start_date})

    @server.tool(
        description="查询本地演示订单（只读，证件号脱敏）；order_id 留空返回全部演示订单。"
    )
    def query_order(order_id: str = "") -> dict[str, Any]:
        return run_tool("query_order", {"order_id": order_id})

    @server.tool(description="按城市、最高单人预算或关键词筛选旅游套餐。")
    def search_products(
        city: str = "", max_price: float | None = None, keyword: str = ""
    ) -> dict[str, Any]:
        return run_tool(
            "search_products", {"city": city, "max_price": max_price, "keyword": keyword}
        )

    @server.tool(
        description="检索旅游政策 FAQ、维基导游攻略与时令建议，返回正文摘要、来源与许可证。"
    )
    def search_knowledge(query: str, limit: int = 3) -> dict[str, Any]:
        return run_tool("search_knowledge", {"query": query, "limit": limit})

    @server.tool(
        description="【写操作·需确认】为订单提交模拟退款申请；首次 confirmed=false 只返回确认提示。"
    )
    def apply_refund(order_id: str, confirmed: bool = False) -> dict[str, Any]:
        return run_tool("apply_refund", {"order_id": order_id, "confirmed": confirmed})

    @server.tool(
        description="【写操作·需确认】预订套餐生成模拟订单；首次 confirmed=false 只返回确认提示。"
    )
    def create_order(
        product_id: str, travelers: int = 1, travel_date: str | None = None, confirmed: bool = False
    ) -> dict[str, Any]:
        return run_tool(
            "create_order",
            {
                "product_id": product_id,
                "travelers": travelers,
                "travel_date": travel_date,
                "confirmed": confirmed,
            },
        )

    @server.tool(description="【写操作·需确认】为订单提交发票申请（个人免填税号）；需用户确认。")
    def apply_invoice(
        order_id: str, title: str, tax_no: str = "", confirmed: bool = False
    ) -> dict[str, Any]:
        return run_tool(
            "apply_invoice",
            {
                "order_id": order_id,
                "title": title,
                "tax_no": tax_no,
                "confirmed": confirmed,
            },
        )

    @server.tool(description="【写操作·需确认】修改「待出行」订单出行人姓名与证件号；需用户确认。")
    def change_traveler(
        order_id: str, new_name: str, traveler_id: str, confirmed: bool = False
    ) -> dict[str, Any]:
        return run_tool(
            "change_traveler",
            {
                "order_id": order_id,
                "new_name": new_name,
                "traveler_id": traveler_id,
                "confirmed": confirmed,
            },
        )

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TravelPilot MCP Server")
    parser.add_argument(
        "--http", action="store_true", help="使用 Streamable HTTP 传输（默认 stdio）"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18084)
    parser.add_argument("--db", default=None, help="本地演示 SQLite 路径（默认 mcp_local.db）")
    args = parser.parse_args(argv)
    if args.db:
        os.environ["ASSISTANT_MCP_DB"] = args.db
    server = create_mcp_server(args.db)
    if args.http:
        server.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        server.run(transport="stdio")


if __name__ == "__main__":
    main()
