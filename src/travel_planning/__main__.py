"""CLI entry: ``python -m travel_planning --text "从上海去成都玩3天，2人预算5000元"``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from travel_planning.planning.engine import plan_from_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TravelPilot 离线多约束行程规划演示")
    parser.add_argument(
        "--text",
        default="从上海去成都玩3天，2人预算5000元，喜欢美食和自然风光，节奏轻松",
        help="自然语言行程需求（可在已有方案基础上继续说「预算改成4500」）",
    )
    parser.add_argument(
        "--prev-json", default="", help="可选：上一轮完整方案 JSON 文件路径（用于追问修改）"
    )
    parser.add_argument(
        "--json", dest="json_out", default="", help="可选：将完整 JSON 方案写入指定文件"
    )
    args = parser.parse_args(argv)

    prev = None
    if args.prev_json:
        prev = json.loads(Path(args.prev_json).read_text(encoding="utf-8"))

    summary, plan = plan_from_text(args.text, previous_plan=prev, allow_network=False)
    sys.stdout.reconfigure(encoding="utf-8")
    print(summary)
    if plan and args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n完整 JSON 已写入: {out}", file=sys.stderr)
    return 0 if plan is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
