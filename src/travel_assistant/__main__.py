"""Run the standalone travel assistant locally: ``python -m travel_assistant``."""

from __future__ import annotations

import argparse

import uvicorn

from travel_assistant.api import app


def main() -> None:
    parser = argparse.ArgumentParser(description="TravelPilot 原创多轮对话客服本地服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18082)
    args = parser.parse_args()
    print(f"TravelPilot 本地对话服务已启动: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
