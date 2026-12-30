"""Run the standalone travel assistant locally: ``python -m travel_assistant``."""

from __future__ import annotations

import argparse
import threading
import time
import urllib.request
import webbrowser

import uvicorn

from travel_assistant.api import app


def _open_browser_when_ready(url: str, timeout_s: float = 45.0) -> None:
    """Wait until the local HTTP server answers /api/health, then open the browser."""
    deadline = time.monotonic() + timeout_s
    health_url = url.rstrip("/") + "/api/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.4)


def main() -> None:
    parser = argparse.ArgumentParser(description="TravelPilot 原创多轮对话客服本地服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="服务就绪后自动用默认浏览器打开访问地址",
    )
    args = parser.parse_args()
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{display_host}:{args.port}"
    print(f"TravelPilot 本地对话服务启动中: {url}  (按 Ctrl+C 停止)")
    if args.open_browser:
        threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
