"""Uvicorn runner for the FundPilot web dashboard."""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn

from fundpilot.config import setup_logging

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def run_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    open_browser: bool = True,
    reload: bool = False,
) -> None:
    setup_logging()
    url = f"http://{host}:{port}"
    print(f"\n  FundPilot Web  →  {url}\n  Press Ctrl+C to stop.\n")

    if open_browser:
        threading.Thread(
            target=lambda: (time.sleep(1.2), webbrowser.open(url)),
            daemon=True,
        ).start()

    uvicorn.run(
        "fundpilot.api.server:app",
        host=host,
        port=port,
        reload=reload,
        log_level="warning",
        timeout_graceful_shutdown=2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the FundPilot web dashboard.")
    parser.add_argument("--host", type=str, default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, open_browser=not args.no_browser, reload=args.reload)
