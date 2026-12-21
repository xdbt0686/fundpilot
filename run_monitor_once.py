"""Backward-compatible entry point for single-cycle monitor inspection."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fundpilot.monitor.loop import run_monitor_once

if __name__ == "__main__":
    run_monitor_once()
