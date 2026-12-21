"""Thread-safe subprocess lifecycle manager for the background monitor loop."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from fundpilot.config import BASE_DIR

logger = logging.getLogger(__name__)


class MonitorProcessManager:
    """Manages starting, inspecting, and cleanly stopping the background monitor process."""

    def __init__(self, cwd: Path = BASE_DIR) -> None:
        self._cwd = cwd
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[Any] | None = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_unlocked()

    def _status_unlocked(self) -> dict[str, Any]:
        if self._proc is None:
            return {"running": False, "pid": None, "status": "not_started"}
        code = self._proc.poll()
        if code is None:
            return {"running": True, "pid": self._proc.pid, "status": "running"}
        return {"running": False, "pid": self._proc.pid, "status": f"exited({code})"}

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return {"ok": False, "message": "already_running", **self._status_unlocked()}

            script = self._cwd / "run_monitor_loop.py"
            cmd = (
                [sys.executable, str(script)]
                if script.exists()
                else [sys.executable, "-m", "fundpilot.monitor.loop"]
            )
            self._proc = subprocess.Popen(cmd, cwd=str(self._cwd))
            logger.info("Started monitor subprocess pid=%s", self._proc.pid)
            return {"ok": True, **self._status_unlocked()}

    def stop(self, timeout: float = 5.0) -> dict[str, Any]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return {"ok": False, "message": "not_running", **self._status_unlocked()}

            pid = self._proc.pid
            self._proc.terminate()
            try:
                self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                logger.warning("Monitor pid=%s did not exit cleanly; killing", pid)
                self._proc.kill()
            logger.info("Stopped monitor subprocess pid=%s", pid)
            return {"ok": True, "running": False, "pid": pid, "status": "stopped"}

    def shutdown(self) -> None:
        """Best-effort cleanup invoked on FastAPI shutdown."""
        try:
            self.stop(timeout=3.0)
        except Exception as exc:
            logger.debug("Monitor shutdown cleanup ignored error: %s", exc)
