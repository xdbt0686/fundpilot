"""Pytest defaults ensuring fast, deterministic offline test runs without model downloads."""

from __future__ import annotations

import os

os.environ.setdefault("FUNDPILOT_RAG_BACKEND", "light")
