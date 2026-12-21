"""Robust extraction of JSON objects and arrays from noisy LLM outputs."""

from __future__ import annotations

import json
import re
from typing import Any


def _strip_code_fences(text: str) -> str:
    cleaned = re.sub(r"```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    return cleaned.replace("```", "").strip()


def _extract_balanced(text: str, open_ch: str, close_ch: str) -> Any | None:
    """Scan for the first balanced JSON block while respecting string literals."""
    cleaned = _strip_code_fences(text)
    pos = 0
    length = len(cleaned)

    while pos < length:
        start = cleaned.find(open_ch, pos)
        if start == -1:
            return None

        depth = 0
        in_string = False
        escaped = False

        for i in range(start, length):
            ch = cleaned[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break

        pos = start + 1

    return None


def extract_json_array(text: str) -> list[Any] | None:
    """Extract the first valid JSON array from LLM output."""
    result = _extract_balanced(text, "[", "]")
    return result if isinstance(result, list) else None


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from LLM output."""
    result = _extract_balanced(text, "{", "}")
    return result if isinstance(result, dict) else None
