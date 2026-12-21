"""Tests for config, UTC time utilities, atomic JSON I/O, and JSON extraction."""

from __future__ import annotations

from pathlib import Path

from fundpilot.config import (
    load_json,
    load_settings,
    load_watchlist,
    minutes_between,
    parse_iso_utc,
    save_json,
)
from fundpilot.llm.client import strip_meta_commentary
from fundpilot.utils.json_extract import extract_json_array, extract_json_object


def test_minutes_between_handles_mixed_naive_and_aware():
    # Naive timestamp vs UTC-aware timestamp must not raise TypeError
    naive_old = "2026-01-01T10:00:00"
    aware_new = "2026-01-01T10:25:00+00:00"
    diff = minutes_between(naive_old, aware_new)
    assert diff == 25.0


def test_parse_iso_utc_z_suffix():
    dt = parse_iso_utc("2026-01-01T12:00:00Z")
    assert dt is not None
    assert dt.tzinfo is not None
    assert dt.hour == 12


def test_atomic_save_and_load_json(tmp_path: Path):
    target = tmp_path / "nested" / "sample.json"
    payload = {"tickers": ["VUAG", "CSP1"], "count": 2}
    save_json(target, payload)
    assert load_json(target) == payload


def test_load_watchlist_deduplicates_and_uppercases(tmp_path: Path):
    wl = tmp_path / "watchlist.json"
    save_json(wl, {"tickers": ["vuag", "VUAG", " csp1 ", ""]})
    assert load_watchlist(wl) == ["VUAG", "CSP1"]


def test_load_settings_merges_overrides(tmp_path: Path):
    cfg = tmp_path / "settings.json"
    save_json(cfg, {"poll_interval_seconds": 60, "daily_move_alert_pct": 2.0})
    loaded = load_settings(cfg)
    assert loaded["poll_interval_seconds"] == 60
    assert loaded["daily_move_alert_pct"] == 2.0
    assert loaded["ai_cooldown_minutes"] == 10


def test_extract_json_array_with_fences_and_brackets_in_strings():
    raw = 'Here is the plan:\n```json\n[{"id": 0, "task": "check [VUAG]", "tool": "poll"}]\n```'
    parsed = extract_json_array(raw)
    assert parsed is not None
    assert len(parsed) == 1
    assert parsed[0]["task"] == "check [VUAG]"


def test_extract_json_object_with_noise():
    raw = 'Result: {"valid": false, "issues": ["mismatch {x}"], "hint": "fix"} trailing'
    parsed = extract_json_object(raw)
    assert parsed == {"valid": False, "issues": ["mismatch {x}"], "hint": "fix"}


def test_strip_meta_commentary():
    raw = "Here is a breakdown of the JSON provided:\nThe structure is a dict.\n\nVUAG rose +1.2% today."
    assert strip_meta_commentary(raw) == "VUAG rose +1.2% today."
