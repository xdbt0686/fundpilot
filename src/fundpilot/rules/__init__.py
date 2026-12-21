"""Rule engines for event triggers and technical scoring recommendations."""

from __future__ import annotations

from fundpilot.rules.recommendation_rules import (
    BUY,
    HOLD,
    NO_DATA,
    SELL,
    STRONG_BUY,
    STRONG_SELL,
    evaluate_all,
    evaluate_asset,
)
from fundpilot.rules.trigger_rules import DEFAULT_RULE_CONFIG, evaluate_triggers

__all__ = [
    "BUY",
    "DEFAULT_RULE_CONFIG",
    "HOLD",
    "NO_DATA",
    "SELL",
    "STRONG_BUY",
    "STRONG_SELL",
    "evaluate_all",
    "evaluate_asset",
    "evaluate_triggers",
]
