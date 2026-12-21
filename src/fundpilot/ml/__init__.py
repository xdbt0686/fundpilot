"""Intent classification model, inference wrapper, router, dataset generator, and trainer."""

from __future__ import annotations

from fundpilot.ml.classifier import IntentClassifier, get_classifier
from fundpilot.ml.router import (
    INTENT_ASK,
    INTENT_COMPARE,
    INTENT_OVERLAP,
    INTENT_PORTFOLIO,
    Router,
    classify_intent,
    extract_tickers,
    rule_based_intent,
)
from fundpilot.ml.semantic_classifier import SemanticIntentClassifier

__all__ = [
    "INTENT_ASK",
    "INTENT_COMPARE",
    "INTENT_OVERLAP",
    "INTENT_PORTFOLIO",
    "IntentClassifier",
    "Router",
    "SemanticIntentClassifier",
    "classify_intent",
    "extract_tickers",
    "get_classifier",
    "rule_based_intent",
]
