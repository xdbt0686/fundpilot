"""Pydantic request/response models for the FundPilot HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Language = Literal["zh", "en"]
AskMode = Literal["fast", "agent"]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    lang: Language = "zh"
    mode: AskMode = "fast"
    force_refresh: bool = False


class InspectRequest(BaseModel):
    lang: Language = "zh"
    force_refresh: bool = False


class RecommendRequest(BaseModel):
    lang: Language = "zh"
    force_refresh: bool = False


class ChartRequest(BaseModel):
    ticker: str = Field(..., min_length=1)
    period: str = "3mo"
