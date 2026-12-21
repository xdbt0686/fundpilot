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


class RagIngestRequest(BaseModel):
    include_news: bool = True
    per_ticker: int = Field(default=4, ge=1, le=20)
    save_index: bool = True


class FocusTickersRequest(BaseModel):
    tickers: list[str] = Field(default_factory=list)
