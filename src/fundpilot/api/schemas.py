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


class RiskSimRequest(BaseModel):
    tickers: list[str] | None = None
    weights: list[float] | None = None
    use_broker_weights: bool = False
    model: Literal["garch_t", "normal_gbm"] = "garch_t"
    period: str = "1y"
    n_paths: int = Field(default=100_000, ge=1_000, le=500_000)
    horizon_days: int = Field(default=252, ge=5, le=1260)
    backend: Literal["auto", "numpy", "torch_cpu", "torch_cuda"] = "auto"
    precision: Literal["fp32", "fp16"] = "fp32"


class Trading212SyncRequest(BaseModel):
    sync_watchlist: bool = True
    pin_to_focus: bool = True


class Trading212ConfigRequest(BaseModel):
    env: Literal["demo", "live"] = "demo"
    api_key: str = Field(..., min_length=1)
    api_secret: str = ""
