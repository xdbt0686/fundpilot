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


class AgentRunRequest(BaseModel):
    question: str = Field(..., min_length=1)
    lang: Language = "zh"
    thread_id: str | None = None
    force_refresh: bool = False


class AgentResumeRequest(BaseModel):
    decision: Literal["approve", "reject"]
    edited_args: dict[str, object] | None = None
    rejection_reason: str = ""


class AgentMemoryCreateRequest(BaseModel):
    memory_key: str = Field(..., min_length=1, max_length=96)
    category: Literal["profile", "constraint", "preference", "decision"] = "preference"
    content: str = Field(..., min_length=2, max_length=500)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class FilingUploadRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=200)
    content_b64: str = Field(..., min_length=1)
    ticker: str | None = Field(default=None, max_length=24)
    index_to_rag: bool = True


class BacktestRequest(BaseModel):
    tickers: list[str] | None = None
    weights: list[float] | None = None
    period: Literal["6mo", "1y", "2y", "3y", "5y"] = "2y"
    initial_capital: float = Field(default=10_000.0, gt=0.0, le=10_000_000.0)
    monthly_dca: float = Field(default=0.0, ge=0.0, le=500_000.0)
    rebalance_freq: Literal["none", "monthly", "quarterly"] = "quarterly"
    benchmark: str | None = "VUAG"


class RebalancePlanRequest(BaseModel):
    tickers: list[str] | None = None
    current_values: list[float] | None = None
    use_broker_holdings: bool = True
    new_cash: float = Field(default=500.0, gt=0.0, le=1_000_000.0)
    strategy: Literal["equal", "risk_parity", "target_weights"] = "risk_parity"
    target_weights: list[float] | None = None
    period: Literal["6mo", "1y", "2y"] = "1y"
    currency: str = Field(default="GBP", max_length=8)
