"""Tests for M5.3: historical backtest, incremental rebalance, durable checkpointer, and HITL HTTP API."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from fundpilot.agent.runtime import AgentRuntime
from fundpilot.agent.tools import build_default_registry
from fundpilot.api.server import create_app
from fundpilot.db.session import DatabaseManager
from fundpilot.llm.provider import BaseLLMProvider, LLMResponse, TokenUsage, ToolCallRequest
from fundpilot.quant.backtest import (
    compute_incremental_rebalance_plan,
    compute_risk_parity_weights,
    run_historical_backtest,
)


class _ScriptedProvider(BaseLLMProvider):
    provider_name = "mock"
    model = "mock-m53"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if not self._responses:
            return LLMResponse(content="Done.", usage=TokenUsage(15, 10, 25))
        return self._responses.pop(0)

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        yield "ok"


def _synthetic_prices(n_days: int = 260) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.date_range("2025-01-02", periods=n_days, freq="B")
    # VUAG: moderate vol; XNAQ: higher vol; TLT: low vol negatively correlated
    r_vuag = rng.normal(0.0005, 0.010, size=n_days)
    r_xnaq = 1.4 * r_vuag + rng.normal(0.0002, 0.012, size=n_days)
    r_tlt = -0.3 * r_vuag + rng.normal(0.0001, 0.005, size=n_days)
    return pd.DataFrame(
        {
            "VUAG": 100.0 * np.exp(np.cumsum(r_vuag)),
            "XNAQ": 50.0 * np.exp(np.cumsum(r_xnaq)),
            "TLT": 90.0 * np.exp(np.cumsum(r_tlt)),
        },
        index=dates,
    )


def test_historical_backtest_with_dca_and_benchmark():
    df = _synthetic_prices(260)
    res = run_historical_backtest(
        df[["VUAG", "XNAQ", "TLT"]],
        weights=[0.5, 0.3, 0.2],
        benchmark_series=df["VUAG"].rename("VUAG"),
        initial_capital=10_000.0,
        monthly_dca=500.0,
        rebalance_freq="quarterly",
    )

    assert res["trading_days"] == 260
    assert res["total_contributed"] > 10_000.0
    assert res["ending_equity"] > 0.0
    assert res["max_drawdown_pct"] <= 0.0
    assert res["max_drawdown_window"]["peak_date"] <= res["max_drawdown_window"]["trough_date"]
    assert "benchmark" in res
    assert res["benchmark"]["name"] == "VUAG"
    assert len(res["equity_curve"]) >= 10


def test_incremental_rebalance_risk_parity_is_buy_only_and_reduces_drift():
    df = _synthetic_prices(200)
    log_ret = np.log(df / df.shift(1)).dropna().to_numpy()
    cov = np.cov(log_ret, rowvar=False, ddof=1)

    rp_w = compute_risk_parity_weights(cov)
    assert abs(float(rp_w.sum()) - 1.0) < 1e-6
    # Lowest-volatility asset (TLT, index 2) must receive higher risk-parity weight than high-vol XNAQ (index 1)
    assert rp_w[2] > rp_w[1]

    plan = compute_incremental_rebalance_plan(
        ["VUAG", "XNAQ", "TLT"],
        current_values=[5000.0, 4000.0, 1000.0],
        new_cash=1000.0,
        strategy="risk_parity",
        cov_daily=cov,
        currency="GBP",
    )
    assert plan["buy_only"] is True
    assert abs(sum(o["buy_amount"] for o in plan["orders"]) - 1000.0) < 0.05
    assert all(o["buy_amount"] >= 0.0 for o in plan["orders"])
    assert plan["drift_reduction_pp"] > 0.0


def test_hitl_durable_checkpoint_approve_and_reject_via_api():
    # Flow 1: Agent proposes saving a rebalance plan -> pauses -> user approves -> DB persists plan
    provider = _ScriptedProvider(
        [
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="act_1",
                        name="save_rebalance_plan",
                        arguments={
                            "strategy": "risk_parity",
                            "cash_amount": 500.0,
                            "currency": "GBP",
                            "orders": [{"ticker": "VUAG", "buy_amount": 300.0}, {"ticker": "XNAQ", "buy_amount": 200.0}],
                            "summary": "Monthly £500 buy-only rebalance",
                        },
                    )
                ],
                usage=TokenUsage(90, 30, 120),
            ),
            LLMResponse(
                content="已根据你的批准保存 £500 定投再平衡方案（VUAG £300，XNAQ £200）。",
                usage=TokenUsage(140, 28, 168),
            ),
            # Flow 2: Agent proposes updating focus tickers -> user rejects -> focus stays empty
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="act_2",
                        name="update_focus_tickers",
                        arguments={"tickers": ["NVDA"]},
                    )
                ],
                usage=TokenUsage(70, 20, 90),
            ),
            LLMResponse(
                content="已收到你的拒绝，未修改重点关注列表。",
                usage=TokenUsage(110, 20, 130),
            ),
        ]
    )

    runtime = AgentRuntime(provider=provider, registry=build_default_registry())
    app = create_app(
        db_manager=DatabaseManager("sqlite+aiosqlite:///:memory:"),
        agent_runtime=runtime,
    )
    fake_poll = {"polled_at": "2026-12-21T17:00:00+00:00", "data": {"VUAG": {"price": 100.0, "daily_change_pct": 0.5}}}

    with (
        patch("fundpilot.api.server.get_fresh_or_poll", return_value=fake_poll),
        TestClient(app) as client,
    ):
        # 1. Start agent -> pauses at HITL approval gate
        run_resp = client.post(
            "/api/agent/run",
            json={"question": "帮我保存本月 £500 的再平衡计划", "lang": "zh"},
        )
        assert run_resp.status_code == 200
        paused = run_resp.json()
        assert paused["status"] == "waiting_approval"
        assert paused["pending_approval"]["tool_name"] == "save_rebalance_plan"
        thread_id = paused["thread_id"]

        # 2. Verify thread & spans were persisted in DB
        threads_resp = client.get("/api/agent/threads")
        assert threads_resp.status_code == 200
        assert any(t["thread_id"] == thread_id and t["status"] == "waiting_approval" for t in threads_resp.json()["threads"])

        detail_resp = client.get(f"/api/agent/threads/{thread_id}")
        assert detail_resp.status_code == 200
        assert len(detail_resp.json()["spans"]) >= 2

        # 3. Approve from persisted checkpoint -> plan saved in DB
        resume_resp = client.post(
            f"/api/agent/threads/{thread_id}/resume",
            json={"decision": "approve"},
        )
        assert resume_resp.status_code == 200
        done = resume_resp.json()
        assert done["status"] == "completed"
        assert done["pending_approval"] is None

        plans_resp = client.get("/api/rebalance/plans")
        assert plans_resp.status_code == 200
        plans = plans_resp.json()["plans"]
        assert len(plans) == 1
        assert plans[0]["cash_amount"] == 500.0
        assert plans[0]["thread_id"] == thread_id

        # 4. Flow 2: Reject mutation -> focus tickers remain untouched
        run2 = client.post("/api/agent/run", json={"question": "把 NVDA 设为重点关注"})
        assert run2.status_code == 200
        t2 = run2.json()["thread_id"]
        assert run2.json()["status"] == "waiting_approval"

        rej = client.post(
            f"/api/agent/threads/{t2}/resume",
            json={"decision": "reject", "rejection_reason": "Keep current focus list"},
        )
        assert rej.status_code == 200
        assert rej.json()["status"] == "completed"
        assert client.get("/api/focus").json()["tickers"] == []

        # 5. Delete thread cleans up cleanly
        del_resp = client.delete(f"/api/agent/threads/{t2}")
        assert del_resp.status_code == 200
        assert client.get(f"/api/agent/threads/{t2}").status_code == 404


def test_quant_backtest_and_rebalance_rest_endpoints():
    df = _synthetic_prices(180)
    app = create_app(db_manager=DatabaseManager("sqlite+aiosqlite:///:memory:"))

    with (
        patch("fundpilot.api.server.fetch_close_matrix", return_value=df),
        TestClient(app) as client,
    ):
        bt_resp = client.post(
            "/api/quant/backtest",
            json={
                "tickers": ["VUAG", "XNAQ", "TLT"],
                "period": "1y",
                "initial_capital": 10000,
                "monthly_dca": 250,
                "benchmark": "VUAG",
            },
        )
        assert bt_resp.status_code == 200
        assert bt_resp.json()["benchmark"]["name"] == "VUAG"

        rb_resp = client.post(
            "/api/quant/rebalance",
            json={
                "tickers": ["VUAG", "XNAQ", "TLT"],
                "current_values": [3000, 3000, 500],
                "new_cash": 600,
                "strategy": "risk_parity",
            },
        )
        assert rb_resp.status_code == 200
        assert rb_resp.json()["buy_only"] is True
        assert abs(sum(o["buy_amount"] for o in rb_resp.json()["orders"]) - 600.0) < 0.05
