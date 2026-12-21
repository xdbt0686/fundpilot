"""Declarative Pydantic ToolRegistry with permission gates, timeouts, and structured error hints."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from fundpilot.agent.tools.security import sanitize_rag_output

logger = logging.getLogger(__name__)


class ToolPermission(str, Enum):
    """Authorization level governing whether a tool can auto-run or requires HITL approval."""

    READ_ONLY = "read_only"
    REQUIRES_APPROVAL = "requires_approval"


@dataclass
class ToolContext:
    """Execution context injected into every tool call (never supplied by the LLM)."""

    current_poll: dict[str, Any] = field(default_factory=dict)
    watchlist: list[str] = field(default_factory=list)
    lang: str = "zh"
    broker_holdings: list[dict[str, Any]] | None = None
    thread_id: str | None = None
    action_callbacks: dict[str, Callable[..., Any]] = field(default_factory=dict)


class ToolExecutionResult(BaseModel):
    """Structured observation returned to the Agent runtime after every tool invocation."""

    tool_name: str
    ok: bool
    output: Any = None
    error: str | None = None
    error_type: str | None = None
    retry_hint: str | None = None
    permission: ToolPermission = ToolPermission.READ_ONLY
    duration_ms: int = 0
    injection_flags: list[str] = Field(default_factory=list)

    def to_observation_payload(self) -> dict[str, Any]:
        """Compact JSON-serializable observation suitable for feeding back into an LLM tool message."""
        if self.ok:
            payload: dict[str, Any] = {
                "ok": True,
                "tool": self.tool_name,
                "output": self.output,
            }
            if self.injection_flags:
                payload["injection_flags"] = self.injection_flags
            return payload
        return {
            "ok": False,
            "tool": self.tool_name,
            "error_type": self.error_type or "execution_error",
            "error": self.error or "Unknown tool error",
            "retry_hint": self.retry_hint,
        }


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification for a single registered Agent tool."""

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[[Any, ToolContext], Any]
    permission: ToolPermission = ToolPermission.READ_ONLY
    timeout_seconds: float = 30.0
    sanitize_external_text: bool = False

    def to_openai_tool(self) -> dict[str, Any]:
        """Export OpenAI/Ollama-compatible Function Calling JSON Schema."""
        schema = self.args_schema.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class ToolRegistry:
    """Central registry managing schema validation, authorization, timeouts, and tool dispatch."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        name = spec.name.strip().lower()
        if not name:
            raise ValueError("Tool name must not be empty")
        self._tools[name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name.strip().lower())

    def has(self, name: str) -> bool:
        return name.strip().lower() in self._tools

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def list_specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def to_openai_tools(self, *, include_approval_tools: bool = True) -> list[dict[str, Any]]:
        specs = self._tools.values()
        if not include_approval_tools:
            specs = [s for s in specs if s.permission == ToolPermission.READ_ONLY]
        return [s.to_openai_tool() for s in specs]

    def validate_args(self, name: str, raw_args: dict[str, Any] | None) -> BaseModel:
        spec = self.get(name)
        if spec is None:
            raise KeyError(f"Unknown tool: {name}")
        return spec.args_schema.model_validate(raw_args or {})

    def execute(
        self,
        name: str,
        raw_args: dict[str, Any] | None,
        ctx: ToolContext,
        *,
        approved: bool = False,
    ) -> ToolExecutionResult:
        started = time.perf_counter()
        normalized = name.strip().lower()
        spec = self.get(normalized)

        if spec is None:
            valid_list = ", ".join(self.list_names())
            return ToolExecutionResult(
                tool_name=normalized,
                ok=False,
                error=f"Tool '{normalized}' is not registered.",
                error_type="not_found",
                retry_hint=f"Choose one of the valid registered tools: {valid_list}",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        # 1. Strict Pydantic argument validation
        try:
            validated_args = spec.args_schema.model_validate(raw_args or {})
        except ValidationError as exc:
            compact_errors = [
                f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}"
                for err in exc.errors()
            ]
            return ToolExecutionResult(
                tool_name=spec.name,
                ok=False,
                error="; ".join(compact_errors),
                error_type="validation_error",
                retry_hint=(
                    f"Fix invalid arguments for '{spec.name}' matching its JSON schema and retry."
                ),
                permission=spec.permission,
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        # 2. Authorization gate for state-mutating actions (HITL)
        if spec.permission == ToolPermission.REQUIRES_APPROVAL and not approved:
            return ToolExecutionResult(
                tool_name=spec.name,
                ok=False,
                output={"proposed_args": validated_args.model_dump()},
                error=f"Tool '{spec.name}' modifies state and requires explicit human approval.",
                error_type="approval_required",
                retry_hint="Pause execution and request user approval before running this action.",
                permission=spec.permission,
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        # 3. Bounded-timeout execution with structured error capture
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(spec.handler, validated_args, ctx)
                output = future.result(timeout=spec.timeout_seconds)
        except FuturesTimeoutError:
            logger.warning("Tool '%s' timed out after %.1fs", spec.name, spec.timeout_seconds)
            return ToolExecutionResult(
                tool_name=spec.name,
                ok=False,
                error=f"Tool '{spec.name}' timed out after {spec.timeout_seconds:.1f}s.",
                error_type="timeout",
                retry_hint="Retry with smaller scope (fewer tickers/paths) or use another tool.",
                permission=spec.permission,
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
        except Exception as exc:
            logger.warning("Tool '%s' execution failed: %s", spec.name, exc)
            return ToolExecutionResult(
                tool_name=spec.name,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                error_type="execution_error",
                retry_hint="Inspect the error message, adjust parameters (e.g. ticker/period), or try an alternative tool.",
                permission=spec.permission,
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        injection_flags: list[str] = []
        if spec.sanitize_external_text:
            output, injection_flags = sanitize_rag_output(output)
            if injection_flags:
                logger.warning(
                    "Prompt injection patterns sanitized in tool '%s': %s",
                    spec.name,
                    injection_flags,
                )

        # Treat tool-returned {"error": ...} dicts transparently while preserving output
        if isinstance(output, dict) and output.get("error") and len(output) <= 2:
            return ToolExecutionResult(
                tool_name=spec.name,
                ok=False,
                output=output,
                error=str(output["error"]),
                error_type="data_error",
                retry_hint="Verify ticker symbol or period and retry with valid arguments.",
                permission=spec.permission,
                duration_ms=int((time.perf_counter() - started) * 1000),
                injection_flags=injection_flags,
            )

        return ToolExecutionResult(
            tool_name=spec.name,
            ok=True,
            output=output,
            permission=spec.permission,
            duration_ms=int((time.perf_counter() - started) * 1000),
            injection_flags=injection_flags,
        )
