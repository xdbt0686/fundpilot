# ── Stage 1: Build virtual environment with uv ────────────────────────────────
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python --no-cache ".[infra]"

# ── Stage 2: Minimal non-root runtime image ───────────────────────────────────
FROM python:3.12-slim AS runtime

RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser frontend/ ./frontend/
COPY --chown=appuser:appuser data/ ./data/
COPY --chown=appuser:appuser main.py web_main.py run_monitor_loop.py run_monitor_once.py ./

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    FUNDPILOT_HOME="/app" \
    FUNDPILOT_RAG_BACKEND="light"

USER appuser
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=3)" || exit 1

CMD ["uvicorn", "fundpilot.api.server:app", "--host", "0.0.0.0", "--port", "8765"]
