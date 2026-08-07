FROM python:3.12-slim AS build
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
COPY pyproject.toml uv.lock ./
COPY src src
COPY README.md .
RUN uv sync --frozen --no-dev

FROM python:3.12-slim
RUN useradd --system --uid 1001 appuser
WORKDIR /app
COPY --from=build /app/.venv .venv
COPY --from=build /app/src src
COPY checkpoints checkpoints
RUN chown -R appuser /app
USER appuser
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
ENTRYPOINT ["uvicorn", "recrank.serve:app", "--host", "0.0.0.0", "--port", "8000"]
