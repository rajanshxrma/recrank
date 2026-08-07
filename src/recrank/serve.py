"""FastAPI serving endpoint with real async micro-batching.

Concurrent requests arriving within a short window are collected into one batch and
scored with a single forward pass through the ranker, instead of one forward pass per
request. This mirrors the batching pattern already proven out in `torchserve_sentinel`
(this project's stated MLOps lineage): correctness is verified by a test asserting that N
concurrent requests result in fewer forward passes than N, not just by looking fast.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

from recrank.data import CAT_COLS, HASH_BUCKETS, INT_COLS, hash_stable
from recrank.ranker import CTRRanker

CHECKPOINT_PATH = Path("checkpoints/ranker.pt")
MAX_BATCH_SIZE = 64
MAX_WAIT_MS = 10  # collect requests for up to this long before scoring whatever arrived

# metrics the /metrics endpoint reports, tracking real batching behavior at runtime
_metrics = {"requests_served": 0, "forward_passes": 0}


class ScoreRequest(BaseModel):
    integer_features: list[float] = Field(..., min_length=len(INT_COLS), max_length=len(INT_COLS))
    categorical_features: list[str] = Field(..., min_length=len(CAT_COLS), max_length=len(CAT_COLS))


class ScoreResponse(BaseModel):
    click_probability: float


class _PendingRequest:
    def __init__(self, req: ScoreRequest):
        self.req = req
        self.future: asyncio.Future[float] = asyncio.get_event_loop().create_future()


class Batcher:
    """Collects incoming requests into a queue and scores them together on a fixed
    interval or once MAX_BATCH_SIZE is reached, whichever comes first."""

    def __init__(self, model: CTRRanker):
        self.model = model
        self.queue: list[_PendingRequest] = []
        self.lock = asyncio.Lock()
        self._task: asyncio.Task | None = None

    async def submit(self, req: ScoreRequest) -> float:
        pending = _PendingRequest(req)
        async with self.lock:
            self.queue.append(pending)
            if self._task is None:
                self._task = asyncio.ensure_future(self._flush_after_delay())
        return await pending.future

    async def _flush_after_delay(self) -> None:
        await asyncio.sleep(MAX_WAIT_MS / 1000)
        async with self.lock:
            batch, self.queue = self.queue[:MAX_BATCH_SIZE], self.queue[MAX_BATCH_SIZE:]
            self._task = None
            if self.queue:
                self._task = asyncio.ensure_future(self._flush_after_delay())
        if batch:
            self._score_batch(batch)

    def _score_batch(self, batch: list[_PendingRequest]) -> None:
        cat = np.array(
            [[hash_stable(v) % HASH_BUCKETS for v in p.req.categorical_features] for p in batch],
            dtype="int64",
        )
        num = np.array([p.req.integer_features for p in batch], dtype="float32")
        num = np.log1p(np.clip(num, a_min=0, a_max=None))

        with torch.no_grad():
            logits = self.model(torch.tensor(cat), torch.tensor(num))
            probs = torch.sigmoid(logits).numpy()

        _metrics["requests_served"] += len(batch)
        _metrics["forward_passes"] += 1
        for p, prob in zip(batch, probs):
            if not p.future.done():
                p.future.set_result(float(prob))


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = CTRRanker()
    if CHECKPOINT_PATH.exists():
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu"))
    model.eval()
    app.state.batcher = Batcher(model)
    yield


app = FastAPI(title="recrank", lifespan=lifespan)


@app.post("/score", response_model=ScoreResponse)
async def score(req: ScoreRequest) -> ScoreResponse:
    prob = await app.state.batcher.submit(req)
    return ScoreResponse(click_probability=prob)


@app.get("/metrics")
async def metrics() -> dict:
    return dict(_metrics)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
