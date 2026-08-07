import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest

from recrank.data import CAT_COLS, INT_COLS


def _sample_request():
    return {
        "integer_features": [1.0] * len(INT_COLS),
        "categorical_features": [f"v{i}" for i in range(len(CAT_COLS))],
    }


@asynccontextmanager
async def running_client():
    from recrank.serve import app

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            yield client


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_health():
    async with running_client() as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.anyio
async def test_score_returns_valid_probability():
    async with running_client() as client:
        resp = await client.post("/score", json=_sample_request())
    assert resp.status_code == 200
    prob = resp.json()["click_probability"]
    assert 0.0 <= prob <= 1.0


@pytest.mark.anyio
async def test_concurrent_requests_are_micro_batched():
    """The whole point of the Batcher: N concurrent requests should cost fewer than N
    forward passes. This is the actual proof of the batching claim, not just a shape check."""
    from recrank.serve import _metrics

    n_requests = 20
    async with running_client() as client:
        before = dict(_metrics)
        responses = await asyncio.gather(*[client.post("/score", json=_sample_request()) for _ in range(n_requests)])
        after = dict(_metrics)

    assert all(r.status_code == 200 for r in responses)
    served = after["requests_served"] - before["requests_served"]
    passes = after["forward_passes"] - before["forward_passes"]
    assert served == n_requests
    assert passes < n_requests
