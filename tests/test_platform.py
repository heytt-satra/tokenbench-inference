import asyncio
import json
from contextlib import suppress

import httpx
import pytest
from fastapi.testclient import TestClient

from tokenbench.admission import Busy, Gate
from tokenbench.api import Generation, create_app
from tokenbench.backends import Chunk, Vllm
from tokenbench.benchmark import quantile
from tokenbench.client import consume
from tokenbench.settings import Settings


class Tokenizer:
    def __len__(self):
        return 100

    def encode(self, text, **kwargs):
        return [2, 3]

    def decode(self, ids, **kwargs):
        return "x" * len(ids)


class Engine:
    def __init__(self, *args):
        pass

    async def stream(self, ids, request):
        yield Chunk([4])
        yield Chunk([5], "length")

    async def ready(self):
        return True

    async def close(self):
        pass


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_protocol_metrics_and_cleanup():
    with TestClient(create_app(Settings(), Engine, Tokenizer())) as client:
        response = client.post("/v1/generate", json={"prompt": "hello", "max_tokens": 2})
        assert response.headers["content-type"].startswith("text/event-stream")
        start, first, second, done = events(response)
        assert (start["prompt_tokens"], first["ids"], second["ids"], done["text"]) == (2, [4], [5], "xx")
        assert done["id"] == start["id"] and done["completion_tokens"] == 2
        assert client.get("/v1/status").json()["active"] == 0
        assert 'tb_requests_total{outcome="ok"} 1.0' in client.get("/metrics").text


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": ""},
        {"prompt": [999]},
        {"prompt": [-1]},
        {"prompt": [3] * 511},
        {"prompt": "a", "temperature": -1},
        {"prompt": "x", "unrecognized": True},
    ],
)
def test_invalid_requests(body):
    with TestClient(create_app(Settings(), Engine, Tokenizer())) as client:
        assert client.post("/v1/generate", json=body).status_code == 422


def test_auth_and_readiness():
    class Offline(Engine):
        async def ready(self):
            return False

    with TestClient(create_app(Settings(api_key="secret"), Offline, Tokenizer())) as client:
        assert client.get("/live").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/v1/status").status_code == 401
        assert client.get("/v1/status", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_midstream_failure_and_deadline_release():
    class Broken(Engine):
        async def stream(self, ids, request):
            yield Chunk([9])
            raise RuntimeError("engine lost")

    class Slow(Engine):
        async def stream(self, ids, request):
            await asyncio.sleep(0.1)
            yield Chunk([9], "stop")

    for backend, kind in [(Broken, "backend_error"), (Slow, "deadline")]:
        cfg = Settings(queue_seconds=0.01, deadline=0.02)
        with TestClient(create_app(cfg, backend, Tokenizer())) as client:
            response = client.post("/v1/generate", json={"prompt": "x"})
            assert events(response)[-1]["code"] == kind
            assert client.get("/v1/status").json()["active"] == 0


def test_admission_cancellation_and_token_exhaustion():
    async def check():
        gate = Gate(Settings(context=10, budget=10, slots=3, waiting=1, queue_seconds=0.02))
        await gate.acquire(8)
        blocked = asyncio.create_task(gate.acquire(4))
        await asyncio.sleep(0)
        with pytest.raises(Busy, match="queue_full"):
            await gate.acquire(1)
        blocked.cancel()
        with suppress(asyncio.CancelledError):
            await blocked
        with pytest.raises(Busy, match="queue_timeout"):
            await gate.acquire(3)
        await gate.acquire(2)
        await gate.release(8)
        await gate.release(2)
        assert gate.active == gate.reserved == len(gate.queue) == 0

    asyncio.run(check())


def test_grouped_tokens_are_not_fabricated_as_individual_timings():
    chunks = [
        ("start", dict(id="r", prompt_tokens=5, queue_seconds=0)),
        ("token", dict(ids=[1, 2])),
        ("token", dict(ids=[3])),
        ("token", dict(ids=[4])),
        ("done", dict(id="r", completion_tokens=4, text="x", finish_reason="length")),
    ]
    payload = "".join(f"event: {kind}\ndata: {json.dumps(data)}\n\n" for kind, data in chunks)

    async def check():
        async with httpx.AsyncClient(
            base_url="http://test",
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text=payload)),
        ) as client:
            record = await consume(client, {})
            assert record["chunk_tokens"] == [2, 1, 1] and len(record["itl_s"]) == 1

    asyncio.run(check())
    assert quantile([1, 2, 3, 4], 0.5) == 2.5 and quantile([], 0.99) is None


def test_vllm_truncation_is_an_error():
    async def check():
        engine = Vllm(Settings(), Tokenizer())
        await engine.client.aclose()
        engine.client = httpx.AsyncClient(
            base_url="http://test",
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text="data: [DONE]\n\n")),
        )
        try:
            with pytest.raises(RuntimeError, match="without a finish"):
                async for _ in engine.stream([1], Generation(prompt="x")):
                    pass
        finally:
            await engine.close()

    asyncio.run(check())
