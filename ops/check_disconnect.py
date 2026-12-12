"""Prove that dropping a live SSE client releases its gateway reservation."""

import argparse
import asyncio
from time import monotonic

import httpx

from tokenbench.client import headers


async def check(url):
    async with httpx.AsyncClient(base_url=url, headers=headers(), timeout=60) as client:
        async with client.stream(
            "POST",
            "/v1/generate",
            json={"prompt": "Continue counting", "max_tokens": 256, "ignore_eos": True},
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line == "event: token":
                    break
            else:
                raise RuntimeError("stream ended before first token")
        deadline = monotonic() + 10
        while monotonic() < deadline:
            status = (await client.get("/v1/status")).json()
            metrics = (await client.get("/metrics")).text
            if status["active"] == 0 and 'tb_requests_total{outcome="cancelled"}' in metrics:
                print("Live disconnect released the active request")
                return
            await asyncio.sleep(0.1)
        raise RuntimeError("disconnected request did not release its reservation")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    asyncio.run(check(p.parse_args().url))
