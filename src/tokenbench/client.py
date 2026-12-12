import argparse
import asyncio
import json
import os
from time import perf_counter

import httpx


def headers():
    token = os.getenv("TB_API_KEY")
    return {"Authorization": "Bearer " + token} if token else {}


async def consume(client, body, timeout=90):
    """Time complete SSE events on the client monotonic clock, relative to POST start."""
    start = perf_counter()
    arrivals, groups, gaps = [], [], []
    usage, prompt_tokens, queue_seconds, request_id = 0, None, None, None
    first = last = None
    event = None
    async with asyncio.timeout(timeout):
        async with client.stream("POST", "/v1/generate", json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:])
                    now = perf_counter() - start
                    if event == "start":
                        prompt_tokens, queue_seconds, request_id = (
                            data["prompt_tokens"],
                            data["queue_seconds"],
                            data["id"],
                        )
                    elif event == "token":
                        count = len(data["ids"])
                        if not count:
                            raise ValueError("empty token event")
                        if first is None:
                            first = now
                        if groups and groups[-1] == count == 1:
                            gaps.append(now - last)
                        arrivals.append(now)
                        groups.append(count)
                        usage += count
                        last = now
                    elif event == "error":
                        raise RuntimeError(data["code"])
                    elif event == "done":
                        if (
                            request_id is None
                            or data["id"] != request_id
                            or usage != data["completion_tokens"]
                        ):
                            raise ValueError("invalid terminal usage or identity")
                        if data["finish_reason"] not in ("length", "stop"):
                            raise ValueError("invalid finish reason")
                        return dict(
                            request_id=request_id,
                            prompt_tokens=prompt_tokens,
                            output_tokens=usage,
                            queue_s=queue_seconds,
                            ttft_s=first,
                            end_to_end_s=now,
                            itl_s=gaps,
                            chunk_tokens=groups,
                            arrival_s=arrivals,
                            text=data["text"],
                            finish=data["finish_reason"],
                        )
    raise RuntimeError("truncated event stream")


async def ask(url, prompt, count):
    async with httpx.AsyncClient(base_url=url, headers=headers(), timeout=90) as client:
        return await consume(client, {"prompt": prompt, "max_tokens": count})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(ask(args.url, args.prompt, args.max_tokens)), ensure_ascii=True))
