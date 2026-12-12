import argparse
import asyncio
import csv
import hashlib
import json
import math
import platform
import random
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import httpx

from .client import consume, headers


def quantile(series, q):
    if not series:
        return None
    values = sorted(series)
    i = (len(values) - 1) * q
    return values[int(i)] + (values[math.ceil(i)] - values[int(i)]) * (i - int(i))


async def gpu_mib(index):
    process = await asyncio.create_subprocess_exec(
        "nvidia-smi",
        "-i",
        str(index),
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
        stdout=asyncio.subprocess.PIPE,
    )
    output, _ = await process.communicate()
    if process.returncode:
        raise RuntimeError("GPU memory sample failed")
    return float(output.strip())


async def cell(client, args, length, concurrency, profile):
    rows, memory = [], []
    rng = random.Random(args.seed + length)
    bodies = [
        dict(
            prompt=[rng.randrange(40, 4000) for _ in range(length)],
            max_tokens=args.output_tokens,
            temperature=0,
            ignore_eos=True,
        )
        for _ in range(args.requests)
    ]
    start = perf_counter()

    async def sample():
        r = await client.get("/v1/status")
        r.raise_for_status()
        memory.append(
            dict(
                t_s=perf_counter() - start,
                gateway_rss_bytes=r.json()["rss_bytes"],
                device_used_mib=await gpu_mib(args.gpu_index) if args.gpu_index is not None else None,
            )
        )

    async def monitor(stop):
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=0.25)
            except TimeoutError:
                await sample()

    async def one(index):
        row = dict(index=index, dispatch_s=perf_counter() - start)
        try:
            result = await consume(client, bodies[index], args.timeout)
            if result["prompt_tokens"] != length or result["output_tokens"] != args.output_tokens:
                raise ValueError("actual token counts did not match workload")
            result.pop("text")
            row.update(result, status="ok")
        except (httpx.HTTPError, TimeoutError, RuntimeError, ValueError) as exc:
            code = (
                str(exc.response.status_code)
                if isinstance(exc, httpx.HTTPStatusError)
                else type(exc).__name__
            )
            row.update(
                status=code,
                error=str(exc)[:180],
                end_to_end_s=perf_counter() - start - row["dispatch_s"],
            )
        rows.append(row)

    await sample()
    start = perf_counter()
    memory[0]["t_s"] = 0
    stop = asyncio.Event()
    async with asyncio.TaskGroup() as group:
        group.create_task(monitor(stop))
        try:
            if profile == "sustained":
                indices = iter(range(args.requests))

                async def worker():
                    for index in indices:
                        await one(index)

                await asyncio.gather(*(worker() for _ in range(concurrency)))
            else:
                for i in range(0, args.requests, concurrency):
                    if i:
                        await asyncio.sleep(args.burst_gap)
                    await asyncio.gather(
                        *(one(j) for j in range(i, min(i + concurrency, args.requests)))
                    )
            elapsed = perf_counter() - start
        finally:
            stop.set()
    await sample()
    ok = [r for r in rows if r["status"] == "ok"]
    first = [r["ttft_s"] for r in ok]
    gaps = [g for r in ok for g in r["itl_s"]]
    end = [r["end_to_end_s"] for r in ok]
    qualified = sum(r["ttft_s"] <= args.ttft_slo and r["end_to_end_s"] <= args.e2e_slo for r in ok)
    excluded = sum(max(0, r["output_tokens"] - 1) - len(r["itl_s"]) for r in ok)
    summary = dict(
        profile=profile,
        prompt_tokens=length,
        concurrency=concurrency,
        requests=len(rows),
        successful=len(ok),
        errors=len(rows) - len(ok),
        elapsed_s=elapsed,
        output_tokens=sum(r["output_tokens"] for r in ok),
        output_tokens_s=sum(r["output_tokens"] for r in ok) / elapsed,
        requests_s=len(ok) / elapsed,
        slo_good_requests_s=qualified / elapsed,
        ttft_p50_s=quantile(first, 0.5),
        ttft_p95_s=quantile(first, 0.95),
        ttft_p99_s=quantile(first, 0.99),
        itl_p50_s=quantile(gaps, 0.5),
        itl_p95_s=quantile(gaps, 0.95),
        e2e_p95_s=quantile(end, 0.95),
        itl_observations=len(gaps),
        unresolved_token_gaps=excluded,
        peak_gateway_rss_bytes=max(s["gateway_rss_bytes"] for s in memory),
        peak_device_used_mib=max(
            (s["device_used_mib"] for s in memory if s["device_used_mib"] is not None), default=None
        ),
    )
    return summary, sorted(rows, key=lambda r: r["index"]), memory


async def benchmark(args):
    if min(*args.lengths, *args.concurrency, args.requests, args.output_tokens, args.warmups) < 1:
        raise ValueError("workload sizes and warmups must be positive")
    if (
        max(args.concurrency) > args.requests
        or min(args.ttft_slo, args.e2e_slo, args.timeout) <= 0
        or args.burst_gap < 0
    ):
        raise ValueError("invalid workload or SLO settings")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".bench-", dir=args.out.parent))
    try:
        results = []
        async with httpx.AsyncClient(
            base_url=args.url,
            headers=headers(),
            timeout=args.timeout,
            limits=httpx.Limits(max_connections=max(args.concurrency) + 4),
        ) as client:
            info = await client.get("/v1/status")
            info.raise_for_status()
            server = info.json()
            if max(args.lengths) + args.output_tokens > server["context"]:
                raise ValueError("workload exceeds service context")
            with (
                (temp / "requests.jsonl").open("w", encoding="utf-8") as trace,
                (temp / "memory.jsonl").open("w", encoding="utf-8") as mem,
            ):
                for length in args.lengths:
                    for _ in range(args.warmups):
                        await consume(
                            client,
                            dict(prompt=[101] * length, max_tokens=args.output_tokens, ignore_eos=True),
                            args.timeout,
                        )
                    for concurrency in args.concurrency:
                        for profile in args.profiles:
                            summary, rows, samples = await cell(
                                client, args, length, concurrency, profile
                            )
                            results.append(summary)
                            key = dict(profile=profile, prompt_tokens=length, concurrency=concurrency)
                            for row in rows:
                                trace.write(json.dumps({**key, **row}) + "\n")
                            for sample in samples:
                                mem.write(json.dumps({**key, **sample}) + "\n")
                            print(profile, length, concurrency, summary["successful"], "ok", flush=True)
        with (temp / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        manifest = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            server=server,
            client_platform=platform.platform(),
            python=platform.python_version(),
            settings={k: v for k, v in vars(args).items() if k not in ("out", "url")},
            artifacts={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in temp.iterdir()},
        )
        (temp / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temp.rename(args.out)
        return sum(r["errors"] for r in results)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--lengths", type=int, nargs="+", default=[16, 128])
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    p.add_argument(
        "--profiles", choices=["sustained", "burst"], nargs="+", default=["sustained", "burst"]
    )
    p.add_argument("--output-tokens", type=int, default=16)
    p.add_argument("--requests", type=int, default=12)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--burst-gap", type=float, default=0.25)
    p.add_argument("--timeout", type=float, default=90)
    p.add_argument("--ttft-slo", type=float, default=2)
    p.add_argument("--e2e-slo", type=float, default=10)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument(
        "--gpu-index", type=int, help="sample device-wide memory on the co-located client host"
    )
    args = p.parse_args()
    if asyncio.run(benchmark(args)):
        raise SystemExit("benchmark recorded failed requests")


if __name__ == "__main__":
    main()
