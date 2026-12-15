# Tokenbench

Tokenbench serves open-weight language models behind a bounded FastAPI gateway and measures latency from a streaming client's point of view. The reference model is HuggingFaceTB/SmolLM2-135M-Instruct.

**[Release v1.0.0](https://github.com/heytt-satra/tokenbench-inference/releases/tag/v1.0.0)** · [Release build](https://github.com/heytt-satra/tokenbench-inference/actions/runs/49456527512) · [Python wheel](https://github.com/heytt-satra/tokenbench-inference/releases/download/v1.0.0/tokenbench_inference-1.0.0-py3-none-any.whl) · [Container digest](https://github.com/heytt-satra/tokenbench-inference/releases/download/v1.0.0/image.txt) · [Wheel and digest checksums](https://github.com/heytt-satra/tokenbench-inference/releases/download/v1.0.0/SHA256SUMS)

## Verified v1.0.0 hosted benchmark

On December 15, 2026, the released CPU image completed **96 of 96 measured requests** and generated **1,152 output tokens**. For sustained 16-token prompts, raising concurrency from one to two increased throughput from 13.73 to 20.24 tokens/s. For 128-token prompts, the same change raised throughput by 16% and increased p95 time to first token from 599 ms to 1,041 ms. [Hosted run](https://github.com/heytt-satra/tokenbench-inference/actions/runs/49457850776) · [Download the verified results ZIP](https://github.com/heytt-satra/tokenbench-inference/releases/download/v1.0.0/Tokenbench-v1.0.0-hosted-cpu.zip)

The GitHub-hosted Ubuntu 24.04 runner exposed two AMD EPYC 7763 vCPUs. The client and FastAPI service ran in the same container with two PyTorch CPU threads, two request slots, PyTorch 2.8.0+cpu and Transformers 4.56.2. Each row covers 12 requests with 12 output tokens per request. Burst throughput includes the 250 ms pause between waves. With only 12 requests per row, the tail measurements describe this run and can vary on another runner.

| Traffic | Prompt tokens | Concurrency | Output tok/s | p95 TTFT (ms) | p95 ITL (ms) | p95 end-to-end (ms) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sustained | 16 | 1 | 13.73 | 349.4 | 110.7 | 1,159.5 | 880.2 |
| Sustained | 16 | 2 | 20.24 | 313.6 | 101.5 | 1,324.0 | 897.6 |
| Sustained | 128 | 1 | 10.43 | 598.9 | 63.8 | 1,251.4 | 934.8 |
| Sustained | 128 | 2 | 12.10 | 1,040.7 | 122.5 | 2,190.9 | 1,007.1 |
| Burst | 16 | 1 | 12.75 | 177.2 | 60.1 | 804.6 | 880.2 |
| Burst | 16 | 2 | 17.19 | 411.6 | 86.7 | 1,271.0 | 897.8 |
| Burst | 128 | 1 | 8.70 | 619.7 | 63.5 | 1,222.1 | 983.0 |
| Burst | 128 | 2 | 10.91 | 1,164.8 | 108.0 | 2,136.7 | 1,059.3 |

The workflow checked the live container against the released digest. Independent checks of the downloaded archive reproduced the reported percentiles from client timestamps, throughput from token totals and elapsed time, and peak RSS from memory samples. All 1,056 inter-token intervals were observable. Prometheus counted 99 successful requests and 1,208 generated tokens including two warmups and the separate 32-token completion. The service finished with zero active requests and zero reserved tokens.

**Image** `ghcr.io/heytt-satra/tokenbench-inference@sha256:b35cc63981e52c306d4c5ad855f47555a327230a5b47c0171a4784208436d493`

**Results ZIP SHA-256** `73f943173942d1df4e06933e4d1f89b7801b2d76ae6eb99c6d16feed8c7d2710`

To check the archived measurements from a signed-in checkout with GitHub CLI and Python 3.11+, use a fresh output directory.

```sh
gh release download v1.0.0 -p Tokenbench-v1.0.0-hosted-cpu.zip
python -m zipfile -e Tokenbench-v1.0.0-hosted-cpu.zip runs/hosted-v1
python ops/verify_benchmark.py runs/hosted-v1/benchmark
```

## Build journal

1. Create the private repository and define the model, dependency and release contracts. Pin the reference snapshot and verify every inference asset before loading it.
2. Implement FIFO slot and token reservations, queue deadlines, per-request KV caching and seeded sampling in PyTorch, and a streaming vLLM token-ID adapter.
3. Add streaming generation, readiness, optional bearer authentication, disconnect cleanup, bounded deadlines and Prometheus metrics for outcomes, latency, queue depth, reservations and process memory.
4. Add fixed-length seeded workloads, excluded warmups, sustained workers and burst waves. Retain raw arrivals, unresolved token intervals, memory samples, latency percentiles, throughput and SLO-qualified goodput.
5. Add protocol and failure-path tests, a non-root offline Docker runtime, a pinned GPU Compose profile, three Prometheus alerts and eight provisioned Grafana panels.
6. Deploy the stack on ephemeral GitHub runners, test the dashboard against live scrapes, gate releases on real generation, publish the GHCR digest and wheel, and provide an on-demand inference and benchmark workflow.
7. Run the real CUDA backend on an RTX 4050 across eight cells, retain all 96 requests and sampled device memory, and record the separate CPU overload run. Confirm client disconnect cleanup on both live engines and provision vLLM scheduler, preemption and KV-cache telemetry.
8. Preserve captured bytes across Git checkouts and verify artifact hashes, request identities by index, token totals, failure counts and reported throughput before publishing benchmarks.
9. Tag [the tested commit](https://github.com/heytt-satra/tokenbench-inference/commit/9bd72bf6094393c40d3beb550fc550a7ac08b735) as v1.0.0, publish the image and wheel, and check both release files against SHA256SUMS. The wheel's Python sources and model lock match the tagged checkout.
10. The first hosted job completed generation but Docker could not copy the results from the temporary filesystem. [The workflow fix](https://github.com/heytt-satra/tokenbench-inference/commit/caf99653774b0cf2cb966ac50646414455e38d95) reads files inside the running container and checks its image ID against the release digest.
11. Rerun the hosted job against the same v1.0.0 digest, verify all eight workload combinations, and attach the original Actions archive to the release. The downloaded release asset matched the Actions archive byte for byte.

## Run on GitHub

Open [Hosted inference and benchmark](https://github.com/heytt-satra/tokenbench-inference/actions/workflows/serve.yml) and select **Run workflow**. Use **main** for the workflow branch, set the release input to **v1.0.0** and enter a prompt. The workflow checks out the deployment configuration from the release tag and pulls the published image by digest. It starts the API, Prometheus and Grafana on a GitHub-hosted Linux runner, executes the prompt and a CPU benchmark, saves the outputs and tears down the stack. Dispatch inputs are visible to people who can view the workflow. Each run publishes a completion, request traces, memory samples, summary table, metrics snapshot, dashboard definition, CPU inventory, installed package list and image digest. Actions retains these artifacts for 30 days.

```sh
gh workflow run serve.yml --ref main -f release=v1.0.0 -f prompt="Explain how a KV cache changes decoding."
gh run list --workflow serve.yml
gh run download RUN_ID --dir runs/hosted
```

GitHub hosts the service for the duration of the job. For interactive HTTP access, run the same release locally or on a Docker host. The CPU image includes the pinned weights, tokenizer and model license. Runtime inference works offline. [Release assets](https://github.com/heytt-satra/tokenbench-inference/releases) · [Model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)

## Start the service locally

From the repository root, Docker Compose brings up the API on loopback port 8000, Prometheus on 9090 and a provisioned, read-only Grafana viewer on 3000. The initial build needs network access to fetch the dependencies and verified weights.

```sh
docker compose up -d --build
python ops/verify_stack.py
docker compose exec -T api python -m tokenbench.client --prompt "The capital of France is" --max-tokens 12
docker compose down
```

To replay the released image, authenticate Docker to GHCR with package-read access, download `image.txt` from the release, set `TOKENBENCH_IMAGE` to its entire contents and run `docker compose up -d --no-build` from that tag's checkout. The three services bind to loopback. The gateway supports a bearer key through `TB_API_KEY`; set it before starting Compose and pass it as an Authorization header on inference and status requests. Health and Prometheus endpoints are intended for the private service network. Public ingress requires a TLS and access-control layer.

For a Linux NVIDIA host with the NVIDIA Container Toolkit and a GPU-capable Docker Compose version, use the GPU overlay. The init service copies the verified weights into a named volume. vLLM receives token IDs on the private network, continuously batches requests and owns the GPU KV cache. The gateway uses the same tokenizer.

```sh
docker compose build api
docker compose -f compose.yaml -f compose.gpu.yaml up -d
python ops/verify_stack.py
docker compose -f compose.yaml -f compose.gpu.yaml down
```

For a Python development checkout, use Python 3.11–3.13 in an activated virtual environment.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
tokenbench-fetch model
python -m pytest -q
ruff check src tests ops
uvicorn tokenbench.api:app --host 127.0.0.1 --port 8000
```

## Request and execution contract

`POST /v1/generate` accepts text or token IDs, a completion limit, temperature, top-p, seed and an EOS policy. The endpoint is a raw completion API. For conversational prompts, apply the model's chat template before submitting. The caller can render partial text from each server-sent event.

```sh
curl -N http://127.0.0.1:8000/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A cache is useful because","max_tokens":20,"temperature":0,"seed":17}'
```

| Event or outcome | Client contract |
| --- | --- |
| `start` | Includes request ID, actual prompt length and admission wait in seconds. |
| `token` | Contains newly generated token IDs and the cumulative decoded completion text. Replace the displayed text with the new snapshot. A chunk can contain more than one ID. |
| `done` | Includes canonical final text, completion token count and finish reason, either stop or length. A successful request requires this event. |
| `error` or incomplete stream | Treat the generation as failed. After streaming begins the HTTP status is already 200. |
| HTTP 422 / 429 | Invalid request or context overflow yields 422. Full queues and expired queue deadlines yield 429 with Retry-After. A cancelled client releases its reservation. |

One gateway process owns a FIFO queue, an active-sequence limit and a token budget. Admission reserves the prompt plus the maximum possible completion. A large head-of-line request can delay smaller ones. This is deliberate FIFO fairness. Use one Uvicorn worker per gateway replica. Additional workers would each own an independent budget. Scale horizontally with an explicit per-engine capacity allocation.

The Hugging Face backend runs PyTorch in inference mode, prefills the prompt once, then reuses the per-request KV cache on successive decode steps. Greedy decoding and seeded temperature/top-p sampling are supported. CPU requests can overlap, with model calls outside the event loop. The vLLM adapter streams actual generated token IDs and checks the pinned model alias during readiness. Cancelling its HTTP stream closes the upstream request. The benchmark pins greedy decoding and ignores EOS so every workload cell has a comparable generation length. [vLLM request protocol at the tested version](https://github.com/vllm-project/vllm/blob/v0.13.0/vllm/entrypoints/openai/protocol.py)

| Setting | Default | Effect |
| --- | ---: | --- |
| `TB_BACKEND`, `TB_MODEL_DIR` | hf, model | Select embedded CPU or vllm. The image uses /opt/model. |
| `TB_UPSTREAM` | http://127.0.0.1:8001 | Private vLLM base URL when using that backend. |
| `TB_CONTEXT` | 512 | Maximum prompt plus completion tokens, also bounded by the model. Align with the engine's maximum. |
| `TB_SLOTS`, `TB_BUDGET` | 2, 1024 | Active request and token reservation limits. GPU overlay uses four slots. |
| `TB_WAITING`, `TB_QUEUE_SECONDS` | 8, 5 | Maximum queued requests and wait time. |
| `TB_DEADLINE` | 60 s | Request deadline including queue time. An in-flight CPU kernel finishes before its reservation is released. |
| `TB_CPU_THREADS` | 2 | CPU intra-op threads for the embedded model. |

Environment variables configure gateway processes. For Compose values outside its environment mapping, add them under `services.api.environment` in an override file. The model and tokenizer are identified by a revision plus SHA-256 hashes. A model change requires updating the lock, reviewing context and token limits, updating the GPU alias and repeating the benchmark.

## Benchmark design

```sh
tokenbench-bench --url http://127.0.0.1:8000 --out runs/baseline \
  --lengths 16 128 --concurrency 1 4 --requests 12 --output-tokens 16 \
  --profiles sustained burst --warmups 1 --burst-gap 0.25
python ops/verify_benchmark.py runs/baseline
```

The harness generates seeded, synthetic prompts of exact token lengths and sends real HTTP requests. It excludes warmups from timing. Sustained workers immediately submit a new request when the previous one completes. Burst waves dispatch together, wait for the wave to finish and pause before the next. These are closed-loop workloads. An external arrival process that keeps sending during stalls can produce a different tail.

| Measure | Definition |
| --- | --- |
| Client TTFT | Time from request dispatch to the first event containing generated token IDs, including transport, queue and prefill. |
| Client ITL | Gap between consecutive singleton token events. Multi-token chunks retain exact counts; unresolved intervals are reported separately. Transport buffering can group arrivals. |
| End-to-end latency | Request dispatch through the terminal success event. Latency percentiles are conditional on successful requests; failures have separate rows and totals. |
| Output throughput | Successful generated tokens divided by the entire measured cell duration, including burst idle gaps. SLO goodput counts successful requests meeting both TTFT and end-to-end limits per second. |
| Memory | Sampled gateway RSS includes embedded CPU weights. With a separate vLLM engine it measures the gateway alone. On a co-located client, `--gpu-index 0` also samples device-wide VRAM via nvidia-smi. Sampled maxima can miss short peaks. |

Each run writes request-level JSONL, memory samples, a summary CSV and a checksummed manifest in a new directory. A cell with request failures still writes its evidence and the process exits nonzero. The supplied verifier recomputes hashes, counts, token totals and throughput. Twelve requests per cell are useful for functional and directional comparisons. Tail-latency commitments require longer runs, repeated trials and representative prompts on the target hardware.

## Measured GPU result

The reference GPU experiment used an RTX 4050 Laptop GPU with 6,141 MiB, driver 621.47, vLLM 0.13.0, PyTorch 2.9.0, FP16 and FlashAttention under WSL2. Both the Windows client and gateway ran on the same workstation. vLLM used eager execution, four maximum sequences, a 512-token context and a 0.55 GPU memory fraction. Prefix caching was disabled. The reference model had 134,515,008 parameters. All 96 requests across the eight measured cells completed with 16 output tokens each.

| Sustained profile | Parallel requests | Output tok/s | p95 TTFT | p95 ITL |
| --- | ---: | ---: | ---: | ---: |
| 16-token prompt | 1 | 37.4 | 130 ms | 33 ms |
| 16-token prompt | 4 | 131.0 | 214 ms | 36 ms |
| 128-token prompt | 1 | 33.2 | 184 ms | 39 ms |
| 128-token prompt | 4 | 114.7 | 281 ms | 37 ms |

For the shorter prompt, four simultaneous requests delivered 3.50× the throughput and raised p95 TTFT by 85 ms using unrounded measurements. Sampled device-wide memory peaked at 3,541 MiB. The separate Windows CPU stress run completed 30 of 32 requests. Two received HTTP 429 under four-way sustained load on the longer prompt. The CPU stress run used eight generated tokens, so its throughput is a separate experiment. [GPU raw traces and summaries](evidence/rtx4050) · [CPU overload evidence](evidence/windows-cpu)

## Monitoring, delivery and recovery

Prometheus scrapes every two seconds. The serving dashboard shows first-token latency, inter-token latency, tokens per second, RSS, active and waiting requests, outcomes, reserved tokens and admission wait. The GPU profile adds KV-cache utilization, scheduler counts and preemptions from the engine. The three alert rules cover unavailable scrapes, sustained admission rejections and slow first tokens. Alerts appear in Prometheus; configuring external notification destinations is an operator choice. [Monitoring configuration](ops)

Pushes and pull requests run the container build, Ruff, tests, trace verification and an actual Compose smoke test. CI checks Grafana's dashboard and datasource proxy, the Prometheus target and rules, streaming inference, cancellation and both load profiles. Version tags rerun the gates before publishing a non-root GHCR image, SBOM, build provenance, Python wheel, checksums and digest receipt. GitHub Actions authenticate with the job token. Images, Actions and reference weights are pinned. The Docker build uses the committed Linux package constraints.

For a release, bump the package version and tag the same commit with `vX.Y.Z`. For rollback, dispatch the hosted job with the previous release. Its archived digest selects the image and its Git tag selects the deployment configuration. For a failed job, inspect the first failing step, the saved metrics, per-request outcomes and Compose logs. A readiness failure on the GPU path warrants checking the engine model alias, driver, VRAM reservation and upstream reachability. A growing queue paired with high KV usage or preemptions calls for a lower admitted token budget or a measured increase in capacity.

## Technology inventory

| Layer | Technologies |
| --- | --- |
| Model serving | Python, PyTorch, Hugging Face Transformers and safetensors, vLLM, CUDA and FlashAttention |
| API and concurrency | FastAPI, Pydantic, Uvicorn, asyncio, AnyIO, HTTPX and server-sent events |
| Measurement | Python monotonic clocks, psutil, nvidia-smi, Prometheus histograms, Grafana, JSONL and CSV |
| Quality and delivery | pytest, Ruff, setuptools, pip, uv, Docker, Compose, BuildKit/Buildx, GitHub Actions, GHCR and GitHub Releases |

The [gateway](src/tokenbench/api.py), [admission controller](src/tokenbench/admission.py), [backends](src/tokenbench/backends.py), [benchmark](src/tokenbench/benchmark.py), [release workflow](.github/workflows/delivery.yml) and [hosted workflow](.github/workflows/serve.yml) are the main entry points.
