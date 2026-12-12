# Tokenbench

Tokenbench serves open-weight language models behind a bounded FastAPI gateway and measures latency from a streaming client's point of view. The reference model is HuggingFaceTB/SmolLM2-135M-Instruct.

## Build journal

1. Create the private repository and define the model, dependency and release contracts. Pin the reference snapshot and verify every inference asset before loading it.
2. Implement FIFO slot and token reservations, queue deadlines, per-request KV caching and seeded sampling in PyTorch, and a streaming vLLM token-ID adapter.
3. Add streaming generation, readiness, optional bearer authentication, disconnect cleanup, bounded deadlines and Prometheus metrics for outcomes, latency, queue depth, reservations and process memory.
4. Add fixed-length seeded workloads, excluded warmups, sustained workers and burst waves. Retain raw arrivals, unresolved token intervals, memory samples, latency percentiles, throughput and SLO-qualified goodput.
5. Add protocol and failure-path tests, a non-root offline Docker runtime, a pinned GPU Compose profile, three Prometheus alerts and eight provisioned Grafana panels.
6. Deploy the stack on ephemeral GitHub runners, test the dashboard against live scrapes, gate releases on real generation, publish the GHCR digest and wheel, and provide an on-demand inference and benchmark workflow.
7. Run the real CUDA backend on an RTX 4050 across eight cells, retain all 96 requests and sampled device memory, and record the separate CPU overload run. Confirm client disconnect cleanup on both live engines and provision vLLM scheduler, preemption and KV-cache telemetry.
8. Preserve captured bytes across Git checkouts and verify artifact hashes, request identities by index, token totals, failure counts and reported throughput before publishing benchmarks.

## Run on GitHub

Select **Actions → Hosted inference and benchmark → Run workflow**, choose a published tag, and enter a prompt. The workflow boots the API, Prometheus and Grafana on a GitHub-hosted Linux runner, executes the prompt and a CPU benchmark, saves the outputs and tears down the stack. Dispatch inputs are visible to people who can view the workflow. Each run publishes a completion, request traces, memory samples, summary table, metrics snapshot, dashboard definition, CPU inventory, installed package list and image digest. Artifacts are retained for 30 days.

```sh
gh workflow run serve.yml -f release=v1.0.0 -f prompt="Explain how a KV cache changes decoding."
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
