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
