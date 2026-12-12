from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60)


class Metrics:
    def __init__(self, gate, rss):
        self.registry = registry = CollectorRegistry()
        self.requests = Counter("tb_requests", "Terminal outcomes", ["outcome"], registry=registry)
        self.tokens = Counter(
            "tb_generated_tokens", "Generated tokens delivered to response code", registry=registry
        )
        self.first = Histogram(
            "tb_ttft_seconds",
            "Handler entry through first engine token",
            buckets=BUCKETS,
            registry=registry,
        )
        self.gap = Histogram(
            "tb_itl_seconds",
            "Intervals between consecutive singleton engine chunks",
            buckets=BUCKETS,
            registry=registry,
        )
        self.wait = Histogram(
            "tb_queue_seconds", "Time to successful admission", buckets=BUCKETS, registry=registry
        )
        self.elapsed = Histogram(
            "tb_request_seconds",
            "Admitted request duration including queue and send",
            buckets=BUCKETS,
            registry=registry,
        )
        for name, desc, function in [
            ("tb_active", "Admitted requests", lambda: gate.active),
            ("tb_waiting", "Requests waiting for admission", lambda: len(gate.queue)),
            ("tb_reserved_tokens", "Reserved prompt and output tokens", lambda: gate.reserved),
            ("tb_gateway_rss_bytes", "Gateway process RSS including embedded HF weights", rss),
        ]:
            Gauge(name, desc, registry=registry).set_function(function)
