import hmac
import json
import logging
from contextlib import aclosing, asynccontextmanager
from time import perf_counter
from uuid import uuid4

import anyio
import psutil
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoTokenizer

from .admission import Busy, Gate
from .assets import MODEL, REVISION, verify
from .backends import HuggingFace, Vllm
from .metrics import Metrics
from .settings import Settings

logger = logging.getLogger("tokenbench")


class Generation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    prompt: str | list[int] = Field(min_length=1, max_length=16384)
    max_tokens: int = Field(default=32, ge=1, le=1024)
    temperature: float = Field(default=0, ge=0, le=2)
    top_p: float = Field(default=1, gt=0, le=1)
    seed: int = Field(default=17, ge=0, le=2**31 - 1)
    ignore_eos: bool = False


class TokenStream(Response):
    media_type = "text/event-stream"

    def __init__(self, service, args, ids, start, queued):
        super().__init__(headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        del self.headers["content-length"]
        self.service, self.args, self.ids = service, args, ids
        self.start, self.queued = start, queued

    async def __call__(self, scope, receive, send):
        s, args, ids = self.service, self.args, self.ids
        outcome = "cancelled"
        request_id = uuid4().hex

        async def emit(kind, **fields):
            data = json.dumps(fields, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
            await send(
                {
                    "type": "http.response.body",
                    "body": f"event: {kind}\ndata: {data}\n\n".encode(),
                    "more_body": True,
                }
            )

        async def watch(cancel):
            while True:
                if (await receive())["type"] == "http.disconnect":
                    cancel.cancel()
                    return

        async def generate():
            nonlocal outcome
            generated, previous, prev_count = [], None, 0
            await emit("start", id=request_id, prompt_tokens=len(ids), queue_seconds=self.queued)
            async with aclosing(s.engine.stream(ids, args)) as stream:
                async for chunk in stream:
                    if len(generated) + len(chunk.ids) > args.max_tokens:
                        raise RuntimeError("backend exceeded generation budget")
                    if chunk.ids:
                        now = perf_counter()
                        if previous is None:
                            s.metrics.first.observe(now - self.start)
                        elif prev_count == len(chunk.ids) == 1:
                            s.metrics.gap.observe(now - previous)
                        previous, prev_count = now, len(chunk.ids)
                        generated.extend(chunk.ids)
                        text = s.tokenizer.decode(
                            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
                        )
                        await emit("token", ids=chunk.ids, text=text.rstrip("\ufffd"))
                        s.metrics.tokens.inc(len(chunk.ids))
                    if chunk.reason:
                        await emit(
                            "done",
                            id=request_id,
                            completion_tokens=len(generated),
                            finish_reason=chunk.reason,
                            text=s.tokenizer.decode(
                                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
                            ),
                        )
                        outcome = "ok"
                        return
            raise RuntimeError("backend ended without terminal event")

        try:
            await send({"type": "http.response.start", "status": 200, "headers": self.raw_headers})
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(watch, tasks.cancel_scope)
                try:
                    with anyio.fail_after(max(0.001, s.config.deadline - (perf_counter() - self.start))):
                        await generate()
                except TimeoutError:
                    outcome = "deadline"
                    with anyio.move_on_after(1):
                        await emit("error", id=request_id, code=outcome)
                except Exception:
                    outcome = "backend_error"
                    logger.exception("generation failed id=%s", request_id)
                    with anyio.move_on_after(1):
                        await emit("error", id=request_id, code=outcome)
                with anyio.move_on_after(1):
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
                tasks.cancel_scope.cancel()
        finally:
            with anyio.CancelScope(shield=True):
                await s.gate.release(len(ids) + args.max_tokens)
            s.metrics.requests.labels(outcome).inc()
            s.metrics.elapsed.observe(perf_counter() - self.start)


def create_app(config=None, factory=None, tokenizer=None):
    config = config or Settings.load()
    gate = Gate(config)
    process = psutil.Process()

    @asynccontextmanager
    async def lifespan(app):
        s = app.state
        s.config, s.gate = config, gate
        s.metrics = Metrics(gate, lambda: process.memory_info().rss)
        if tokenizer is None:
            verify(config.model_dir)
        s.tokenizer = tokenizer or AutoTokenizer.from_pretrained(config.model_dir, local_files_only=True)
        s.engine = (factory or (HuggingFace if config.backend == "hf" else Vllm))(config, s.tokenizer)
        try:
            yield
        finally:
            await s.engine.close()

    app = FastAPI(title="Tokenbench", version="1.0.0", lifespan=lifespan)

    def authorize(authorization: str = Header(default="")):
        if config.api_key and not hmac.compare_digest(
            authorization.encode(), ("Bearer " + config.api_key).encode()
        ):
            raise HTTPException(401, "invalid bearer token")

    @app.get("/live")
    async def live():
        return {"alive": True}

    @app.get("/ready")
    async def ready():
        if not await app.state.engine.ready():
            raise HTTPException(503, "backend unavailable or model alias mismatch")
        return {"ready": True}

    @app.get("/v1/status", dependencies=[Depends(authorize)])
    async def status():
        return dict(
            backend=config.backend,
            model=MODEL,
            revision=REVISION,
            context=config.context,
            slots=config.slots,
            token_budget=config.budget,
            max_waiting=config.waiting,
            queue_seconds=config.queue_seconds,
            deadline=config.deadline,
            cpu_threads=config.cpu_threads,
            rss_bytes=process.memory_info().rss,
            active=gate.active,
            waiting=len(gate.queue),
        )

    @app.get("/metrics")
    async def metrics():
        return Response(
            generate_latest(app.state.metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
        )

    @app.post("/v1/generate", dependencies=[Depends(authorize)], response_class=TokenStream)
    async def generate(args: Generation):
        start = perf_counter()
        tok = app.state.tokenizer
        ids = (
            tok.encode(args.prompt, add_special_tokens=False)
            if isinstance(args.prompt, str)
            else args.prompt
        )
        if (
            not ids
            or len(ids) + args.max_tokens > config.context
            or min(ids) < 0
            or max(ids) >= len(tok)
        ):
            raise HTTPException(422, "invalid token ID or context budget exceeded")
        try:
            wait = await gate.acquire(len(ids) + args.max_tokens)
        except Busy as exc:
            app.state.metrics.requests.labels(str(exc)).inc()
            raise HTTPException(429, str(exc), headers={"Retry-After": "1"}) from exc
        app.state.metrics.wait.observe(wait)
        return TokenStream(app.state, args, ids, start, wait)

    return app


app = create_app()
