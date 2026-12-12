from dataclasses import dataclass

import anyio
import httpx
import json
import torch
from transformers import AutoModelForCausalLM

from .assets import MODEL, REVISION


@dataclass
class Chunk:
    ids: list[int]
    reason: str | None = None


class HuggingFace:
    def __init__(self, settings, tokenizer):
        torch.set_num_threads(settings.cpu_threads)
        self.model = AutoModelForCausalLM.from_pretrained(
            settings.model_dir, local_files_only=True, trust_remote_code=False, dtype=torch.float32
        ).eval()
        self.eos = tokenizer.eos_token_id

    async def ready(self):
        return True

    async def close(self):
        pass

    async def stream(self, ids, request):
        past = None
        inputs = torch.tensor([ids], dtype=torch.long)
        generator = torch.Generator().manual_seed(request.seed)

        @torch.inference_mode()
        def step():
            result = self.model(input_ids=inputs, past_key_values=past, use_cache=True)
            logits = result.logits[0, -1, :].float()
            if request.temperature == 0:
                token = logits.argmax().item()
            else:
                probs = torch.softmax(logits / request.temperature, dim=-1)
                sorted_probs, order = probs.sort(descending=True)
                mask = sorted_probs.cumsum(0) - sorted_probs >= request.top_p
                sorted_probs.masked_fill_(mask, 0)
                token = order[torch.multinomial(sorted_probs, 1, generator=generator)].item()
            return token, result.past_key_values

        for index in range(request.max_tokens):
            token, past = await anyio.to_thread.run_sync(step)
            stop = token == self.eos and not request.ignore_eos
            reason = "stop" if stop else ("length" if index + 1 == request.max_tokens else None)
            yield Chunk([token], reason)
            if reason:
                return
            inputs = torch.tensor([[token]], dtype=torch.long)


class Vllm:
    """Forward token IDs to an independently scheduled vLLM engine."""

    def __init__(self, settings, tokenizer):
        self.client = httpx.AsyncClient(
            base_url=settings.upstream, timeout=httpx.Timeout(settings.deadline)
        )
        self.alias = MODEL + "@" + REVISION

    async def ready(self):
        try:
            response = await self.client.get("/v1/models", timeout=2)
            response.raise_for_status()
            return any(item["id"] == self.alias for item in response.json()["data"])
        except (httpx.HTTPError, KeyError, ValueError):
            return False

    async def close(self):
        await self.client.aclose()

    async def stream(self, ids, request):
        body = dict(
            model=self.alias,
            prompt=ids,
            stream=True,
            return_token_ids=True,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            seed=request.seed,
            ignore_eos=request.ignore_eos,
        )
        async with self.client.stream("POST", "/v1/completions", json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if "error" in obj:
                    raise RuntimeError("upstream generation error")
                for choice in obj.get("choices", []):
                    tokens = choice.get("token_ids") or []
                    reason = choice.get("finish_reason")
                    if choice.get("text") and not tokens:
                        raise RuntimeError("upstream omitted generated token IDs")
                    if reason not in (None, "stop", "length"):
                        raise RuntimeError("unexpected upstream finish reason")
                    if tokens or reason:
                        yield Chunk(tokens, reason)
                    if reason:
                        return
            raise RuntimeError("upstream ended without a finish reason")
