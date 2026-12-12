import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    backend: str = "hf"
    model_dir: Path = Path("model")
    upstream: str = "http://127.0.0.1:8001"
    context: int = 512
    slots: int = 2
    budget: int = 1024
    waiting: int = 8
    queue_seconds: float = 5.0
    deadline: float = 60.0
    cpu_threads: int = 2
    api_key: str = ""

    @classmethod
    def load(cls):
        defaults = cls()
        return cls(
            **{
                name: type(value)(os.getenv("TB_" + name.upper(), value))
                for name, value in vars(defaults).items()
            }
        )

    def __post_init__(self):
        if self.backend not in {"hf", "vllm"} or not 1 <= self.context <= 8192:
            raise ValueError("unsupported backend or context")
        if self.budget < self.context or min(self.slots, self.cpu_threads) < 1 or self.waiting < 0:
            raise ValueError("invalid admission or thread limits")
        if not 0 < self.queue_seconds <= self.deadline < 3600:
            raise ValueError("invalid queue or generation deadline")
