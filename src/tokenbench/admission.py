import asyncio
from collections import deque
from time import monotonic


class Busy(Exception):
    pass


class Gate:
    """FIFO reservation of request slots and worst-case sequence tokens."""

    def __init__(self, settings):
        self.settings = settings
        self.condition = asyncio.Condition()
        self.queue = deque()
        self.active = self.reserved = 0

    def fits(self, size):
        return self.active < self.settings.slots and self.reserved + size <= self.settings.budget

    async def acquire(self, size):
        if size > self.settings.budget:
            raise ValueError("request exceeds token budget")
        start = monotonic()
        async with self.condition:
            if self.queue or not self.fits(size):
                if len(self.queue) >= self.settings.waiting:
                    raise Busy("queue_full")
                ticket = object()
                self.queue.append(ticket)
                try:
                    async with asyncio.timeout(self.settings.queue_seconds):
                        await self.condition.wait_for(
                            lambda: self.queue[0] is ticket and self.fits(size)
                        )
                except TimeoutError as exc:
                    raise Busy("queue_timeout") from exc
                finally:
                    self.queue.remove(ticket)
                    self.condition.notify_all()
            self.active += 1
            self.reserved += size
            return monotonic() - start

    async def release(self, size):
        async with self.condition:
            self.active -= 1
            self.reserved -= size
            self.condition.notify_all()
