"""A poor network between a client and the gateway, as TCP would show it.

A :class:`Link` relays TCP connections. WebSockets run over TCP, so a lost
packet never reaches the application as a hole: everything behind it waits
until it has been sent again. That wait is what the relay adds.

- ``delay_ms``  one way, always there
- ``jitter_ms`` mean of an extra random delay per chunk, exponentially distributed
- ``loss``      chance per packet; costs a round trip if enough packets follow to
                reveal the gap, otherwise a retransmission timeout
- ``mbit``      capacity in each direction; queues build up when it is exceeded
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import random
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

PACKET = 1448  # bytes of payload in a full TCP segment
MIN_TIMEOUT_S = 0.2  # the smallest retransmission timeout on Linux
MAX_QUEUE_S = 0.5  # data waiting for the line before the sender is held back


@dataclass(frozen=True)
class Profile:
    delay_ms: float = 0.0
    jitter_ms: float = 0.0
    loss: float = 0.0
    mbit: float = 1000.0


PROFILES = {
    "local": Profile(),
    "wifi": Profile(delay_ms=5, jitter_ms=3, loss=0.001, mbit=50),
    "mobile": Profile(delay_ms=40, jitter_ms=15, loss=0.005, mbit=10),
    "congested": Profile(delay_ms=80, jitter_ms=40, loss=0.02, mbit=4),
    "very poor": Profile(delay_ms=150, jitter_ms=80, loss=0.05, mbit=1),
}


class Link:
    """``async with Link(gateway.url, profile) as link:`` then connect to ``link.url``."""

    def __init__(self, target_url: str, profile: Profile, seed: int = 0) -> None:
        target = urlsplit(target_url)
        self.host, self.port = target.hostname, target.port
        self.profile = profile
        self.random = random.Random(seed)
        self.server: asyncio.Server | None = None
        self.tasks: set[asyncio.Task[None]] = set()
        self.writers: set[asyncio.StreamWriter] = set()

    @property
    def url(self) -> str:
        assert self.server is not None, "link not started"
        return f"ws://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"

    async def __aenter__(self) -> Link:
        self.server = await asyncio.start_server(self._relay, "127.0.0.1", 0)
        return self

    async def __aexit__(self, *exc: object) -> None:
        assert self.server is not None
        self.server.close()
        self.cut()
        for task in list(self.tasks):
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    def cut(self) -> None:
        """Break every open connection. New ones are still accepted."""
        for writer in list(self.writers):
            writer.transport.abort()

    async def _relay(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self.tasks.add(task)
        self.writers.add(writer)
        try:
            far_reader, far_writer = await asyncio.open_connection(self.host, self.port)
            self.writers.add(far_writer)
            try:
                await asyncio.gather(
                    self._one_way(reader, far_writer), self._one_way(far_reader, writer)
                )
            finally:
                self.writers.discard(far_writer)
                far_writer.close()
        except OSError:
            pass  # either side went away; closing both tells the other
        finally:
            self.writers.discard(writer)
            writer.close()
            self.tasks.discard(task)

    async def _one_way(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        clock = time.perf_counter  # asyncio's own clock moves in 15 ms steps on Windows
        queue: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue()

        async def deliver() -> None:
            while True:
                arrives, data = await queue.get()
                while (left := arrives - clock()) > 0:  # a sleep may end a little early
                    await asyncio.sleep(left)
                if not data:
                    with contextlib.suppress(OSError):
                        writer.write_eof()
                    return
                writer.write(data)
                await writer.drain()

        delivery = asyncio.create_task(deliver())
        line_free = last = 0.0
        try:
            while not delivery.done():
                data = await reader.read(16384)
                now = clock()
                line_free = max(now, line_free) + len(data) * 8 / (self.profile.mbit * 1e6)
                last = max(last, line_free + self._extra(len(data)))  # TCP keeps the order
                queue.put_nowait((last, data))
                if not data:
                    break
                await asyncio.sleep(max(0.0, line_free - now - MAX_QUEUE_S))
            await delivery
        finally:
            delivery.cancel()

    def _extra(self, size: int) -> float:
        """Seconds between leaving the sender's queue and arriving."""
        p = self.profile
        seconds = p.delay_ms / 1000
        if p.jitter_ms:
            seconds += self.random.expovariate(1000 / p.jitter_ms)
        packets = math.ceil(size / PACKET)
        if self.random.random() < 1 - (1 - p.loss) ** packets:
            round_trip = 2 * p.delay_ms / 1000
            seconds += round_trip if packets > 3 else max(MIN_TIMEOUT_S, 1.5 * round_trip)
        return seconds
