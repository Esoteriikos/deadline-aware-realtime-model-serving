"""Robot control as the policy gets slower, with and without action chunks.

Each policy call is padded to a set latency. A call that takes longer than
that by itself is reported at what it really took.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from dars.client import Connection
from dars.compare.common import percentile
from dars.gateway import Gateway
from dars.protocol import StartOptions
from dars.robot.arm import ReachArm
from dars.robot.loop import run_episode
from dars.scheduler import Scheduler
from dars.workers.base import CancelToken, Worker

COLUMNS = [
    "chunks",
    "set latency ms",
    "measured p50 ms",
    "episodes",
    "success %",
    "on target %",
    "mean error cm",
    "safe stops",
    "held %",
]


class PaddedWorker(Worker):
    """Delays each output of ``inner`` until ``latency_s`` has passed."""

    def __init__(self, inner: Worker) -> None:
        self.inner = inner
        self.name = inner.name
        self.latency_s = 0.0
        self.measured: list[float] = []

    async def warmup(self) -> None:
        await self.inner.warmup()

    async def close(self) -> None:
        await self.inner.close()

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        return max(self.latency_s, self.inner.estimate_step_seconds(inputs))

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        return self.inner.estimate_steps(inputs)

    async def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        began = time.perf_counter()
        async for out in self.inner.run(inputs, cancel):
            await asyncio.sleep(max(0.0, began + self.latency_s - time.perf_counter()))
            self.measured.append(time.perf_counter() - began)
            yield out
            began = time.perf_counter()


async def compare(
    policy: Worker,
    latencies_ms: list[float],
    episodes: int = 20,
    seconds: float = 8.0,
    task: str = "Reach the red target.",
    cameras: bool = True,
    arm: ReachArm | None = None,
    report: Callable[[dict[str, Any]], None] = lambda row: None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Table rows, and every episode behind them."""
    worker = PaddedWorker(policy)
    await worker.warmup()
    arm = arm or ReachArm()
    rows, details = [], []
    try:
        for latency in latencies_ms:
            for chunking in (False, True):
                worker.latency_s, worker.measured = latency / 1000.0, []
                results = []
                async with Gateway(Scheduler([worker], own_workers=False), port=0) as gateway:
                    for seed in range(episodes):
                        options = StartOptions(mode="robot", options={"task": task})
                        async with Connection(gateway.url, options) as c:
                            results.append(
                                await run_episode(
                                    c,
                                    arm,
                                    seed=seed,
                                    seconds=seconds,
                                    chunking=chunking,
                                    cameras=cameras,
                                )
                            )
                n = len(results)
                ticks = sum(r.ticks for r in results)
                rows.append(
                    {
                        "chunks": "yes" if chunking else "no",
                        "set latency ms": latency,
                        "measured p50 ms": percentile([m * 1000 for m in worker.measured], 0.5),
                        "episodes": n,
                        "success %": round(100 * sum(r.success for r in results) / n, 1),
                        "on target %": round(100 * sum(r.on_target for r in results) / n, 1),
                        "mean error cm": round(100 * sum(r.mean_error_m for r in results) / n, 2),
                        "safe stops": sum(r.safe_stops for r in results),
                        "held %": round(100 * sum(r.held_ticks for r in results) / ticks, 1),
                    }
                )
                details += [{"latency_ms": latency, **r.to_dict()} for r in results]
                report(rows[-1])
    finally:
        arm.close()
        await worker.close()
    return rows, details
