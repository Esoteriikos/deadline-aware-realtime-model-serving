"""Robot control as the policy gets slower, under three ways of using its plans.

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
from dars.robot.loop import PLANNING, EpisodeResult, Planning, run_episode
from dars.scheduler import Scheduler
from dars.workers.base import CancelToken, Worker

COLUMNS = [
    "planning",
    "set latency ms",
    "measured p50 ms",
    "episodes",
    "success %",
    "on target %",
    "mean error cm",
    "safe stops",
    "stopped %",
    "held %",
    "late ticks %",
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
    planners: list[Worker],
    latencies_ms: list[float],
    episodes: int = 20,
    seconds: float = 8.0,
    task: str = "Reach the red target.",
    cameras: bool = True,
    report: Callable[[dict[str, Any]], None] = lambda row: None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Table rows, and every episode behind them.

    Each planner serves one episode at a time. With several planners that many
    episodes run side by side, which only suits planners that do not share a GPU.
    """
    lanes = [(PaddedWorker(p), ReachArm()) for p in planners]
    for worker, _ in lanes:
        await worker.warmup()
    rows, details = [], []
    try:
        for latency in latencies_ms:
            for planning in PLANNING:
                seeds = iter(range(episodes))

                async def lane(
                    worker: PaddedWorker, arm: ReachArm, planning: Planning = planning, seeds=seeds
                ) -> list[EpisodeResult]:
                    out = []
                    options = StartOptions(mode="robot", options={"task": task})
                    async with Gateway(Scheduler([worker], own_workers=False), port=0) as g:
                        for seed in seeds:
                            async with Connection(g.url, options) as c:
                                episode = run_episode(
                                    c,
                                    arm,
                                    seed,
                                    seconds,
                                    planning=planning,
                                    cameras=cameras,
                                    scene=not cameras,
                                )
                                out.append(await episode)
                    return out

                for worker, _ in lanes:
                    worker.latency_s, worker.measured = latency / 1000.0, []
                results = [r for rs in await asyncio.gather(*(lane(*x) for x in lanes)) for r in rs]
                measured = [m * 1000 for worker, _ in lanes for m in worker.measured]
                rows.append(
                    {
                        "planning": PLANNING[planning],
                        "set latency ms": latency,
                        "measured p50 ms": percentile(measured, 0.5),
                        **summarize(results),
                    }
                )
                details += [{"latency_ms": latency, **r.to_dict()} for r in results]
                report(rows[-1])
    finally:
        for worker, arm in lanes:
            arm.close()
            await worker.close()
    return rows, details


def summarize(results: list[EpisodeResult]) -> dict[str, Any]:
    n = len(results)
    ticks = sum(r.ticks for r in results)
    network = [r.network_ms for r in results if r.network_ms is not None]
    return {
        "episodes": n,
        "success %": round(100 * sum(r.success for r in results) / n, 1),
        "on target %": round(100 * sum(r.on_target for r in results) / n, 1),
        "mean error cm": round(100 * sum(r.mean_error_m for r in results) / n, 2),
        "safe stops": sum(r.safe_stops for r in results),
        "stopped %": round(100 * sum(r.stopped_ticks for r in results) / ticks, 1),
        "held %": round(100 * sum(r.held_ticks for r in results) / ticks, 1),
        "late ticks %": round(100 * sum(r.late_ticks for r in results) / ticks, 1),
        "network p50 ms": percentile(network, 0.5),
    }
