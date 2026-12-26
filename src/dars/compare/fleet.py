"""Many robots sharing one policy: deadlines against first come, first served.

The robots run in processes of their own, so their physics and rendering do
not slow the gateway down. A plan is missed when it is late or never comes.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from typing import Any

from dars.client import Connection
from dars.clock import enable_precise_timing
from dars.compare.common import percentile
from dars.compare.robot import PaddedWorker, summarize
from dars.gateway import Gateway
from dars.protocol import StartOptions
from dars.robot.arm import ReachArm
from dars.robot.loop import EpisodeResult, run_episode
from dars.scheduler import Scheduler
from dars.trace import StageRecord
from dars.workers.base import Worker

COLUMNS = [
    "scheduler",
    "robots",
    "plans",
    "missed %",
    "plan p50 ms",
    "plan p95 ms",
    "success %",
    "on target %",
    "mean error cm",
    "safe stops",
    "stopped %",
    "held %",
    "late ticks %",
]
ARRIVAL_ORDER, DEADLINES = "arrival order", "deadlines"


async def drive(
    url: str, seeds: list[int], seconds: float, task: str, cameras: bool
) -> list[EpisodeResult]:
    """Run one robot per seed against ``url``, starting within a second of each other."""

    async def one(seed: int) -> EpisodeResult:
        arm = ReachArm()
        try:
            await asyncio.sleep(random.Random(seed).random())
            async with Connection(url, StartOptions(mode="robot", options={"task": task})) as c:
                return await run_episode(c, arm, seed, seconds, cameras=cameras, scene=not cameras)
        finally:
            arm.close()

    return list(await asyncio.gather(*map(one, seeds)))


def drive_in_process(*args: Any) -> list[EpisodeResult]:
    enable_precise_timing()
    return asyncio.run(drive(*args))


def summarize_plans(records: list[StageRecord]) -> dict[str, Any]:
    # A superseded or disconnected request was no longer wanted, so nobody missed it.
    asked = [r for r in records if r.outcome in ("done", "rejected", "failed")]
    took = [(r.ended - r.submitted) * 1000 for r in asked if r.outcome == "done"]
    missed = sum(not r.met for r in asked)
    return {
        "plans": len(asked),
        "missed %": round(100 * missed / len(asked), 1) if asked else None,
        "plan p50 ms": percentile(took, 0.5),
        "plan p95 ms": percentile(took, 0.95),
    }


async def compare(
    planner: Worker,
    robots: list[int],
    repeats: int = 3,
    latency_ms: float = 0.0,
    seconds: float = 10.0,
    task: str = "Reach the red target.",
    cameras: bool = True,
    processes: int = 4,
    report: Callable[[dict[str, Any]], None] = lambda row: None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A row per fleet size and scheduler. ``processes=0`` keeps the robots in this one."""
    worker = PaddedWorker(planner)
    worker.latency_s = latency_ms / 1000.0
    await worker.warmup()
    pool = ProcessPoolExecutor(processes, mp_context=get_context("spawn")) if processes else None
    loop = asyncio.get_running_loop()
    rows, details = [], []
    try:
        for n in robots:
            results: dict[str, list[EpisodeResult]] = {ARRIVAL_ORDER: [], DEADLINES: []}
            records: dict[str, list[StageRecord]] = {ARRIVAL_ORDER: [], DEADLINES: []}
            for repeat in range(repeats):
                names = [ARRIVAL_ORDER, DEADLINES]
                for name in names if repeat % 2 == 0 else reversed(names):
                    ours = name == DEADLINES
                    scheduler = Scheduler(
                        [worker],
                        order="slack" if ours else "fifo",
                        admission=ours,
                        honor_cancel=ours,
                        own_workers=False,
                    )
                    seeds = [1000 * repeat + i for i in range(n)]
                    async with Gateway(scheduler, port=0) as g:
                        if pool is None:
                            groups = [await drive(g.url, seeds, seconds, task, cameras)]
                        else:
                            shares = [s for k in range(processes) if (s := seeds[k::processes])]
                            groups = await asyncio.gather(
                                *(
                                    loop.run_in_executor(
                                        pool,
                                        partial(drive_in_process, g.url, s, seconds, task, cameras),
                                    )
                                    for s in shares
                                )
                            )
                    results[name] += [r for group in groups for r in group]
                    records[name] += scheduler.trace.records
            for name in results:
                row = {
                    "scheduler": name,
                    "robots": n,
                    **summarize_plans(records[name]),
                    **summarize(results[name]),
                }
                rows.append(row)
                details += [{"scheduler": name, "robots": n, **r.to_dict()} for r in results[name]]
                report(row)
    finally:
        if pool is not None:
            pool.shutdown()
        await worker.close()
    return rows, details
