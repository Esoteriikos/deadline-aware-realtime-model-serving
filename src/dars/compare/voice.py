"""Voice sessions on one GPU: slack scheduling against first come, first served.

Both sides use the same loaded models, the same recordings and the same start
times. The baseline runs requests in arrival order, never rejects one, and
lets an interrupted reply run to its end; vLLM still batches for it.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable
from itertools import cycle, islice
from typing import Any

from dars.compare.common import percentile
from dars.gateway import Gateway
from dars.recording import Recording, Replay, replay
from dars.scheduler import Scheduler
from dars.trace import Trace
from dars.workers.base import Worker

COLUMNS = [
    "scheduler",
    "sessions",
    "turns",
    "missed %",
    "first audio p50 ms",
    "first audio p95 ms",
    "barge-in p50 ms",
    "barge-in p95 ms",
    "gap per turn ms",
]


def make_scheduler(kind: str, workers: list[Worker]) -> Scheduler:
    ours = kind == "slack"
    for w in workers:
        if hasattr(w, "use_deadlines"):
            w.use_deadlines = ours
    return Scheduler(
        workers,
        order="slack" if ours else "fifo",
        admission=ours,
        honor_cancel=ours,
        own_workers=False,
    )


def summarize(replays: list[Replay]) -> dict[str, Any]:
    """One table row. A turn is missed when its first audio is late or never comes.

    A turn interrupted in silence counts as missed if its deadline had passed.
    If not, it is left out, since nobody can say whether it would have been late.
    """
    turns = missed = 0
    first_audio: list[float] = []
    barge_in: list[float] = []
    gaps: list[float] = []
    for r in replays:
        by_kind: dict[str, dict[str, dict[str, Any]]] = {}
        for e in r.events:
            if "turn" in e.detail:
                by_kind.setdefault(e.kind, {})[e.detail["turn"]] = {**e.detail, "t": e.t}
        heard, stopped = by_kind.get("first_audio", {}), by_kind.get("barge_in", {})
        for turn, begun in by_kind.get("turn_start", {}).items():
            if turn in heard:
                first_audio.append(heard[turn]["from_turn_start_ms"])
            elif turn in stopped:
                silent_ms = (stopped[turn]["t"] - begun["t"]) * 1000 - stopped[turn]["latency_ms"]
                if silent_ms < begun["deadline_ms"]:
                    continue
            turns += 1
            missed += not (turn in heard and heard[turn]["met"])
        barge_in += [d["latency_ms"] for d in stopped.values()]
        gaps += [d["gap_ms"] for d in by_kind.get("playback_end", {}).values()]
    return {
        "turns": turns,
        "missed %": round(100 * missed / turns, 1) if turns else None,
        "first audio p50 ms": percentile(first_audio, 0.5),
        "first audio p95 ms": percentile(first_audio, 0.95),
        "barge-in p50 ms": percentile(barge_in, 0.5),
        "barge-in p95 ms": percentile(barge_in, 0.95),
        "gap per turn ms": round(sum(gaps) / len(gaps), 1) if gaps else None,
    }


async def run_cell(
    kind: str,
    workers: list[Worker],
    recordings: list[Recording],
    sessions: int,
    window_s: float,
    seed: int,
    speed: float = 1.0,
) -> tuple[list[Replay], Trace]:
    """``sessions`` replays, starting at random times within ``window_s``."""
    rng = random.Random(seed)
    starts = [rng.uniform(0, window_s) for _ in range(sessions)]
    async with Gateway(make_scheduler(kind, workers), port=0) as gateway:

        async def one(start: float, recording: Recording) -> Replay:
            await asyncio.sleep(start)
            return await replay(gateway.url, recording, speed=speed, timeout_s=180)

        chosen = islice(cycle(recordings), sessions)
        replays = await asyncio.gather(*map(one, starts, chosen))
        return list(replays), gateway.scheduler.trace


async def compare(
    workers: list[Worker],
    recordings: list[Recording],
    sessions: list[int],
    repeats: int = 3,
    window_s: float = 4.0,
    speed: float = 1.0,
    report: Callable[[dict[str, Any]], None] = lambda row: None,
) -> list[dict[str, Any]]:
    """Every session count under both schedulers, repeats pooled into one row."""
    for w in workers:
        await w.warmup()
    rows = []
    try:
        for n in sessions:
            pooled: dict[str, list[Replay]] = {"fifo": [], "slack": []}
            for repeat in range(repeats):
                # Alternate which side goes first, so drift does not favour one.
                order = ("fifo", "slack") if repeat % 2 == 0 else ("slack", "fifo")
                for kind in order:
                    replays, _ = await run_cell(
                        kind, workers, recordings, n, window_s, seed=repeat, speed=speed
                    )
                    pooled[kind] += replays
            for kind, replays in pooled.items():
                rows.append({"scheduler": kind, "sessions": n, **summarize(replays)})
                report(rows[-1])
    finally:
        for w in workers:
            await w.close()
    return rows
