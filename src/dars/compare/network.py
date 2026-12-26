"""Voice and robot sessions over worse and worse networks.

Voice rows vary how far ahead of playback the gateway sends audio: a longer
lead hides more jitter and leaves more to throw away after an interruption.
Robot rows compare one action per call, early planning, and early planning
with budgets that leave the network out.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from dars.client import Connection
from dars.compare.common import percentile
from dars.compare.robot import PaddedWorker, summarize
from dars.compare.voice import VARIANTS, make_scheduler
from dars.compare.voice import summarize as summarize_voice
from dars.gateway import Gateway
from dars.network import PROFILES, Link
from dars.protocol import StartOptions
from dars.recording import Recording, Replay, replay
from dars.robot.arm import ReachArm
from dars.robot.loop import EpisodeResult, run_episode
from dars.scheduler import Scheduler
from dars.workers.base import Worker

VOICE_COLUMNS = [
    "network",
    "audio lead ms",
    "turns",
    "missed %",
    "silence p50 ms",
    "silence p95 ms",
    "gap per turn ms",
    "left after barge-in p50 ms",
]
ROBOT_COLUMNS = [
    "network",
    "planning",
    "network p50 ms",
    "episodes",
    "success %",
    "on target %",
    "mean error cm",
    "safe stops",
    "stopped %",
    "held %",
    "late ticks %",
]
ROBOT_VARIANTS: dict[str, dict[str, Any]] = {
    "one action per call": {"planning": "single"},
    "early": {"planning": "early"},
    "early, network not counted": {"planning": "early", "count_network": False},
}


async def compare_voice(
    workers: list[Worker],
    recordings: list[Recording],
    networks: list[str],
    leads_ms: list[int],
    repeats: int = 3,
    report: Callable[[dict[str, Any]], None] = lambda row: None,
) -> list[dict[str, Any]]:
    for w in workers:
        await w.warmup()
    rows = []
    try:
        for network in networks:
            for lead in leads_ms:
                replays: list[Replay] = []
                scheduler = make_scheduler(VARIANTS["deadlines"], workers)
                async with Gateway(scheduler, port=0) as gateway:
                    for repeat in range(repeats):
                        for recording in recordings:
                            chosen = Recording(deepcopy(recording.options), recording.frames)
                            chosen.options.options["audio_lead_ms"] = lead
                            async with Link(gateway.url, PROFILES[network], seed=repeat) as link:
                                replays.append(await replay(link.url, chosen))
                heard = [h for r in replays for h in r.heard.values()]
                silence = [h.silence_ms for h in heard if h.silence_ms is not None]
                left = [h.left_ms for h in heard if h.left_ms is not None]
                row = summarize_voice(replays)
                rows.append(
                    {
                        "network": network,
                        "audio lead ms": lead,
                        "turns": row["turns"],
                        "missed %": row["missed %"],
                        "silence p50 ms": percentile(silence, 0.5),
                        "silence p95 ms": percentile(silence, 0.95),
                        "gap per turn ms": percentile(
                            [sum(h.gap_ms for h in heard) / len(heard)], 0
                        )
                        if heard
                        else None,
                        "left after barge-in p50 ms": percentile(left, 0.5),
                    }
                )
                report(rows[-1])
    finally:
        for w in workers:
            await w.close()
    return rows


async def compare_robot(
    planners: list[Worker],
    networks: list[str],
    episodes: int = 20,
    seconds: float = 8.0,
    latency_ms: float = 0.0,
    task: str = "Reach the red target.",
    cameras: bool = True,
    scene: bool = False,
    report: Callable[[dict[str, Any]], None] = lambda row: None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Camera frames cross the link even for a planner that does not look at them."""
    lanes = [(PaddedWorker(p), ReachArm()) for p in planners]
    for worker, _ in lanes:
        worker.latency_s = latency_ms / 1000.0
        await worker.warmup()
    rows, details = [], []
    try:
        for network in networks:
            for name, variant in ROBOT_VARIANTS.items():
                seeds = iter(range(episodes))

                async def lane(
                    worker: PaddedWorker,
                    arm: ReachArm,
                    network=network,
                    variant=variant,
                    seeds=seeds,
                ) -> list[EpisodeResult]:
                    out = []
                    options = StartOptions(mode="robot", options={"task": task})
                    async with Gateway(Scheduler([worker], own_workers=False), port=0) as g:
                        for seed in seeds:
                            async with (
                                Link(g.url, PROFILES[network], seed=seed) as link,
                                Connection(link.url, options) as c,
                            ):
                                episode = run_episode(
                                    c, arm, seed, seconds, cameras=cameras, scene=scene, **variant
                                )
                                out.append(await episode)
                    return out

                results = [r for rs in await asyncio.gather(*(lane(*x) for x in lanes)) for r in rs]
                rows.append({"network": network, "planning": name, **summarize(results)})
                details += [{"network": network, "variant": name, **r.to_dict()} for r in results]
                report(rows[-1])
    finally:
        for worker, arm in lanes:
            arm.close()
            await worker.close()
    return rows, details
