"""The control loop, gateway and scheduler together, with a policy double."""

from __future__ import annotations

import asyncio

import pytest

from dars.client import Connection
from dars.gateway import Gateway
from dars.protocol import StartOptions
from dars.scheduler import Scheduler
from dars.trace import Trace

pytest.importorskip("mujoco")

from dars.robot.arm import ReachArm  # noqa: E402
from dars.robot.expert import IKPlanner, plan  # noqa: E402
from dars.robot.loop import run_episode  # noqa: E402


class DelayedIK(IKPlanner):
    def __init__(self, delay_s: float) -> None:
        super().__init__(steps=30)
        self.delay_s = delay_s

    async def run(self, inputs, cancel):
        async for out in super().run(inputs, cancel):
            await asyncio.sleep(self.delay_s)
            yield out


async def episode(delay_s: float, policy_type=DelayedIK, **kw):
    async with Gateway(Scheduler([policy_type(delay_s)]), port=0) as g:
        async with Connection(g.url, StartOptions(mode="robot")) as c:
            result = await run_episode(c, ReachArm(), cameras=False, scene=True, **kw)
        return result, g.scheduler.trace


async def test_chunks_and_early_planning_each_help_at_the_same_latency():
    (early, trace), (chunks, _), (single, _) = await asyncio.gather(
        *(episode(0.3, seconds=6, planning=p) for p in ("early", "chunks", "single"))
    )
    assert early.success and early.safe_stops == 0
    assert early.held_ticks < chunks.held_ticks
    assert chunks.safe_stops > 0, "it runs dry while it waits for the next plan"
    assert single.held_ticks + single.stopped_ticks > single.ticks / 2
    assert early.mean_error_m < chunks.mean_error_m < single.mean_error_m
    assert {r.stage for r in trace.records} == {"policy"}


class StallsOnce(DelayedIK):
    calls = 0

    async def run(self, inputs, cancel):
        self.calls += 1
        self.delay_s = 2.2 if self.calls == 2 else 0.05
        async for out in super().run(inputs, cancel):
            yield out


async def test_policy_that_stalls_causes_a_safe_stop_then_recovery():
    result, _ = await episode(0.0, StallsOnce, seconds=5)
    assert result.safe_stops == 1 and result.stopped_ticks > 0
    assert result.plans_refused >= 1
    assert result.plans_used > 2, "the arm resumed on fresh plans"
    assert result.success


async def test_trace_puts_plans_and_arm_error_on_one_clock():
    log = Trace()
    result, gateway_trace = await episode(0.1, seconds=2, log=log)
    (arm,) = log.events
    assert arm.kind == "arm" and len(arm.detail["error_m"]) == result.ticks
    assert set(arm.detail["modes"]) <= {"run", "hold", "stop"}
    assert [r.request_id for r in log.records] == [
        r.request_id for r in gateway_trace.records if r.outcome == "done"
    ]
    # The first request goes out on the first tick.
    assert abs(arm.t - log.records[0].submitted) < 0.05


async def test_slow_cameras_do_not_slow_the_control_loop():
    import time

    import numpy as np

    arm = ReachArm()

    def slow_render(data):
        time.sleep(0.2)
        return {"camera1": np.zeros((8, 8, 3), dtype=np.uint8)}

    arm._render = slow_render
    async with Gateway(Scheduler([DelayedIK(0.0)]), port=0) as g:
        async with Connection(g.url, StartOptions(mode="robot")) as c:
            began = time.perf_counter()
            result = await run_episode(c, arm, seconds=3, scene=True)
            took = time.perf_counter() - began
    arm.close()
    assert result.plans_used >= 1 and result.network_ms > 190
    assert took < 3.6, "0.2 s for the first picture, then real time"


def test_expert_reaches_the_target_on_every_seed():
    arm = ReachArm()
    for seed in range(20):
        arm.reset(seed)
        for _ in range(60):
            arm.command(plan(arm, 1)[0])
            arm.tick()
        assert arm.error < 0.02, seed
