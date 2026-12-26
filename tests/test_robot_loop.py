"""The control loop, gateway and scheduler together, with a policy double."""

from __future__ import annotations

import asyncio

import pytest

from dars.client import Connection
from dars.gateway import Gateway
from dars.protocol import StartOptions
from dars.scheduler import Scheduler
from dars.workers.base import Worker

pytest.importorskip("mujoco")

from dars.robot.arm import ReachArm  # noqa: E402
from dars.robot.expert import plan  # noqa: E402
from dars.robot.loop import run_episode  # noqa: E402


class ExpertPolicy(Worker):
    """Plans with inverse kinematics on the arm under test, after ``delay_s``."""

    name = "policy"

    def __init__(self, arm, delay_s: float, estimate_s: float = 0.0) -> None:
        self.arm, self.delay_s, self.estimate_s = arm, delay_s, estimate_s

    def estimate_step_seconds(self, inputs):
        return self.estimate_s

    def estimate_steps(self, inputs):
        return 1

    async def run(self, inputs, cancel):
        actions = plan(self.arm, 30)
        await asyncio.sleep(self.delay_s)
        yield {"actions": actions}


async def episode(delay_s: float, policy_type=ExpertPolicy, **kw):
    arm = ReachArm()
    policy = policy_type(arm, delay_s)
    async with Gateway(Scheduler([policy]), port=0) as g:
        async with Connection(g.url, StartOptions(mode="robot")) as c:
            result = await run_episode(c, arm, cameras=False, **kw)
        return result, g.scheduler.trace


async def test_chunks_track_better_than_one_action_per_call_at_the_same_latency():
    (chunked, trace), (single, _) = await asyncio.gather(
        episode(0.2, seconds=5), episode(0.2, seconds=5, chunking=False)
    )
    assert chunked.success and chunked.safe_stops == 0 and chunked.held_ticks == 0
    assert single.held_ticks > single.ticks / 2, "it waits on most ticks"
    assert chunked.on_target > single.on_target + 0.15
    assert chunked.mean_error_m < single.mean_error_m
    assert {r.stage for r in trace.records} == {"policy"}


class StallsOnce(ExpertPolicy):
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


def test_expert_reaches_the_target_on_every_seed():
    arm = ReachArm()
    for seed in range(20):
        arm.reset(seed)
        for _ in range(60):
            arm.command(plan(arm, 1)[0])
            arm.tick()
        assert arm.error < 0.02, seed
