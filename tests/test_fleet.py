"""Many robots on one planner, and plans that expire in the queue."""

from __future__ import annotations

import asyncio

import pytest

from dars.scheduler import Scheduler
from tests.doubles import StepWorker


async def overload(expires: bool) -> list[str]:
    """Ten jobs of 50 ms, all due in 200 ms: only the first few can be on time."""
    worker = StepWorker(step_seconds=0.05, default_steps=1)
    async with Scheduler([worker]) as s:
        s.admission = False  # as if they had all looked possible when they came in
        handles = []
        now = s.clock.now()
        for i in range(10):
            h = s.submit("s", "plan", "step", {}, deadline=now + 0.2 - i * 0.005)
            h._job.expires = expires
            handles.append(h)
        records = await asyncio.gather(*(h.wait() for h in handles))
    return [("met" if r.met else r.outcome) for r in records]


async def test_expired_plans_do_not_make_the_next_ones_late():
    with_it, without = await asyncio.gather(overload(True), overload(False))
    assert with_it.count("met") >= 2
    assert set(with_it) == {"met", "rejected"} or with_it.count("done") <= 1
    assert without.count("done") >= 6, "work done for nobody"


async def test_expiry_needs_admission_and_spares_running_jobs():
    worker = StepWorker(step_seconds=0.05, default_steps=3)
    async with Scheduler([worker], admission=False) as s:
        h = s.submit("s", "plan", "step", {}, deadline=s.clock.now() - 1, expires=True)
        assert (await h.wait()).outcome == "done"
    async with Scheduler([worker]) as s:
        running = s.submit("s", "plan", "step", {}, deadline=s.clock.now() + 0.16, expires=True)
        assert (await running.wait()).outcome == "done"


async def test_fleet_comparison_reports_both_schedulers():
    pytest.importorskip("mujoco")
    from dars.compare import fleet
    from dars.robot.expert import IKPlanner

    rows, episodes = await fleet.compare(
        IKPlanner(), [3], repeats=1, latency_ms=100, seconds=2.5, cameras=False, processes=0
    )
    assert [(r["scheduler"], r["robots"]) for r in rows] == [("arrival order", 3), ("deadlines", 3)]
    assert all(r["plans"] >= 6 and r["plan p50 ms"] >= 95 for r in rows)
    assert len(episodes) == 6
