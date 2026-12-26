"""Ordering, preemption, cancellation and admission with a step worker double.

Step times are tens of milliseconds, so assertions are about order and
bounds, never exact timing.
"""

from __future__ import annotations

import asyncio

import pytest

from dars.scheduler import Scheduler
from dars.trace import Trace
from tests.doubles import StepWorker

STEP = 0.02


async def collect(handle, log: list[str] | None = None) -> list[str]:
    out = []
    async for item in handle:
        out.append(item)
        if log is not None:
            log.append(item)
    return out


@pytest.fixture
async def sched():
    s = Scheduler([StepWorker("step", step_seconds=STEP)])
    async with s:
        yield s


async def test_single_job_runs_to_completion_and_meets_deadline(sched: Scheduler):
    h = sched.submit(
        "s1", "gen", "step", {"steps": 3, "label": "a"}, deadline=sched.clock.now() + 1
    )
    assert await collect(h) == ["a-0", "a-1", "a-2"]
    rec = await h.wait()
    assert rec.outcome == "done"
    assert rec.met is True
    assert rec.steps == 3
    assert rec.started is not None and rec.first_output is not None and rec.ended is not None
    assert rec.submitted <= rec.started <= rec.first_output <= rec.ended


async def test_least_slack_job_preempts_a_running_long_job(sched: Scheduler):
    now = sched.clock.now()
    order: list[str] = []
    long = sched.submit("s1", "gen", "step", {"steps": 8, "label": "long"}, deadline=now + 5)
    await asyncio.sleep(STEP * 1.5)  # let the long job take its first step
    urgent = sched.submit("s2", "gen", "step", {"steps": 2, "label": "urgent"}, deadline=now + 0.3)
    a, b = await asyncio.gather(collect(long, order), collect(urgent, order))
    assert a == [f"long-{i}" for i in range(8)]
    assert b == ["urgent-0", "urgent-1"]
    # Both urgent steps ran before the long job's remaining steps.
    assert order.index("urgent-1") < order.index("long-2")
    assert long.record.ended > urgent.record.ended
    assert long.record.preemptions >= 1
    assert urgent.record.met is True


async def test_fifo_baseline_does_not_preempt():
    s = Scheduler([StepWorker("step", step_seconds=STEP)], order="fifo", admission=False)
    async with s:
        now = s.clock.now()
        order: list[str] = []
        long = s.submit("s1", "gen", "step", {"steps": 6, "label": "long"}, deadline=now + 5)
        await asyncio.sleep(STEP * 1.5)
        urgent = s.submit("s2", "gen", "step", {"steps": 2, "label": "urgent"}, deadline=now + 0.1)
        await asyncio.gather(collect(long, order), collect(urgent, order))
        assert order[:6] == [f"long-{i}" for i in range(6)]
        assert urgent.record.met is False
        assert long.record.preemptions == 0


async def test_cancel_stops_a_running_job_within_one_step(sched: Scheduler):
    h = sched.submit(
        "s1", "gen", "step", {"steps": 100, "label": "x"}, deadline=sched.clock.now() + 10
    )
    got = []
    async for item in h:
        got.append(item)
        if len(got) == 3:
            t_cancel = sched.clock.now()
            h.cancel("barge-in")
    rec = await h.wait()
    assert rec.outcome == "cancelled"
    assert rec.met is None
    assert rec.steps <= 4
    assert rec.ended - t_cancel < STEP * 3
    assert rec.detail["cancel_latency"] < STEP * 3
    assert got == ["x-0", "x-1", "x-2"]


async def test_cancel_of_a_queued_job_is_immediate_and_frees_the_resource(sched: Scheduler):
    now = sched.clock.now()
    first = sched.submit("s1", "gen", "step", {"steps": 3, "label": "a"}, deadline=now + 1)
    queued = sched.submit("s2", "gen", "step", {"steps": 50, "label": "b"}, deadline=now + 5)
    queued.cancel()
    rec = await queued.wait()
    assert rec.outcome == "cancelled"
    assert rec.started is None
    assert rec.steps == 0
    third = sched.submit("s3", "gen", "step", {"steps": 1, "label": "c"}, deadline=now + 2)
    assert await collect(first) == ["a-0", "a-1", "a-2"]
    assert await collect(third) == ["c-0"]


async def test_cancel_session_cancels_every_job_of_that_session(sched: Scheduler):
    now = sched.clock.now()
    a = sched.submit("s1", "stt", "step", {"steps": 20, "label": "a"}, deadline=now + 5)
    b = sched.submit("s1", "llm", "step", {"steps": 20, "label": "b"}, deadline=now + 5)
    other = sched.submit("s2", "llm", "step", {"steps": 2, "label": "o"}, deadline=now + 5)
    await asyncio.sleep(STEP * 1.5)
    assert sched.cancel_session("s1") == 2
    await asyncio.gather(a.wait(), b.wait())
    assert a.outcome == "cancelled" and b.outcome == "cancelled"
    assert await collect(other) == ["o-0", "o-1"]


async def test_baseline_ignores_cancel_and_runs_to_the_end():
    s = Scheduler([StepWorker("step", step_seconds=STEP)], honor_cancel=False)
    async with s:
        h = s.submit("s1", "gen", "step", {"steps": 4, "label": "x"}, deadline=s.clock.now() + 5)
        h.cancel()
        assert await collect(h) == ["x-0", "x-1", "x-2", "x-3"]
        assert h.outcome == "done"
        assert h.record.detail.get("cancel_ignored") is True


async def test_admission_rejects_work_that_cannot_meet_its_deadline(sched: Scheduler):
    now = sched.clock.now()
    hog = sched.submit("s1", "gen", "step", {"steps": 20, "label": "hog"}, deadline=now + 2)
    late = sched.submit("s2", "gen", "step", {"steps": 5, "label": "late"}, deadline=now + 0.1)
    assert late.outcome == "rejected"
    assert late.record.met is False
    assert late.record.ended is not None
    assert await collect(late) == []
    fine = sched.submit("s3", "gen", "step", {"steps": 5, "label": "ok"}, deadline=now + 3)
    assert fine.outcome == "pending"
    hog.cancel()
    assert await collect(fine) == [f"ok-{i}" for i in range(5)]


async def test_admission_can_be_turned_off():
    s = Scheduler([StepWorker("step", step_seconds=STEP)], admission=False)
    async with s:
        now = s.clock.now()
        s.submit("s1", "gen", "step", {"steps": 20}, deadline=now + 2)
        late = s.submit("s2", "gen", "step", {"steps": 5}, deadline=now + 0.01)
        assert late.outcome == "pending"
        await late.wait()
        assert late.outcome == "done" and late.record.met is False


async def test_missed_deadline_is_recorded():
    # Admission would reject this; turn it off so the job runs and misses.
    s = Scheduler([StepWorker("step", step_seconds=STEP)], admission=False)
    async with s:
        h = s.submit("s1", "gen", "step", {"steps": 5}, deadline=s.clock.now() + STEP)
        await collect(h)
        assert h.outcome == "done" and h.record.met is False


async def test_worker_failure_is_an_outcome_not_a_crash():
    class Broken(StepWorker):
        async def run(self, inputs, cancel):
            yield "first"
            raise RuntimeError("boom")

    s = Scheduler([Broken("step", step_seconds=0.001)])
    async with s:
        h = s.submit("s1", "gen", "step", {}, deadline=s.clock.now() + 1)
        assert await collect(h) == ["first"]
        assert h.outcome == "failed"
        assert "boom" in h.record.detail["error"]
        ok = s.submit("s1", "gen", "step", {}, deadline=s.clock.now() + 1)
        assert await collect(ok) == ["first"]


async def test_resources_run_independently():
    s = Scheduler([StepWorker("a", step_seconds=STEP), StepWorker("b", step_seconds=STEP)])
    async with s:
        now = s.clock.now()
        ha = s.submit("s1", "x", "a", {"steps": 5, "label": "a"}, deadline=now + 5)
        hb = s.submit("s1", "y", "b", {"steps": 5, "label": "b"}, deadline=now + 5)
        await asyncio.gather(ha.wait(), hb.wait())
        # Ran side by side: total time is about five steps, not ten.
        assert max(ha.record.ended, hb.record.ended) - now < STEP * 8


async def test_unknown_resource_is_an_error(sched: Scheduler):
    with pytest.raises(KeyError):
        sched.submit("s1", "x", "nope", {}, deadline=1)


async def test_trace_roundtrip_and_summary(sched: Scheduler, tmp_path):
    now = sched.clock.now()
    for _ in range(3):
        h = sched.submit("s1", "gen", "step", {"steps": 2}, deadline=now + 5)
        await h.wait()
    sched.trace.event(sched.clock.now(), "s1", "note", text="hello")
    path = tmp_path / "trace.json"
    sched.trace.save(path)
    loaded = Trace.load(path)
    assert len(loaded.records) == 3 and len(loaded.events) == 1
    assert loaded.meta["scheduler"]["order"] == "slack"
    summary = loaded.summary()
    assert summary["gen"]["done"] == 3 and summary["gen"]["missed"] == 0
    assert summary["gen"]["first_output_ms"]["p50"] >= STEP * 1000 * 0.5


async def test_first_output_deadline_is_met_by_the_first_step(sched: Scheduler):
    now = sched.clock.now()
    h = sched.submit(
        "s1",
        "llm",
        "step",
        {"steps": 10},
        deadline=now + STEP * 3,
        deadline_on="first_output",
        pace=STEP * 2,
    )
    await collect(h)
    assert h.outcome == "done"
    assert h.record.met is True  # first token arrived in time, the rest paced
    assert h.record.ended > h.record.deadline  # the whole stream took longer
    assert h.record.detail.get("late_steps", 0) <= 1


async def test_paced_stream_yields_to_a_new_urgent_job(sched: Scheduler):
    now = sched.clock.now()
    order: list[str] = []
    # Paced far slower than the step time: after its first token it has slack.
    stream = sched.submit(
        "s1",
        "llm",
        "step",
        {"steps": 6, "label": "tok"},
        deadline=now + 1,
        deadline_on="first_output",
        pace=STEP * 4,
    )
    await asyncio.sleep(STEP * 1.5)
    urgent = sched.submit("s2", "stt", "step", {"steps": 1, "label": "stt"}, deadline=now + 0.1)
    await asyncio.gather(collect(stream, order), collect(urgent, order))
    assert order.index("stt-0") <= 2
    assert urgent.record.met is True


async def test_streaming_job_is_ranked_by_its_first_output_not_its_length():
    s = Scheduler([StepWorker("step", step_seconds=STEP)])  # not started: only the ranking
    now = s.clock.now()
    long_stream = s.submit(
        "s1", "llm", "step", {"steps": 100}, deadline=now + 0.5, deadline_on="first_output"
    )
    short = s.submit("s2", "stt", "step", {"steps": 1}, deadline=now + 0.4)
    assert long_stream.outcome == "pending", "admitted on the cost of one output"
    assert s._pick(s.resources["step"]).id == short.id


async def test_admission_counts_slots():
    def outcome_with(slots: int) -> str:
        s = Scheduler([StepWorker("step", step_seconds=0.1, slots=slots)])
        now = s.clock.now()
        for i in range(4):
            s.submit(f"s{i}", "gen", "step", {"steps": 2}, deadline=now + 0.85)
        return s.submit("last", "gen", "step", {"steps": 2}, deadline=now + 0.9).outcome

    assert outcome_with(1) == "rejected"  # 0.8 s ahead of it, 0.2 s of its own
    assert outcome_with(4) == "pending"
