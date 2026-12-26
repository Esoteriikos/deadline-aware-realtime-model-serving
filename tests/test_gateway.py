"""Gateway protocol with a text handler double: streaming, cancel, disconnect."""

from __future__ import annotations

import asyncio

import pytest

from dars.client import Connection
from dars.gateway import Gateway
from dars.protocol import StartOptions
from dars.scheduler import Scheduler
from tests.doubles import StepWorker, TextHandler

STEP = 0.02


@pytest.fixture
async def gateway():
    g = Gateway(
        Scheduler([StepWorker("step", step_seconds=STEP)]), handlers={"text": TextHandler}, port=0
    )
    async with g:
        yield g


async def test_text_streams_one_token_per_word(gateway: Gateway):
    async with Connection(gateway.url, StartOptions(mode="text", deadline_ms=2000)) as c:
        assert c.ready["type"] == "ready" and c.session_id
        await c.send_text("the quick brown fox")
        frames = await c.collect_until_done()
    tokens = [f["text"] for f in frames if isinstance(f, dict) and f["type"] == "token"]
    assert tokens == ["the", "quick", "brown", "fox"]
    stage = [f for f in frames if isinstance(f, dict) and f["type"] == "stage"]
    assert len(stage) == 1
    assert stage[0]["record"]["outcome"] == "done" and stage[0]["record"]["met"] is True
    assert frames[-1]["type"] == "done"


async def test_cancel_mid_stream_stops_tokens(gateway: Gateway):
    text = " ".join(f"w{i}" for i in range(50))
    long = StartOptions(mode="text", budgets_ms={"step": 10000})
    async with Connection(gateway.url, long) as c:
        await c.send_text(text)
        got = []
        while True:
            f = await c.recv(timeout=5)
            if f["type"] == "token":
                got.append(f["text"])
                if len(got) == 3:
                    await c.cancel()
            elif f["type"] == "done":
                break
    assert 3 <= len(got) <= 5
    rec = gateway.scheduler.trace.records[0]
    assert rec.outcome == "cancelled"


async def test_sessions_are_independent_and_scheduled_by_slack(gateway: Gateway):
    opts_slow = StartOptions(mode="text", budgets_ms={"step": 5000})
    opts_fast = StartOptions(mode="text", budgets_ms={"step": 200})
    async with (
        Connection(gateway.url, opts_slow) as slow,
        Connection(gateway.url, opts_fast) as fast,
    ):
        await slow.send_text(" ".join(["s"] * 8))
        await asyncio.sleep(STEP * 1.5)
        await fast.send_text("f f")
        fast_frames, slow_frames = await asyncio.gather(
            fast.collect_until_done(), slow.collect_until_done()
        )
    fast_rec = [f for f in fast_frames if isinstance(f, dict) and f["type"] == "stage"][0]["record"]
    slow_rec = [f for f in slow_frames if isinstance(f, dict) and f["type"] == "stage"][0]["record"]
    assert fast_rec["met"] is True
    assert fast_rec["ended"] < slow_rec["ended"]
    assert slow_rec["preemptions"] >= 1


async def test_disconnect_cancels_in_flight_work(gateway: Gateway):
    long = StartOptions(mode="text", budgets_ms={"step": 10000})
    async with Connection(gateway.url, long) as c:
        await c.send_text(" ".join(["w"] * 100))
        f = await c.recv(timeout=5)
        assert f["type"] == "token"
    for _ in range(50):
        if gateway.scheduler.trace.records[0].outcome == "cancelled":
            break
        await asyncio.sleep(STEP)
    rec = gateway.scheduler.trace.records[0]
    assert rec.outcome == "cancelled"
    assert rec.steps < 100
    assert gateway.sessions == {}


async def test_bad_start_frame_returns_error(gateway: Gateway):
    with pytest.raises(RuntimeError, match="unknown mode"):
        async with Connection(gateway.url, StartOptions(mode="nope")):
            pass
