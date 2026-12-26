"""What breaks, and what must keep working when it does."""

from __future__ import annotations

import asyncio
import contextlib
import random
import time

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from dars.client import Connection
from dars.gateway import MAX_FRAME, Gateway, Handler
from dars.protocol import StartOptions
from dars.scheduler import Scheduler
from dars.voice.client import talk
from tests.doubles import CANNED_REPLY, DoubleLLM, DoubleSTT, DoubleTTS, StepWorker

VOICE = StartOptions(mode="voice")


def voice_gateway(llm: DoubleLLM | None = None, *more, **kw) -> Gateway:
    workers = [DoubleSTT(), llm or DoubleLLM(0.01, slots=8), *more, DoubleTTS(0.01)]
    return Gateway(Scheduler(workers), port=0, **kw)


class HangsOnce(StepWorker):
    """The first step waits for ``release``; later ones are quick."""

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.step_timeout_s = 0.15
        self.release = asyncio.Event()
        self.closed = 0

    async def run(self, inputs, cancel):
        try:
            await self.release.wait()
            async for out in super().run(inputs, cancel):
                yield out
        finally:
            self.closed += 1


async def test_hung_model_fails_its_requests_at_once_and_recovers():
    worker = HangsOnce(default_steps=1)
    async with Scheduler([worker]) as s:
        soon = s.clock.now() + 60
        hung, queued = (s.submit("s", "x", "step", {}, deadline=soon) for _ in range(2))
        records = await asyncio.wait_for(asyncio.gather(hung.wait(), queued.wait()), 2)
        assert [r.outcome for r in records] == ["failed", "failed"]
        assert "no output within" in records[0].detail["error"]
        later = s.submit("s", "x", "step", {}, deadline=soon)
        assert later.outcome == "failed", "refused without waiting"
        worker.release.set()
        await asyncio.sleep(0.05)
        assert worker.closed == 1, "its generator was closed, which frees what it held"
        assert (await s.submit("s", "x", "step", {}, deadline=soon).wait()).outcome == "done"


async def test_scheduler_stops_while_a_model_hangs():
    s = Scheduler([HangsOnce()])
    await s.start()
    s.submit("s", "x", "step", {}, deadline=s.clock.now() + 60)
    await asyncio.sleep(0.05)
    await asyncio.wait_for(s.stop(), 2)


async def test_crash_ends_one_turn_and_the_session_goes_on():
    llm = DoubleLLM(0.01, fails=True, slots=8)
    async with voice_gateway(llm) as g, Connection(g.url, VOICE) as c:
        await c.send_text("one")
        assert (await c.collect_until_done())[-1]["outcome"] == "failed"
        llm.fails = False
        await c.send_text("two")
        assert (await c.collect_until_done())[-1]["outcome"] == "done"


async def test_small_model_answers_while_the_main_one_hangs():
    main = DoubleLLM(0.01, first_seconds=30)
    small = DoubleLLM(0.01, name="llm-small")
    async with voice_gateway(main, small) as g:
        result = await asyncio.wait_for(talk(g.url, ["hi"], VOICE), 6)
    assert result.turns[0].reply == CANNED_REPLY


async def test_bad_input_ends_only_its_own_session():
    async with voice_gateway() as g, Connection(g.url, VOICE) as good:
        for bad in ("not json", "[]", "x" * (MAX_FRAME + 1)):
            async with Connection(g.url, VOICE) as c:
                with pytest.raises(ConnectionClosed):
                    await c.ws.send(bad)
                    while True:
                        await c.recv(timeout=5)
        async with connect(g.url) as raw:
            await raw.send(b"audio before start")
            assert "start frame" in await raw.recv()
        await good.send_text("still there?")
        assert (await good.collect_until_done())[-1]["outcome"] == "done"


async def test_session_id_in_use_is_refused():
    mine = StartOptions(mode="voice", session="arm-1")
    async with voice_gateway() as g:
        async with Connection(g.url, mine) as c:
            with pytest.raises(RuntimeError, match="already connected"):
                async with Connection(g.url, mine):
                    pass
            await c.send_text("hi")
            assert (await c.collect_until_done())[-1]["outcome"] == "done"
        await asyncio.sleep(0.1)
        async with Connection(g.url, mine):
            pass


class Flood(Handler):
    async def on_text(self, text: str) -> None:
        for _ in range(400):
            await self.session.send_audio(bytes(65536))


async def test_client_that_stops_reading_does_not_hold_up_the_others():
    async with voice_gateway(handlers={"flood": Flood}) as g:
        async with Connection(g.url, StartOptions(mode="flood")) as deaf:
            await deaf.send_text("go")
            await asyncio.sleep(0.2)
            began = time.perf_counter()
            result = await talk(g.url, ["hi"], VOICE)
            assert result.turns[0].reply == CANNED_REPLY
            assert time.perf_counter() - began < 5
            deaf.ws.transport.abort()  # a polite close would wait for what it never read


async def test_forty_sessions_that_come_and_go_leave_nothing_behind():
    rng = random.Random(0)
    llm, tts = DoubleLLM(0.002, slots=32), DoubleTTS(0.002)
    tts.slots = 8
    ends: list[str] = []
    async with Gateway(Scheduler([DoubleSTT(), llm, tts]), port=0) as g:

        async def caller(fate: str, wait: float) -> None:
            await asyncio.sleep(wait)
            async with Connection(g.url, VOICE) as c:
                await c.send_text("hi")
                if fate == "vanish":
                    await asyncio.sleep(wait / 4)
                    c.ws.transport.abort()
                    return
                if fate == "interrupt":
                    await asyncio.sleep(wait / 4)
                    await c.cancel()
                ends.append((await c.collect_until_done())[-1]["outcome"])

        fates = ["stay", "vanish", "interrupt", "stay"] * 10
        await asyncio.gather(*(caller(f, rng.random()) for f in fates))
        await asyncio.sleep(0.3)
        assert len(ends) == 30 and ends.count("done") >= 20
        assert g.sessions == {}
        assert all(g.scheduler.queue_depth(r) == 0 for r in ("stt", "llm", "tts"))


async def test_robot_stops_when_the_gateway_dies_and_resumes_when_it_is_back():
    pytest.importorskip("mujoco")
    from dars.robot.arm import ReachArm
    from dars.robot.expert import IKPlanner
    from dars.robot.loop import run_episode

    def gateway(port: int) -> Gateway:
        return Gateway(Scheduler([IKPlanner(steps=15)]), port=port)

    first = gateway(0)
    await first.start()
    port = int(first.url.rsplit(":", 1)[1])
    async with Connection(first.url, StartOptions(mode="robot")) as c:
        episode = asyncio.create_task(
            run_episode(c, ReachArm(), seconds=7, scene=True, cameras=False)
        )
        await asyncio.sleep(1.5)
        await first.stop()
        await asyncio.sleep(2)
        async with gateway(port):
            result = await episode
    assert result.reconnects == 1
    assert result.safe_stops == 1 and result.stopped_ticks > 5
    assert result.success, "it reached the target after the gateway came back"


async def test_robot_never_runs_an_invalid_plan():
    pytest.importorskip("mujoco")
    import numpy as np

    from dars.robot.arm import HOME, MAX_STEP, ReachArm
    from dars.robot.expert import IKPlanner
    from dars.robot.loop import run_episode

    class Broken(IKPlanner):
        plans = ([], [[0.0] * 5], [[float("nan")] * 6], [[None] * 6], "oops")
        calls = 0

        async def run(self, inputs, cancel):
            self.calls += 1
            yield {"actions": self.plans[self.calls % len(self.plans)]}

    arm = ReachArm()
    async with Gateway(Scheduler([Broken()]), port=0) as g:
        async with Connection(g.url, StartOptions(mode="robot")) as c:
            result = await run_episode(c, arm, seconds=1.5, scene=True, cameras=False)
    assert result.plans_invalid >= 5 and result.plans_used == 0
    assert np.allclose(arm.data.ctrl, HOME)
    arm.command(HOME + 5.0)
    assert np.all(arm.data.ctrl <= HOME + MAX_STEP + 1e-9), "and a wild one cannot jerk the arm"


async def test_talk_ends_when_the_gateway_dies():
    g = voice_gateway(DoubleLLM(0.05))
    await g.start()
    call = asyncio.create_task(talk(g.url, ["hi"], VOICE))
    await asyncio.sleep(0.4)
    await g.stop()
    with contextlib.suppress(ConnectionClosed):
        await asyncio.wait_for(call, 5)
