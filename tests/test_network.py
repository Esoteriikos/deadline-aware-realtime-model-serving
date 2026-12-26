"""The network relay, and what the client and the robot do about it."""

from __future__ import annotations

import asyncio
import time

import pytest
from websockets.exceptions import ConnectionClosed

from dars.audio import tone
from dars.client import Connection
from dars.compare import network
from dars.compare.recordings import conversation
from dars.gateway import Gateway
from dars.network import PROFILES, Link, Profile
from dars.protocol import StartOptions
from dars.recording import replay
from dars.scheduler import Scheduler
from tests.doubles import CANNED_REPLY, DoubleLLM, DoubleSTT, DoubleTTS


async def echo_time(profile: Profile, payload: bytes = b"x", count: int = 1) -> tuple[bytes, float]:
    """Send ``payload`` ``count`` times through a link to an echo server."""

    async def echo(reader, writer):
        while data := await reader.read(65536):
            writer.write(data)
        writer.close()

    server = await asyncio.start_server(echo, "127.0.0.1", 0)
    url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    async with server, Link(url, profile) as link:
        reader, writer = await asyncio.open_connection("127.0.0.1", int(link.url.split(":")[-1]))
        start = time.perf_counter()
        for i in range(count):
            writer.write(payload + bytes([i]))
            await asyncio.sleep(0.002)
        back = await reader.readexactly((len(payload) + 1) * count)
        took = time.perf_counter() - start
        writer.close()
    return back, took


async def test_link_adds_delay_and_limits_speed():
    (_, near), (_, far), (_, slow) = await asyncio.gather(
        echo_time(Profile()),
        echo_time(Profile(delay_ms=100)),
        echo_time(Profile(mbit=1), b"x" * 25_000),  # 200 ms of line time each way
    )
    assert far >= 0.2 > near
    assert slow >= 0.2


async def test_lost_packets_arrive_late_but_complete_and_in_order():
    back, took = await echo_time(Profile(delay_ms=5, jitter_ms=5, loss=0.3), b"ab", count=40)
    assert back == b"".join(b"ab" + bytes([i]) for i in range(40))
    assert took > 0.2, "at least one retransmission timeout"


def voice_gateway() -> Gateway:
    workers = [DoubleSTT(), DoubleLLM(0.01), DoubleTTS(step_seconds=0.01)]
    return Gateway(Scheduler(workers), port=0)


async def test_cut_link_ends_the_session_and_its_work():
    async with voice_gateway() as g, Link(g.url, Profile()) as link:
        async with Connection(link.url, StartOptions(mode="voice")) as c:
            await c.send_text("hi")
            await c.recv(timeout=5)
            link.cut()
            with pytest.raises(ConnectionClosed):
                while True:
                    await c.recv(timeout=5)
        await asyncio.sleep(0.2)
        assert g.sessions == {}
        assert all(g.scheduler.queue_depth(r) == 0 for r in ("stt", "llm", "tts"))


async def test_replay_reports_what_the_user_hears():
    recording = conversation(tone(0.4), 1.0, tone(0.4))
    async with voice_gateway() as g, Link(g.url, Profile(delay_ms=100)) as link:
        near, far = await asyncio.gather(replay(g.url, recording), replay(link.url, recording))
    (a, *_), (b, *_) = near.heard.values(), far.heard.values()
    assert 400 < a.silence_ms < b.silence_ms, "end-of-speech wait included, then the network"
    assert b.silence_ms - a.silence_ms > 150
    assert a.left_ms is not None, "the second question interrupted the first reply"


async def test_longer_audio_lead_hides_jitter_and_leaves_more_to_discard():
    PROFILES["jittery"] = Profile(delay_ms=20, jitter_ms=60)
    try:
        rows = await network.compare_voice(
            [
                DoubleSTT(),
                DoubleLLM(0.01, CANNED_REPLY + CANNED_REPLY),
                DoubleTTS(step_seconds=0.01),
            ],
            [conversation(tone(0.4), 1.4, tone(0.4))],
            ["jittery"],
            [0, 600],
            repeats=2,
        )
    finally:
        del PROFILES["jittery"]
    short, long = rows
    assert short["gap per turn ms"] > long["gap per turn ms"]
    assert short["left after barge-in p50 ms"] < long["left after barge-in p50 ms"]


async def test_slow_uplink_does_not_slow_the_control_loop():
    pytest.importorskip("mujoco")
    import numpy as np

    from dars.robot.arm import ReachArm
    from dars.robot.expert import IKPlanner
    from dars.robot.loop import run_episode

    arm = ReachArm()
    noise = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    arm._render = lambda data: {"camera1": noise}  # about 130 kB as JPEG: a second at 1 Mbit/s
    async with (
        Gateway(Scheduler([IKPlanner()]), port=0) as g,
        Link(g.url, Profile(mbit=1)) as link,
        Connection(link.url, StartOptions(mode="robot")) as c,
    ):
        began = time.perf_counter()
        result = await run_episode(c, arm, seconds=3, scene=True)
        took = time.perf_counter() - began
    assert result.network_ms > 500
    assert took < 3.5 and result.plans_used >= 1


async def test_robot_takes_the_network_out_of_its_budget():
    pytest.importorskip("mujoco")
    from dars.robot.arm import ReachArm
    from dars.robot.expert import IKPlanner
    from dars.robot.loop import run_episode

    async def budgets(count_network: bool):
        async with (
            Gateway(Scheduler([IKPlanner()]), port=0) as g,
            Link(g.url, Profile(delay_ms=100)) as link,
            Connection(link.url, StartOptions(mode="robot")) as c,
        ):
            result = await run_episode(
                c, ReachArm(), seconds=2.5, cameras=False, scene=True, count_network=count_network
            )
            return result, [r.budget for r in g.scheduler.trace.records]

    (counted, short), (ignored, full) = await asyncio.gather(budgets(True), budgets(False))
    assert counted.network_ms > 190 and ignored.network_ms > 190
    assert short[0] == full[0] == 2.0, "nothing is known before the first round trip"
    assert max(short[1:]) < max(full[1:]) - 0.15
