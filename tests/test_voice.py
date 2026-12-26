"""Voice path with fake speech workers: turns, streaming audio, barge-in."""

from __future__ import annotations

import asyncio

import pytest

from dars.audio import SpeechDetector, duration_s, silence, tone
from dars.client import Connection
from dars.gateway import Gateway
from dars.protocol import StartOptions
from dars.scheduler import Scheduler
from dars.workers.fake_voice import FakeLLM, FakeSTT, FakeTTS

RATE = 16000
FRAME = tone(0.02, RATE)
QUIET = silence(0.02, RATE)


def frames(pcm: bytes, frame_s: float = 0.02) -> list[bytes]:
    n = int(frame_s * RATE) * 2
    return [pcm[i : i + n] for i in range(0, len(pcm), n)]


@pytest.fixture
async def gateway():
    workers = [FakeSTT(), FakeLLM(step_seconds=0.01), FakeTTS(step_seconds=0.01)]
    g = Gateway(Scheduler(workers), port=0)
    async with g:
        yield g


def test_speech_detector_marks_start_and_end_in_audio_time():
    d = SpeechDetector(rate=RATE, end_silence_s=0.4)
    events = []
    for f in frames(silence(0.2) + tone(0.6) + silence(0.6)):
        r = d.update(f)
        if r:
            events.append((r, round(d.audio_t, 2)))
    assert events == [("start", 0.24), ("end", 1.2)]
    assert d.speech_start_t == pytest.approx(0.2, abs=0.001)
    assert d.speech_end_t == pytest.approx(0.8, abs=0.001)
    assert duration_s(d.take(), RATE) == pytest.approx(0.6, abs=0.03)


def test_speech_detector_force_end():
    d = SpeechDetector(rate=RATE)
    for f in frames(tone(0.3)):
        d.update(f)
    assert d.in_speech and d.force_end() and not d.in_speech
    assert d.force_end() is False


async def speak(c: Connection, pcm: bytes) -> None:
    for f in frames(pcm):
        await c.send_audio(f)


def by_type(frames_, kind):
    return [f for f in frames_ if isinstance(f, dict) and f["type"] == kind]


async def test_audio_turn_streams_transcript_tokens_and_audio(gateway: Gateway):
    opts = StartOptions(mode="voice", deadline_ms=1500, options={"text_hint": "what time is it"})
    async with Connection(gateway.url, opts) as c:
        await speak(c, tone(0.5) + silence(0.5))
        got = await c.collect_until_done(timeout=10)
    transcript = by_type(got, "transcript")
    assert transcript[-1]["final"] is True and transcript[-1]["text"] == "what time is it"
    tokens = "".join(f["text"] for f in by_type(got, "token"))
    assert tokens.startswith("I heard you.")
    audio = b"".join(f for f in got if isinstance(f, bytes))
    words = len(tokens.split())
    assert duration_s(audio, 22050) == pytest.approx(words * 0.06, abs=0.05)
    stages = [f["record"]["stage"] for f in by_type(got, "stage")]
    # Three sentences; the long middle one is also cut at its comma.
    assert stages[0] == "stt" and "llm" in stages and stages.count("tts") == 4
    assert all(f["record"]["outcome"] == "done" for f in by_type(got, "stage"))
    events = {f["kind"]: f for f in by_type(got, "event")}
    assert set(events) >= {"speech_start", "speech_end", "turn_start", "first_audio"}
    assert events["first_audio"]["met"] is True
    assert events["first_audio"]["from_turn_start_ms"] < 500
    # audio_start precedes the first bytes, audio_end follows the last.
    kinds = [f["type"] if isinstance(f, dict) else "bytes" for f in got]
    assert kinds.index("audio_start") < kinds.index("bytes")
    assert got[-1]["type"] == "done" and got[-1]["cancelled"] is False


async def test_text_turn_skips_speech_to_text(gateway: Gateway):
    async with Connection(gateway.url, StartOptions(mode="voice")) as c:
        await c.send_text("hello")
        got = await c.collect_until_done(timeout=10)
    stages = [f["record"]["stage"] for f in by_type(got, "stage")]
    assert "stt" not in stages and "llm" in stages
    assert by_type(got, "transcript") == []


async def test_end_frame_forces_the_turn(gateway: Gateway):
    async with Connection(gateway.url, StartOptions(mode="voice")) as c:
        await speak(c, tone(0.3))
        await c.end()
        got = await c.collect_until_done(timeout=10)
    assert by_type(got, "transcript")[-1]["text"] == "hello there"
    assert got[-1]["type"] == "done"


async def test_barge_in_cancels_output_quickly_and_starts_a_new_turn(gateway: Gateway):
    # Slow fake TTS so the reply is still playing when the user speaks again.
    gateway.scheduler.resources["tts"].workers[0].step_seconds = 0.05
    opts = StartOptions(mode="voice", options={"text_hint": "first"})
    async with Connection(gateway.url, opts) as c:
        await speak(c, tone(0.4) + silence(0.5))
        got = []
        # Wait for the reply to start playing.
        while True:
            f = await c.recv(timeout=10)
            got.append(f)
            if isinstance(f, bytes):
                break
        t0 = asyncio.get_running_loop().time()
        interrupt = asyncio.create_task(speak(c, tone(0.4) + silence(0.5)))
        last_audio = t0
        dones = []
        while len(dones) < 2:
            f = await c.recv(timeout=10)
            got.append(f)
            if isinstance(f, bytes):
                last_audio = asyncio.get_running_loop().time()
            elif f["type"] == "done":
                dones.append(f)
        await interrupt
    assert dones[0]["cancelled"] is True and dones[1]["cancelled"] is False
    barge = [f for f in by_type(got, "event") if f["kind"] == "barge_in"]
    assert len(barge) == 1
    assert barge[0]["cause"] == "speech"
    assert barge[0]["jobs_cancelled"] >= 1
    assert barge[0]["latency_ms"] < 300
    records = [f["record"] for f in by_type(got, "stage")]
    assert any(r["outcome"] == "cancelled" for r in records), "interrupted jobs were cancelled"
    # After the interruption no audio of the first reply kept arriving for long.
    assert last_audio - t0 < 5.0
    turns = [f for f in by_type(got, "event") if f["kind"] == "turn_start"]
    assert len(turns) == 2


async def test_cancel_frame_interrupts_like_speech(gateway: Gateway):
    gateway.scheduler.resources["tts"].workers[0].step_seconds = 0.05
    async with Connection(gateway.url, StartOptions(mode="voice")) as c:
        await c.send_text("hello")
        while not isinstance(await c.recv(timeout=10), bytes):
            pass
        await c.cancel()
        got = await c.collect_until_done(timeout=10)
        assert got[-1]["cancelled"] is True
        got.append(await c.recv(timeout=5))  # the barge_in event follows the done frame
    barge = [f for f in by_type(got, "event") if f["kind"] == "barge_in"]
    assert barge and barge[0]["cause"] == "cancel_frame"
