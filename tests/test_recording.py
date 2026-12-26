"""Record a live session, then replay it and get the same turns again."""

from __future__ import annotations

import asyncio

from dars.audio import silence, tone
from dars.client import Connection
from dars.gateway import Gateway
from dars.protocol import StartOptions
from dars.recording import Recording, replay
from dars.scheduler import Scheduler
from tests.doubles import DoubleLLM, DoubleSTT, DoubleTTS


def gateway(**kw) -> Gateway:
    workers = [DoubleSTT(), DoubleLLM(step_seconds=0.01), DoubleTTS(step_seconds=0.01)]
    return Gateway(Scheduler(workers), port=0, **kw)


def test_file_round_trip(tmp_path):
    rec = Recording(StartOptions(budgets_ms={"stt": 250.0}, options={"max_tokens": 9}))
    rec.frames = [(0.0, b"\x01\x02"), (1.5, {"type": "cancel"})]
    rec.save(tmp_path / "r.jsonl")
    back = Recording.load(tmp_path / "r.jsonl")
    assert back.options == rec.options
    assert back.frames == rec.frames and back.duration == 1.5


async def test_live_session_is_recorded_and_replays_to_the_same_turns(tmp_path):
    # 60 ms frames do not line up with the detector's 20 ms ones on purpose.
    # The pause leaves the first turn time to be transcribed on a slow machine.
    speech = tone(0.41) + silence(1.6) + tone(0.33) + silence(0.6)
    async with gateway(record_dir=tmp_path) as g:
        async with Connection(g.url, StartOptions(mode="voice")) as c:
            for i in range(0, len(speech), 1920):
                await c.send_audio(speech[i : i + 1920])
                await asyncio.sleep(0.03)
            for _ in range(2):
                await c.collect_until_done(timeout=10)
        await asyncio.sleep(0.1)
        (path,) = tmp_path.glob("*.jsonl")
        recording = Recording.load(path)
    sent = b"".join(f for _, f in recording.frames if isinstance(f, bytes))
    assert sent == speech

    async def run():
        async with gateway() as g:
            return await replay(g.url, recording)

    first, second = await asyncio.gather(run(), run())
    for result in (first, second):
        assert result.turns_done == 2 and len(result.transcripts) == 2
    assert first.replies[-1] == second.replies[-1] != ""
    assert first.event_values("speech_end", "audio_t") == second.event_values(
        "speech_end", "audio_t"
    )
