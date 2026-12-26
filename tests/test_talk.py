"""The talk client: what it reports for each turn, including interrupted ones."""

from __future__ import annotations

import asyncio

import pytest

from dars.audio import tone
from dars.gateway import Gateway
from dars.protocol import StartOptions, turn_of
from dars.recording import Recording, replay
from dars.scheduler import Scheduler
from dars.voice.client import format_report, talk
from tests.doubles import CANNED_REPLY, DoubleLLM, DoubleSTT, DoubleTTS


def gateway(tts_step: float = 0.01, **kw) -> Gateway:
    workers = [DoubleSTT(), DoubleLLM(step_seconds=0.01), DoubleTTS(step_seconds=tts_step)]
    return Gateway(Scheduler(workers, **kw), port=0)


def test_turn_of():
    assert turn_of("s/t12/tts0") == turn_of("s/t12") == "s/t12"


async def test_spoken_question_interrupted_by_a_second_one():
    async with gateway() as g:
        result = await talk(g.url, [tone(0.4), tone(0.4)], StartOptions(mode="voice"))
    first, second = result.turns
    assert first.cancelled and not second.cancelled
    assert first.transcript == second.transcript == "hello there"
    assert second.reply == CANNED_REPLY
    assert 400 < second.first_audio_ms < 1500  # includes 400 ms of end-of-speech silence
    # It takes two loud 20 ms frames to notice speech; then the reply stops.
    assert result.barge_in_client_ms < 400
    report = format_report(result)
    assert "turn 1 (interrupted)" in report and "barge-in" in report


async def test_late_end_of_an_old_turn_does_not_mix_replies():
    """The old turn waits for a slow sentence while the new one already streams."""
    recording = Recording(StartOptions(mode="voice"))
    recording.frames = [
        (0.0, {"type": "text", "text": "one"}),
        (0.6, {"type": "text", "text": "two"}),
    ]
    async with gateway(tts_step=0.4) as a, gateway(tts_step=0.4) as b:
        result, replayed = await asyncio.gather(
            talk(a.url, ["one", "two"], StartOptions(mode="voice"), interrupt_after_s=0.2),
            replay(b.url, recording),
        )
    assert result.turns[0].cancelled
    assert result.turns[1].reply == CANNED_REPLY
    assert replayed.interrupted == [True, False]
    assert replayed.replies[1] == CANNED_REPLY


async def test_rejected_turn_does_not_hang_the_next_one():
    async with gateway() as g:
        options = StartOptions(mode="voice", budgets_ms={"llm": 1.0})
        result = await asyncio.wait_for(talk(g.url, ["one", "two"], options), timeout=5)
    assert [t.cancelled for t in result.turns] == [True, True]
    assert {r.outcome for r in result.records} == {"rejected"}


async def test_error_from_the_gateway_ends_the_client():
    async with gateway() as g:
        with pytest.raises(RuntimeError, match="unknown mode"):
            await talk(g.url, ["hi"], StartOptions(mode="nope"))


async def test_slow_speech_makes_a_reply_late_but_leaves_no_hole():
    async with gateway(tts_step=0.25) as g:  # slower than the 200 ms budget
        result = await talk(g.url, ["one"], StartOptions(mode="voice"))
    spoken = [r for r in result.records if r.stage == "tts"]
    assert {r.outcome for r in spoken} == {"done"} and spoken[0].met is False
    seconds = len(result.turns[0].audio) / 2 / result.output_rate
    assert seconds == pytest.approx(len(CANNED_REPLY.split()) * 0.06, abs=0.02)
