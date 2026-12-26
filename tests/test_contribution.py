"""What each part of the design adds: the same load with and without it."""

from __future__ import annotations

from dars.audio import tone
from dars.compare import voice
from dars.compare.recordings import conversation
from tests.doubles import DoubleLLM, DoubleSTT, DoubleTTS

LONG = " ".join(["This sentence is one of many in a rather long reply."] * 4)


async def rows(workers, variants, sessions=1, pause_s=1.2, **kw):
    recording = conversation(tone(0.3), pause_s, tone(0.3))
    out = await voice.compare(
        workers, [recording], [sessions], repeats=1, window_s=0.1, variants=variants, **kw
    )
    return [{k: r[k] for k in r} for r in out]


async def test_cancellation_stops_sooner_and_generates_fewer_tokens():
    workers = [DoubleSTT(), DoubleLLM(0.05, LONG), DoubleTTS(step_seconds=0.01)]
    with_it, without = await rows(workers, ("deadlines", "no cancellation"))
    assert with_it["barge-in p50 ms"] < 200 < without["barge-in p50 ms"]
    assert with_it["tokens"] < without["tokens"]


async def test_fallback_keeps_turns_on_time_when_the_main_model_is_slow():
    workers = [
        DoubleSTT(),
        DoubleLLM(0.02, first_seconds=2.0, slots=8),
        DoubleLLM(0.01, name="llm-small", slots=8),
        DoubleTTS(step_seconds=0.01),
    ]
    with_it, without = await rows(workers, ("deadlines", "no fallback"), pause_s=2.6)
    assert with_it["missed %"] == 0 and with_it["small model %"] == 100
    assert without["missed %"] == 100 and without["small model %"] == 0


async def test_deadlines_let_a_new_turn_pass_a_long_reply():
    workers = [DoubleSTT(), DoubleLLM(0.05, LONG), DoubleTTS(step_seconds=0.01)]
    with_it, without = await rows(workers, ("deadlines", "no deadlines"), sessions=2, pause_s=2.4)
    assert with_it["first audio p95 ms"] < without["first audio p95 ms"]
