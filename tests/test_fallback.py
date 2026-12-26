"""The small model: when it is started, who wins, and what happens to the loser."""

from __future__ import annotations

import asyncio

from dars.gateway import Gateway
from dars.protocol import StartOptions
from dars.scheduler import Scheduler
from dars.voice.client import talk
from tests.doubles import CANNED_REPLY, DoubleLLM, DoubleSTT, DoubleTTS

SMALL_REPLY = "Short answer from the small model."


async def ask(main: DoubleLLM, utterances=("hi",), small_first=0.02, **options):
    small = DoubleLLM(0.01, SMALL_REPLY, name="llm-small", first_seconds=small_first)
    workers = [DoubleSTT(), main, small, DoubleTTS(step_seconds=0.01)]
    start = StartOptions(mode="voice", **{"budgets_ms": {"llm": 300.0}, **options})
    async with Gateway(Scheduler(workers), port=0) as g:
        result = await asyncio.wait_for(talk(g.url, list(utterances), start), 10)
        await asyncio.sleep(0.05)
        records = {r.request_id.split("/", 1)[1]: r for r in g.scheduler.trace.records}
        fallbacks = [e.detail for e in g.scheduler.trace.events if e.kind == "fallback"]
    return result, records, fallbacks, small


async def test_small_model_does_no_work_while_the_main_one_is_on_time():
    result, _, fallbacks, small = await ask(DoubleLLM(0.01))
    assert result.turns[0].reply == CANNED_REPLY
    assert fallbacks == [] and small.runs == 0


async def test_small_model_answers_when_the_main_one_is_late():
    result, records, fallbacks, _ = await ask(DoubleLLM(0.01, first_seconds=1.0))
    assert result.turns[0].reply == SMALL_REPLY
    assert records["t1/llm-small"].met, "started early enough to make the deadline"
    assert records["t1/llm"].detail["cancel_requested"] is not None
    assert [(f["reason"], f["used"]) for f in fallbacks] == [("late", True)]


async def test_main_model_still_wins_if_it_speaks_first():
    result, records, fallbacks, _ = await ask(DoubleLLM(0.01, first_seconds=0.5), small_first=0.5)
    assert result.turns[0].reply == CANNED_REPLY
    assert records["t1/llm-small"].outcome == "cancelled"
    assert [(f["reason"], f["used"]) for f in fallbacks] == [("late", False)]


async def test_small_model_takes_over_from_one_that_refuses_or_crashes():
    for main, reason in (
        (DoubleLLM(step_seconds=0.5), "rejected"),  # its own estimate says it is too slow
        (DoubleLLM(0.01, fails=True), "failed"),
    ):
        result, _, fallbacks, _ = await ask(main)
        assert result.turns[0].reply == SMALL_REPLY
        assert fallbacks[0]["reason"] == reason


async def test_interruption_stops_both_models():
    main = DoubleLLM(0.01, first_seconds=1.0)
    small = DoubleLLM(0.01, SMALL_REPLY, name="llm-small", first_seconds=0.8)
    small.estimate_first_step_seconds = lambda inputs: 0.05
    workers = [DoubleSTT(), main, small, DoubleTTS()]
    from dars.client import Connection

    options = StartOptions(mode="voice", budgets_ms={"llm": 300.0})
    async with Gateway(Scheduler(workers), port=0) as g, Connection(g.url, options) as c:
        await c.send_text("hi")
        await asyncio.sleep(0.3)  # the small model started at 150 ms
        assert g.scheduler.queue_depth("llm") == g.scheduler.queue_depth("llm-small") == 1
        await c.cancel()
        frames = await c.collect_until_done()
    assert frames[-1]["outcome"] == "interrupted"
