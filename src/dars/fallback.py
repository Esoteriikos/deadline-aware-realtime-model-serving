"""Answer with a smaller model when the main one is about to be late.

The main model keeps the request until the last moment the small one could
still meet the deadline. Only then is the small one started, and whichever
speaks first wins; the other is cancelled. While the main model is on time
the small one does no work at all. A main model that refuses the request or
fails hands over at once.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from dars.clock import Clock
from dars.scheduler import JobHandle

Reason = Literal["late", "rejected", "failed"]


@dataclass
class Answer:
    handle: JobHandle  # the one to stream from
    other: JobHandle | None = None  # the one that lost, now cancelled
    reason: Reason | None = None  # why the small model was started, if it was


def spoke(handle: JobHandle) -> bool:
    return handle.record.first_output is not None


async def first_to_answer(
    main: JobHandle,
    start_small: Callable[[Reason], JobHandle],
    switch_at: float,
    clock: Clock,
) -> Answer:
    """Wait for ``main`` until ``switch_at``, then race it against the small model."""
    try:
        await asyncio.wait_for(main.answered.wait(), max(0.0, switch_at - clock.now()))
    except TimeoutError:
        reason: Reason = "late"
    else:
        if spoke(main) or main.outcome not in ("rejected", "failed"):
            return Answer(main)
        reason = "rejected" if main.outcome == "rejected" else "failed"
    small = start_small(reason)
    waits = {asyncio.create_task(h.answered.wait()): h for h in (main, small)}
    pending = set(waits)
    try:
        while pending:
            # Both may be ready in one pass; the main model is preferred then.
            _, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for winner, loser in ((main, small), (small, main)):
                if spoke(winner):
                    loser.cancel("the other model answered first")
                    return Answer(winner, loser, reason)
    finally:
        for task in waits:
            task.cancel()
    return Answer(main, small, reason)  # neither spoke: refused, failed or interrupted
