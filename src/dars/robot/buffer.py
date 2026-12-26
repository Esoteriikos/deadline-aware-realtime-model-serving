"""Pure control-loop logic: which action to run at each tick, and when to stop.

Time is counted in control ticks. A policy call made from the observation of
tick ``k`` returns a chunk whose action ``i`` is meant for tick ``k + i``. By
the time it arrives some of those ticks have passed; they are skipped, and
the rest replaces what was left of the previous chunk.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

Action = list[float]
Mode = Literal["run", "hold", "stop"]


def usable(plan: object, joints: int) -> bool:
    """A non-empty list of actions with one finite number per joint."""
    return (
        isinstance(plan, list)
        and len(plan) > 0
        and all(isinstance(a, list) and len(a) == joints for a in plan)
        and all(isinstance(v, int | float) and math.isfinite(v) for a in plan for v in a)
    )


@dataclass
class ActionBuffer:
    """Actions for upcoming ticks, with a safe stop when they run out.

    With ``chunking=False`` only the first action of each chunk is used, on
    the tick it arrives: one policy call per action, the baseline.

    An empty buffer first *holds* the last commanded pose. After
    ``stop_after`` empty ticks it is a *safe stop*: the caller brakes, and
    answers to observations taken before the stop are refused, because the
    robot is no longer where those plans assumed.
    """

    stop_after: int = 5
    chunking: bool = True
    actions: list[Action] = field(default_factory=list)
    first_tick: int = 0
    empty_ticks: int = 0
    stopped_at: int | None = None
    started: bool = False
    stops: int = 0
    skipped: int = 0
    refused: int = 0

    def push(self, chunk: list[Action], observed_tick: int, now_tick: int) -> bool:
        """Install a chunk. ``now_tick`` is the next tick to run. False if unusable."""
        if self.stopped_at is not None and observed_tick < self.stopped_at:
            self.refused += 1
            return False
        if not self.chunking:
            self.actions, self.first_tick = chunk[:1], now_tick
            return bool(chunk)
        late = max(0, now_tick - observed_tick)
        self.skipped += min(late, len(chunk))
        if late >= len(chunk):
            self.refused += 1
            return False
        self.actions, self.first_tick = chunk[late:], observed_tick + late
        return True

    def remaining(self, now_tick: int) -> int:
        """Ticks from ``now_tick`` on that already have an action."""
        return max(0, self.first_tick + len(self.actions) - now_tick)

    def take(self, tick: int) -> tuple[Mode, Action | None]:
        """What to do at ``tick``: run an action, hold the last pose, or stop."""
        i = tick - self.first_tick
        if 0 <= i < len(self.actions):
            self.empty_ticks = 0
            self.stopped_at = None
            self.started = True
            return "run", self.actions[i]
        if not self.started:
            return "hold", None  # still waiting for the first plan; nothing to stop
        self.empty_ticks += 1
        if self.empty_ticks <= self.stop_after:
            return "hold", None
        if self.stopped_at is None:
            self.stopped_at = tick
            self.stops += 1
        return "stop", None
