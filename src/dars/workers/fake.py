"""A deterministic worker for scheduler tests and replays.

Each step waits ``step_seconds`` (simulated compute) and yields a predictable
token. With ``busy=True`` the wait is a real CPU spin in a thread, which is
closer to how a CPU model behaves under contention.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

from dars.workers.base import CancelToken, Worker


class FakeWorker(Worker):
    def __init__(
        self,
        name: str = "fake",
        step_seconds: float = 0.01,
        default_steps: int = 5,
        busy: bool = False,
        slots: int = 1,
    ) -> None:
        self.name = name
        self.step_seconds = step_seconds
        self.default_steps = default_steps
        self.busy = busy
        self.slots = slots
        self.steps_run = 0

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        return float(inputs.get("step_seconds", self.step_seconds))

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        return int(inputs.get("steps", self.default_steps))

    async def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        steps = int(inputs.get("steps", self.default_steps))
        step_seconds = float(inputs.get("step_seconds", self.step_seconds))
        label = str(inputs.get("label", "out"))
        for i in range(steps):
            if cancel.cancelled:
                return
            if self.busy:
                await asyncio.to_thread(_spin, step_seconds)
            else:
                await asyncio.sleep(step_seconds)
            self.steps_run += 1
            yield f"{label}-{i}"


def _spin(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass
