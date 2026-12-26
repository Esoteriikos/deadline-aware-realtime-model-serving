"""Monotonic clock used for every timestamp in the system.

All times are seconds since an arbitrary origin (``time.perf_counter``).
Keeping one clock object makes it possible to substitute a different one in
tests or replays without touching the scheduler.
"""

from __future__ import annotations

import asyncio
import time


class Clock:
    """Wall-independent monotonic clock with an async sleep."""

    def __init__(self) -> None:
        self._origin = time.perf_counter()

    def now(self) -> float:
        """Seconds since this clock was created."""
        return time.perf_counter() - self._origin

    async def sleep(self, seconds: float) -> None:
        if seconds > 0:
            await asyncio.sleep(seconds)


def ms(seconds: float | None) -> float | None:
    """Seconds to milliseconds, keeping ``None``."""
    return None if seconds is None else seconds * 1000.0
