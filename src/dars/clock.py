"""Monotonic clock used for every timestamp in the system.

All times are seconds since an arbitrary origin (``time.perf_counter``).
Keeping one clock object makes it possible to substitute a different one in
tests or replays without touching the scheduler.
"""

from __future__ import annotations

import asyncio
import contextlib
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


def enable_precise_timing() -> None:
    """Make asyncio sleeps accurate to about a millisecond on Windows.

    Windows wakes the event loop on a 15.6 ms timer by default, and the
    proactor loop adds jitter on top. Up to Python 3.12 the loop's own clock
    also moves in steps of 15.6 ms, so a sleep can end that much too early.
    With a 1 ms timer, the selector loop and the precise clock a 20 ms sleep
    takes 20.5 ms median and 21.4 ms worst case, where it took 24 and 48 ms
    before. Other platforms need nothing.
    """
    import sys

    if sys.platform != "win32":
        return
    import ctypes

    with contextlib.suppress(AttributeError, OSError):
        ctypes.windll.winmm.timeBeginPeriod(1)

    class PreciseLoop(asyncio.SelectorEventLoop):
        def __init__(self) -> None:
            super().__init__()
            self._clock_resolution = time.get_clock_info("perf_counter").resolution

        def time(self) -> float:
            return time.perf_counter()

    class PrecisePolicy(asyncio.WindowsSelectorEventLoopPolicy):
        _loop_factory = PreciseLoop

    with contextlib.suppress(RuntimeError):
        asyncio.get_running_loop()
        return  # too late to change the loop
    asyncio.set_event_loop_policy(PrecisePolicy())
