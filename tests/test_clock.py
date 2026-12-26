"""Sleeps must not end early: ticks, padded latencies and deadlines rely on it."""

from __future__ import annotations

import asyncio
import time


async def test_sleep_never_ends_early():
    async def one(seconds: float) -> float:
        began = time.perf_counter()
        await asyncio.sleep(seconds)
        return time.perf_counter() - began - seconds

    early = [await one(0.001 * n) for n in range(1, 30)]
    assert min(early) > -0.0005
