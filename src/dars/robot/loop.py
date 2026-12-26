"""The robot's side: a fixed-rate loop that never waits for the policy.

Every tick runs an action, holds, or brakes. Observations go out while the
arm keeps moving on the plan it has. The deadline sent with each one is the
time left until the arm would have to stop: a plan later than that is
useless, because a stopped arm refuses plans made before it stopped.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from dataclasses import asdict, dataclass
from statistics import median
from typing import Any, Literal

from websockets.exceptions import ConnectionClosed, WebSocketException

from dars.client import Connection
from dars.robot.arm import JOINTS, ReachArm
from dars.robot.buffer import ActionBuffer, usable
from dars.robot.handler import encode_image

REACH_M = 0.03  # tip this close to the target counts as on target
REACH_TICKS = 20  # for this many ticks in a row
RETRY_TICKS = 3  # wait this long before asking again after a refusal
RECONNECT_S = 0.25  # between attempts

Planning = Literal["single", "chunks", "early"]
PLANNING: dict[Planning, str] = {
    "single": "one action per call",
    "chunks": "chunks, next when empty",
    "early": "chunks, planned early",
}


@dataclass
class EpisodeResult:
    seed: int
    planning: Planning
    ticks: int
    success: bool
    on_target: float  # share of ticks within REACH_M
    mean_error_m: float
    safe_stops: int
    stopped_ticks: int
    held_ticks: int
    plans_used: int
    plans_refused: int
    plans_invalid: int
    reconnects: int
    late_ticks: int  # control ticks that started more than half a period late
    network_ms: float | None  # median time per request spent outside the gateway

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


async def run_episode(
    connection: Connection,
    arm: ReachArm,
    seed: int = 0,
    seconds: float = 8.0,
    planning: Planning = "early",
    replan_every: int = 10,
    stop_after: int = 5,
    idle_budget_s: float = 2.0,
    cameras: bool = True,
    scene: bool = False,
    count_network: bool = True,
) -> EpisodeResult:
    """One episode. ``planning`` says how plans are used and when they are asked for.

    ``single`` uses the first action of a plan and asks again. ``chunks`` runs
    ``replan_every`` actions, then asks for the next plan. ``early`` asks just
    as often, but while the current plan still runs, and keeps the rest of it
    in case the next one is late.

    The gateway only sees a request once it has arrived. With ``count_network``
    the budget sent along is shortened by the slowest of the last few round
    trips, without the time the gateway itself reports.
    """
    arm.reset(seed)
    if cameras:
        arm.images()  # the first render sets up OpenGL, which takes seconds
    buffer = ActionBuffer(stop_after=stop_after, chunking=planning != "single")
    ticks = round(seconds / arm.dt)
    now = 0  # next tick to run
    waiting_for: int | None = None
    retry_at = 0
    used = invalid = reconnects = 0
    online = True
    sent_at: dict[int, float] = {}  # by tick
    recent: deque[float] = deque([0.0], maxlen=5)
    network: list[float] = []

    async def receive() -> None:
        nonlocal waiting_for, used, invalid, retry_at
        async for frame in connection.frames():
            if not isinstance(frame, dict):
                continue
            if frame["type"] == "action":
                plan, tick = frame["values"], int(frame["tick"])
                if not usable(plan, JOINTS):
                    invalid += 1
                    continue
                if planning == "chunks":
                    plan = plan[: now - tick + replan_every]
                used += buffer.push(plan, tick, now)
            elif frame["type"] == "done" and frame["tick"] in sent_at:
                outside = time.perf_counter() - sent_at.pop(frame["tick"]) - frame["seconds"]
                recent.append(outside)
                network.append(outside)
                if frame["tick"] != waiting_for:
                    continue
                waiting_for = None
                if frame["outcome"] in ("rejected", "failed"):
                    retry_at = now + RETRY_TICKS
            elif frame["type"] == "error":
                raise RuntimeError(frame["message"])

    async def stay_connected() -> None:
        """Receive, and reconnect when the gateway goes away. The loop runs on meanwhile."""
        nonlocal waiting_for, online, reconnects
        while True:
            with contextlib.suppress(ConnectionClosed):
                await receive()
            online, waiting_for = False, None
            sent_at.clear()
            while not online:
                await asyncio.sleep(RECONNECT_S)
                with contextlib.suppress(OSError, TimeoutError, WebSocketException):
                    await connection.open()
                    online = True
            reconnects += 1

    async def send(obs: dict[str, Any]) -> None:
        if cameras:
            images = await arm.images_async()
            obs["images"] = {name: encode_image(image) for name, image in images.items()}
        with contextlib.suppress(ConnectionClosed):
            await connection.send(obs)

    receiver = asyncio.create_task(stay_connected())
    sender: asyncio.Task[None] | None = None
    last_request = -replan_every
    errors: list[float] = []
    run = best_run = held = stopped = late = 0
    start = time.perf_counter()
    try:
        for tick in range(ticks):
            now = tick
            due = start + tick * arm.dt
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
            late += time.perf_counter() - due > arm.dt / 2
            if receiver.done():
                receiver.result()  # raises what the gateway or the plan reader reported

            was_stopped = buffer.stopped_at is not None
            mode, action = buffer.take(tick)
            now = tick + 1
            if mode == "run":
                arm.command(action)
            elif mode == "stop":
                stopped += 1
                if not was_stopped:
                    arm.brake()
                    waiting_for = None  # whatever is in flight was planned before the stop
            elif buffer.started:
                held += 1

            left = buffer.remaining(tick)
            wanted = left == 0 or (planning == "early" and tick - last_request >= replan_every)
            idle = online and waiting_for is None and (sender is None or sender.done())
            if idle and wanted and tick >= retry_at:
                if buffer.stopped_at is not None or not buffer.started:
                    budget_s = idle_budget_s
                else:
                    budget_s = (left + stop_after - buffer.empty_ticks) * arm.dt
                obs: dict[str, Any] = {
                    "type": "obs",
                    "tick": tick,
                    "values": arm.state.tolist(),
                    "budget_ms": (budget_s - max(recent) * count_network) * 1000.0,
                }
                if scene:
                    obs["scene"] = arm.scene()
                sent_at[tick] = time.perf_counter()
                # Rendering and a slow uplink take many ticks, and the arm cannot wait.
                sender = asyncio.create_task(send(obs))
                waiting_for = last_request = tick
            arm.tick()

            errors.append(arm.error)
            run = run + 1 if arm.error <= REACH_M else 0
            best_run = max(best_run, run)
    finally:
        for task in (receiver, sender):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
    return EpisodeResult(
        seed=seed,
        planning=planning,
        ticks=ticks,
        success=best_run >= REACH_TICKS,
        on_target=sum(e <= REACH_M for e in errors) / len(errors),
        mean_error_m=sum(errors) / len(errors),
        safe_stops=buffer.stops,
        stopped_ticks=stopped,
        held_ticks=held,
        plans_used=used,
        plans_refused=buffer.refused,
        plans_invalid=invalid,
        reconnects=reconnects,
        late_ticks=late,
        network_ms=1000 * median(network) if network else None,
    )
