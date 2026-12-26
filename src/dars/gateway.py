"""Streaming WebSocket gateway: one process, one scheduler, many sessions.

Each connection becomes a :class:`Session` whose frames are routed to a
:class:`Handler` chosen by the ``mode`` in the start frame. Handlers submit
work to the shared scheduler and stream results back. Disconnecting cancels
everything the session had in flight.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from dars import protocol
from dars.recording import Recording
from dars.scheduler import JobHandle, Scheduler
from dars.trace import StageRecord

log = logging.getLogger(__name__)

MAX_FRAME = 4 * 2**20  # bytes; three camera frames need about 60 kB


class Session:
    """What a handler sees: identity, options, the scheduler and a way to send."""

    def __init__(
        self,
        session_id: str,
        options: protocol.StartOptions,
        scheduler: Scheduler,
        send_json: Callable[[dict[str, Any]], Awaitable[None]],
        send_bytes: Callable[[bytes], Awaitable[None]],
        output_sample_rate: int = 24000,
    ) -> None:
        self.output_sample_rate = output_sample_rate
        self.id = session_id
        self.options = options
        self.scheduler = scheduler
        self._send_json = send_json
        self._send_bytes = send_bytes
        self.closed = False

    @property
    def clock(self):
        return self.scheduler.clock

    @property
    def trace(self):
        return self.scheduler.trace

    def budget(self, stage: str, default_ms: float) -> float:
        """Stage budget in seconds."""
        return self.options.budgets_ms.get(stage, default_ms) / 1000.0

    async def send(self, frame: dict[str, Any]) -> None:
        if not self.closed:
            await self._send_json(frame)

    async def send_audio(self, pcm: bytes) -> None:
        if not self.closed:
            await self._send_bytes(pcm)

    async def send_record(self, record: StageRecord) -> None:
        await self.send({"type": "stage", "record": asdict(record)})

    async def event(self, kind: str, **detail: Any) -> None:
        ev = self.trace.event(self.clock.now(), self.id, kind, **detail)
        await self.send({"type": "event", "kind": kind, "t": ev.t, **detail})

    def submit(
        self,
        stage: str,
        resource: str,
        inputs: dict[str, Any],
        budget_s: float,
        request_id: str | None = None,
        pace: float | None = None,
        deadline_on: str = "end",
        droppable: bool = True,
        expires: bool = False,
    ) -> JobHandle:
        """Submit a stage whose deadline is ``budget_s`` from now."""
        now = self.clock.now()
        return self.scheduler.submit(
            self.id,
            stage,
            resource,
            inputs,
            deadline=now + budget_s,
            budget=budget_s,
            request_id=request_id,
            pace=pace,
            deadline_on=deadline_on,  # type: ignore[arg-type]
            droppable=droppable,
            expires=expires,
        )


class Handler:
    """Per-session behaviour. Override what the mode needs."""

    def __init__(self, session: Session) -> None:
        self.session = session

    async def start(self) -> dict[str, Any]:
        """Extra fields for the ``ready`` frame."""
        return {}

    async def on_text(self, text: str) -> None:
        await self.session.send({"type": "error", "message": "text input not supported"})

    async def on_audio(self, pcm: bytes) -> None:
        await self.session.send({"type": "error", "message": "audio input not supported"})

    async def on_obs(self, frame: dict[str, Any]) -> None:
        await self.session.send({"type": "error", "message": "observations not supported"})

    async def on_cancel(self) -> None:
        self.session.scheduler.cancel_session(self.session.id, "cancel")

    async def on_end(self) -> None:
        return None

    async def close(self) -> None:
        self.session.scheduler.cancel_session(self.session.id, "disconnect")


HandlerFactory = Callable[[Session], Handler]


def default_handlers() -> dict[str, HandlerFactory]:
    """Every mode this build knows. Imported lazily to avoid import cycles."""
    from dars.robot.handler import RobotHandler
    from dars.voice.pipeline import VoiceHandler

    return {"voice": VoiceHandler, "robot": RobotHandler}


class Gateway:
    def __init__(
        self,
        scheduler: Scheduler,
        handlers: dict[str, HandlerFactory] | None = None,
        host: str = "127.0.0.1",
        port: int = 8790,
        input_sample_rate: int = protocol.INPUT_SAMPLE_RATE,
        output_sample_rate: int | None = None,
        record_dir: str | Path | None = None,
    ) -> None:
        self.scheduler = scheduler
        self.handlers: dict[str, HandlerFactory] = default_handlers()
        if handlers:
            self.handlers.update(handlers)
        self.host = host
        self.port = port
        self.input_sample_rate = input_sample_rate
        if output_sample_rate is None:
            tts = scheduler.resources.get("tts")
            output_sample_rate = getattr(tts.workers[0], "sample_rate", 24000) if tts else 24000
        self.output_sample_rate = output_sample_rate
        self.record_dir = None if record_dir is None else Path(record_dir)
        self.server: Server | None = None
        self.sessions: dict[str, Session] = {}

    @property
    def url(self) -> str:
        assert self.server is not None, "gateway not started"
        host, port = self.server.sockets[0].getsockname()[:2]  # type: ignore[union-attr]
        return f"ws://{host}:{port}"

    async def start(self) -> None:
        await self.scheduler.start()
        self.server = await serve(
            self._connection,
            self.host,
            self.port,
            max_size=MAX_FRAME,
            ping_interval=5,  # finds clients that vanished without a goodbye
            ping_timeout=10,
        )
        log.info("gateway listening on %s", self.url)

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None
        await self.scheduler.stop()

    async def serve_forever(self) -> None:
        await self.start()
        assert self.server is not None
        await self.server.wait_closed()

    async def __aenter__(self) -> Gateway:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    async def _connection(self, ws: ServerConnection) -> None:
        session: Session | None = None
        handler: Handler | None = None
        recording: Recording | None = None
        tasks: set[asyncio.Task[None]] = set()
        try:
            first = await ws.recv()
            if isinstance(first, bytes):
                raise ValueError("first frame must be a JSON start frame")
            frame = protocol.loads(first)
            if frame["type"] != "start":
                raise ValueError("first frame must have type 'start'")
            options = protocol.StartOptions.from_frame(frame)
            if options.mode not in self.handlers:
                raise ValueError(f"unknown mode {options.mode!r}")
            session_id = options.session or uuid.uuid4().hex[:8]
            if session_id in self.sessions:
                raise ValueError(f"session {session_id!r} is already connected")
            session = Session(
                session_id,
                options,
                self.scheduler,
                lambda f: ws.send(protocol.dumps(f)),
                ws.send,
                self.output_sample_rate,
            )
            self.sessions[session_id] = session
            handler = self.handlers[options.mode](session)
            if self.record_dir is not None:
                recording = Recording(options)
                began = self.scheduler.clock.now()
            extra = await handler.start()
            await session.send(
                {
                    "type": "ready",
                    "session": session_id,
                    "sample_rate": self.input_sample_rate,
                    "output_sample_rate": self.output_sample_rate,
                    **extra,
                }
            )
            async for message in ws:
                if recording is not None:
                    data = message if isinstance(message, bytes) else protocol.loads(message)
                    recording.frames.append((self.scheduler.clock.now() - began, data))
                if isinstance(message, bytes):
                    await handler.on_audio(message)
                    continue
                frame = protocol.loads(message)
                kind = frame["type"]
                if kind == "text":
                    # Text turns run concurrently so a cancel frame can arrive mid-turn.
                    task = asyncio.create_task(handler.on_text(str(frame.get("text", ""))))
                    tasks.add(task)
                    task.add_done_callback(tasks.discard)
                elif kind == "obs":
                    await handler.on_obs(frame)
                elif kind == "cancel":
                    await handler.on_cancel()
                elif kind == "end":
                    await handler.on_end()
                else:
                    await session.send({"type": "error", "message": f"unknown frame {kind!r}"})
        except ConnectionClosed:
            pass
        except Exception as exc:  # noqa: BLE001 - report to the client, keep serving
            log.warning("session error: %r", exc)
            try:
                await ws.send(protocol.dumps({"type": "error", "message": str(exc)}))
            except ConnectionClosed:
                pass
        finally:
            if session is not None:
                session.closed = True
                self.sessions.pop(session.id, None)
                if recording is not None:
                    recording.save(self.record_dir / f"{session.id}.jsonl")
            if handler is not None:
                await handler.close()
            for t in tasks:
                t.cancel()
