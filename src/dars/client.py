"""Async client for the gateway protocol, used by the CLI tools and tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from websockets.asyncio.client import ClientConnection, connect

from dars import protocol


class Connection:
    def __init__(self, url: str, options: protocol.StartOptions) -> None:
        self.url = url
        self.options = options
        self.ws: ClientConnection | None = None
        self.ready: dict[str, Any] = {}

    async def __aenter__(self) -> Connection:
        await self.open()
        return self

    async def open(self) -> None:
        """Connect and start a session. Call it again after the connection was lost."""
        self.ws = await connect(
            self.url, max_size=None, open_timeout=5, ping_interval=5, ping_timeout=10
        )
        await self.ws.send(protocol.dumps(self.options.to_frame()))
        first = await asyncio.wait_for(self.ws.recv(), 10)
        frame = protocol.loads(first)
        if frame["type"] == "error":
            raise RuntimeError(frame["message"])
        self.ready = frame

    async def __aexit__(self, *exc: object) -> None:
        if self.ws is not None:
            await self.ws.close()

    @property
    def session_id(self) -> str:
        return str(self.ready.get("session", ""))

    async def send(self, frame: dict[str, Any]) -> None:
        assert self.ws is not None
        await self.ws.send(protocol.dumps(frame))

    async def send_text(self, text: str) -> None:
        await self.send({"type": "text", "text": text})

    async def send_audio(self, pcm: bytes) -> None:
        assert self.ws is not None
        await self.ws.send(pcm)

    async def cancel(self) -> None:
        await self.send({"type": "cancel"})

    async def end(self) -> None:
        await self.send({"type": "end"})

    async def recv(self, timeout: float | None = None) -> dict[str, Any] | bytes:
        """Next frame: a dict for JSON, bytes for audio."""
        assert self.ws is not None
        msg = await asyncio.wait_for(self.ws.recv(), timeout)
        if isinstance(msg, bytes):
            return msg
        return protocol.loads(msg)

    async def frames(self) -> AsyncIterator[dict[str, Any] | bytes]:
        assert self.ws is not None
        async for msg in self.ws:
            yield msg if isinstance(msg, bytes) else protocol.loads(msg)

    async def collect_until_done(self, timeout: float = 30.0) -> list[dict[str, Any] | bytes]:
        """Read frames until a ``done`` frame arrives."""
        out: list[dict[str, Any] | bytes] = []
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        while True:
            frame = await self.recv(timeout=max(0.0, end - loop.time()))
            out.append(frame)
            if isinstance(frame, dict) and frame["type"] in ("done", "error"):
                return out
