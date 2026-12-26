"""Gateway mode ``robot``: observations in, action chunks out.

The client says how long its current actions will last (``budget_ms``) and
that is the deadline of the policy call. A newer observation replaces one
that is still waiting for the GPU, since its plan would be older.
"""

from __future__ import annotations

import asyncio
import base64
import io
from typing import Any

import numpy as np
from PIL import Image

from dars.gateway import Handler, Session
from dars.scheduler import JobHandle


def encode_image(image: np.ndarray, quality: int = 90) -> str:
    """JPEG as base64: about 15 kB for a 256 x 256 camera, against 260 kB for raw pixels."""
    out = io.BytesIO()
    Image.fromarray(image).save(out, "JPEG", quality=quality)
    return base64.b64encode(out.getvalue()).decode("ascii")


def decode_image(data: str) -> np.ndarray:
    with Image.open(io.BytesIO(base64.b64decode(data)), formats=["JPEG"]) as image:
        return np.asarray(image.convert("RGB"))


class RobotHandler(Handler):
    def __init__(self, session: Session) -> None:
        super().__init__(session)
        self.task = session.options.options.get("task")
        self.latest: JobHandle | None = None
        self.replies: set[asyncio.Task[None]] = set()

    async def on_obs(self, frame: dict[str, Any]) -> None:
        images = {name: decode_image(im) for name, im in frame.get("images", {}).items()}
        if self.latest is not None and self.latest.record.started is None:
            self.latest.cancel("superseded")
        budget_s = float(frame.get("budget_ms", self.session.options.deadline_ms)) / 1000.0
        self.latest = self.session.submit(
            "policy",
            "policy",
            {
                "observation": {
                    "state": [float(v) for v in frame["values"]],
                    "images": images,
                    "scene": frame.get("scene"),
                },
                "task": self.task,
            },
            budget_s,
            expires=True,  # the robot refuses a plan that comes after it had to stop
        )
        reply = asyncio.create_task(self._reply(self.latest, int(frame.get("tick", 0))))
        self.replies.add(reply)
        reply.add_done_callback(self.replies.discard)

    async def _reply(self, handle: JobHandle, tick: int) -> None:
        async for chunk in handle:
            await self.session.send(
                {
                    "type": "action",
                    "tick": tick,
                    "values": chunk["actions"],
                    "request": handle.id,
                }
            )
        record = await handle.wait()
        await self.session.send_record(record)
        await self.session.send(
            {
                "type": "done",
                "request": handle.id,
                "tick": tick,
                "outcome": record.outcome,
                "seconds": self.session.clock.now() - record.submitted,
            }
        )
