"""Frames exchanged between client and gateway over one WebSocket.

Text frames are JSON objects with a ``type``. Binary frames are raw audio:
16-bit little-endian PCM, mono, at the sample rate given in ``ready``.

Client to gateway::

    {"type": "start", "mode": "voice|robot", "deadline_ms": 1500,
     "budgets_ms": {"stt": 300, "llm": 500, "tts": 200}, "session": "optional"}
    {"type": "text", "text": "..."}          a typed utterance
    {"type": "obs", "tick": 7, "values": [...], "budget_ms": 400,
     "images": {"camera1": {"shape": [256, 256, 3], "data": "<base64>"}}}
                                              or "scene" for a planner without cameras
    {"type": "cancel"}                        interrupt whatever is being produced
    {"type": "end"}                           no more input for this utterance
    <binary>                                  audio from the microphone

Gateway to client::

    {"type": "ready", "session": "...", "sample_rate": 16000, "output_sample_rate": 22050}
    {"type": "token", "text": "...", "request": "..."}
    {"type": "transcript", "text": "...", "request": "...", "final": true}
    {"type": "action", "tick": 7, "values": [[...], ...], "request": "..."}
    {"type": "audio_start", "request": "..."}   followed by binary PCM chunks
    {"type": "audio_end", "request": "..."}
    {"type": "stage", "record": {...}}         a finished StageRecord
    {"type": "event", "kind": "...", "t": 0.0, ...}
    {"type": "done", "request": "...", "cancelled": false, "outcome": "done"}

A voice turn's ``outcome`` is ``done``, ``interrupted``, ``rejected`` or ``failed``.

Reply audio is sent at playback speed, slightly ahead. On a ``barge_in``
event, or a ``done`` with ``cancelled``, the client drops what it has not
played yet.

Always possible::

    {"type": "error", "message": "..."}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

INPUT_SAMPLE_RATE = 16000


@dataclass
class StartOptions:
    mode: str = "voice"
    deadline_ms: float = 1500.0
    budgets_ms: dict[str, float] = field(default_factory=dict)
    session: str | None = None
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_frame(cls, frame: dict[str, Any]) -> StartOptions:
        known = {"type", "mode", "deadline_ms", "budgets_ms", "session"}
        return cls(
            mode=str(frame.get("mode", "voice")),
            deadline_ms=float(frame.get("deadline_ms", 1500.0)),
            budgets_ms={k: float(v) for k, v in dict(frame.get("budgets_ms", {})).items()},
            session=frame.get("session"),
            options={k: v for k, v in frame.items() if k not in known},
        )

    def to_frame(self) -> dict[str, Any]:
        frame: dict[str, Any] = {
            "type": "start",
            "mode": self.mode,
            "deadline_ms": self.deadline_ms,
            "budgets_ms": self.budgets_ms,
        }
        if self.session:
            frame["session"] = self.session
        frame.update(self.options)
        return frame


def dumps(frame: dict[str, Any]) -> str:
    return json.dumps(frame, separators=(",", ":"))


def loads(text: str | bytes) -> dict[str, Any]:
    frame = json.loads(text)
    if not isinstance(frame, dict) or "type" not in frame:
        raise ValueError("frame must be a JSON object with a 'type'")
    return frame


def turn_of(request: str) -> str:
    """The turn a voice request belongs to: ``s1/t2/tts0`` and ``s1/t2`` give ``s1/t2``."""
    head, _, tail = request.rpartition("/")
    return request if tail[:1] == "t" and tail[1:].isdigit() else head
