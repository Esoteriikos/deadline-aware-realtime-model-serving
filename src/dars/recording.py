"""Recorded sessions: every frame a client sent, and when, in one JSONL file.

The first line holds the start options. Each later line is one frame with its
time since the session began: ``{"t": 0.02, "audio": "<base64 PCM>"}`` or
``{"t": 1.4, "frame": {"type": "cancel"}}``. Replaying sends the same bytes at
the same times. Turn boundaries are computed from audio time, not arrival
time, so a replay cuts the audio into the same utterances every run.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dars.client import Connection
from dars.protocol import StartOptions, turn_of
from dars.trace import Event, StageRecord, Trace


@dataclass
class Recording:
    options: StartOptions
    frames: list[tuple[float, bytes | dict[str, Any]]] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.frames[-1][0] if self.frames else 0.0

    def save(self, path: str | Path) -> None:
        lines = [json.dumps({"start": self.options.to_frame()})]
        for t, frame in self.frames:
            entry: dict[str, Any] = {"t": round(t, 4)}
            if isinstance(frame, bytes):
                entry["audio"] = base64.b64encode(frame).decode("ascii")
            else:
                entry["frame"] = frame
            lines.append(json.dumps(entry, separators=(",", ":")))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Recording:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        start = json.loads(lines[0])["start"]
        start.pop("session", None)  # a replay gets its own session id
        recording = cls(StartOptions.from_frame(start))
        for line in lines[1:]:
            entry = json.loads(line)
            data = base64.b64decode(entry["audio"]) if "audio" in entry else entry["frame"]
            recording.frames.append((float(entry["t"]), data))
        return recording


@dataclass
class Replay:
    """What came back from one replayed session."""

    session_id: str = ""
    transcripts: list[str] = field(default_factory=list)
    replies: list[str] = field(default_factory=list)  # one per turn, in the order they ended
    records: list[StageRecord] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    audio_bytes: int = 0
    turns_done: int = 0
    interrupted: list[bool] = field(default_factory=list)

    def trace(self) -> Trace:
        return Trace(records=list(self.records), events=list(self.events))

    def event_values(self, kind: str, key: str) -> list[float]:
        return [e.detail[key] for e in self.events if e.kind == kind and key in e.detail]


async def replay(
    url: str,
    recording: Recording,
    speed: float = 1.0,
    timeout_s: float = 60.0,
) -> Replay:
    """Send a recording to a gateway and collect the answers.

    Finishes when every turn that started has ended. ``speed`` above 1 sends
    faster than the original, which shortens tests but changes the load.
    """
    result = Replay()
    turns_started = 0
    sent_all = asyncio.Event()

    async with Connection(url, recording.options) as c:
        result.session_id = c.session_id

        async def receive() -> None:
            nonlocal turns_started
            replies: dict[str, str] = {}  # by turn: an old turn can end after a new one began
            while True:
                if sent_all.is_set() and result.turns_done >= turns_started:
                    return
                try:
                    frame = await c.recv(timeout=0.25)
                except TimeoutError:
                    continue
                if isinstance(frame, bytes):
                    result.audio_bytes += len(frame)
                    continue
                kind = frame["type"]
                if kind == "token":
                    turn = turn_of(frame["request"])
                    replies[turn] = replies.get(turn, "") + frame["text"]
                elif kind == "transcript" and frame.get("final"):
                    result.transcripts.append(frame["text"])
                elif kind == "stage":
                    result.records.append(StageRecord(**frame["record"]))
                elif kind == "event":
                    detail = {k: v for k, v in frame.items() if k not in ("type", "kind", "t")}
                    result.events.append(Event(frame["t"], c.session_id, frame["kind"], detail))
                    turns_started += frame["kind"] == "turn_start"
                elif kind == "done":
                    result.turns_done += 1
                    result.interrupted.append(bool(frame.get("cancelled")))
                    result.replies.append(replies.pop(turn_of(frame["request"]), ""))
                elif kind == "error":
                    raise RuntimeError(frame["message"])

        receiver = asyncio.create_task(receive())
        start = time.perf_counter()
        for t, frame in recording.frames:
            delay = start + t / speed - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            if receiver.done():
                break
            await (c.send_audio(frame) if isinstance(frame, bytes) else c.send(frame))
        # A turn started by the last frame announces itself within a round trip.
        await asyncio.sleep(0.2)
        sent_all.set()
        try:
            await asyncio.wait_for(receiver, timeout_s)
        except TimeoutError:
            raise TimeoutError(
                f"{turns_started - result.turns_done} turns still open after {timeout_s} s"
            ) from None
    return result
