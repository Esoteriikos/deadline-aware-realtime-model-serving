"""Command line voice client: play a WAV as if spoken, record the reply.

Audio is sent in 20 ms frames at real-time pace (or faster with ``rate``),
followed by half a second of silence so the gateway hears the utterance end.
With ``interrupt`` a second WAV is spoken once the reply has started, which
exercises barge-in; the client measures how long reply audio kept arriving
after it began interrupting.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dars.audio import duration_s, read_wav, silence, write_wav
from dars.client import Connection
from dars.protocol import INPUT_SAMPLE_RATE, StartOptions
from dars.trace import Event, StageRecord, Trace

FRAME_S = 0.02


@dataclass
class TurnResult:
    transcript: str = ""
    reply: str = ""
    cancelled: bool = False
    first_audio_ms: float | None = None  # client-side: speech end sent -> first audio received
    audio: bytearray = field(default_factory=bytearray)


@dataclass
class TalkResult:
    turns: list[TurnResult]
    records: list[StageRecord]
    events: list[Event]
    barge_in_client_ms: float | None = None  # first interrupt frame sent -> last reply audio
    barge_in_server_ms: float | None = None
    output_rate: int = 22050

    def trace(self) -> Trace:
        return Trace(records=list(self.records), events=list(self.events), meta={"source": "talk"})


async def talk(
    url: str,
    utterances: list[bytes | str],
    options: StartOptions,
    rate: float = 1.0,
    interrupt_after_s: float = 0.3,
    on_frame=None,
) -> TalkResult:
    """Speak each utterance (PCM16 bytes at 16 kHz, or text) and collect replies.

    The second and later utterances are spoken ``interrupt_after_s`` after the
    previous reply's first audio arrives, as interruptions.
    """
    result = TalkResult(turns=[], records=[], events=[])
    state: dict[str, Any] = {
        "speech_end_sent": None,
        "first_audio": None,
        "last_audio": None,
        "interrupt_sent": None,
        "interrupted_last_audio": None,
        "dones": 0,
    }
    first_audio_event = asyncio.Event()

    async def speak(pcm: bytes) -> None:
        n = int(FRAME_S * INPUT_SAMPLE_RATE) * 2
        pace = FRAME_S / max(rate, 1e-6)
        next_t = time.perf_counter()
        for i in range(0, len(pcm), n):
            await c.send_audio(pcm[i : i + n])
            next_t += pace
            delay = next_t - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
        state["speech_end_sent"] = time.perf_counter()
        tail = silence(0.5, INPUT_SAMPLE_RATE)
        for i in range(0, len(tail), n):
            await c.send_audio(tail[i : i + n])
            next_t += pace
            delay = next_t - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)

    async def receive() -> None:
        turn = TurnResult()
        result.turns.append(turn)
        while state["dones"] < len(utterances):
            frame = await c.recv(timeout=120)
            if on_frame is not None:
                on_frame(frame)
            now = time.perf_counter()
            if isinstance(frame, bytes):
                turn.audio.extend(frame)
                state["last_audio"] = now
                if state["first_audio"] is None:
                    state["first_audio"] = now
                    if state["speech_end_sent"] is not None:
                        turn.first_audio_ms = (now - state["speech_end_sent"]) * 1000.0
                    first_audio_event.set()
                continue
            kind = frame["type"]
            if kind == "transcript" and frame.get("final"):
                turn.transcript = frame["text"]
            elif kind == "token":
                turn.reply += frame["text"]
            elif kind == "stage":
                result.records.append(StageRecord(**frame["record"]))
            elif kind == "event":
                detail = {k: v for k, v in frame.items() if k not in ("type", "kind", "t")}
                result.events.append(Event(frame["t"], c.session_id, frame["kind"], detail))
                if frame["kind"] == "barge_in":
                    result.barge_in_server_ms = frame.get("latency_ms")
            elif kind == "done":
                turn.cancelled = bool(frame.get("cancelled"))
                if turn.cancelled:
                    state["interrupted_last_audio"] = state["last_audio"]
                state["dones"] += 1
                if state["dones"] < len(utterances):
                    turn = TurnResult()
                    result.turns.append(turn)
                    state["first_audio"] = None
                    first_audio_event.clear()
            elif kind == "error":
                raise RuntimeError(frame["message"])

    async with Connection(url, options) as c:
        result.output_rate = int(c.ready.get("output_sample_rate", 22050))
        receiver = asyncio.create_task(receive())
        for i, utterance in enumerate(utterances):
            if i > 0:
                await first_audio_event.wait()
                await asyncio.sleep(interrupt_after_s)
                state["interrupt_sent"] = time.perf_counter()
            if isinstance(utterance, str):
                state["speech_end_sent"] = time.perf_counter()
                await c.send_text(utterance)
            else:
                await speak(utterance)
        await receiver
    if state["interrupt_sent"] is not None:
        # Audio of the interrupted reply that still arrived after we started talking.
        last = state["interrupted_last_audio"]
        result.barge_in_client_ms = (
            max(0.0, (last - state["interrupt_sent"]) * 1000.0) if last is not None else 0.0
        )
    return result


def load_utterance(spec: str) -> bytes | str:
    """A path to a WAV becomes PCM; anything else is text."""
    path = Path(spec)
    if path.suffix.lower() == ".wav" and path.exists():
        return read_wav(path, INPUT_SAMPLE_RATE)
    return spec


def format_report(result: TalkResult) -> str:
    lines = []
    for i, turn in enumerate(result.turns, 1):
        lines.append(f"turn {i}{' (interrupted)' if turn.cancelled else ''}")
        if turn.transcript:
            lines.append(f"  heard:  {turn.transcript}")
        lines.append(f"  reply:  {turn.reply.strip()}")
        audio_s = duration_s(bytes(turn.audio), result.output_rate)
        fa = f"{turn.first_audio_ms:.0f} ms" if turn.first_audio_ms is not None else "none"
        lines.append(f"  first audio after speech end: {fa}; reply audio: {audio_s:.2f} s")
    if result.barge_in_server_ms is not None:
        lines.append(
            f"barge-in: gateway stopped all work in {result.barge_in_server_ms:.0f} ms; "
            f"reply audio kept arriving for {result.barge_in_client_ms or 0:.0f} ms at the client"
        )
    lines.append("")
    lines.append(f"{'stage':<22}{'wait':>8}{'first':>8}{'total':>8}{'budget':>8}  outcome")
    for r in result.records:
        wait = _ms(r.wait)
        first = _ms(r.time_to_first_output)
        total = _ms(None if r.ended is None else r.ended - r.submitted)
        budget = _ms(r.budget)
        met = "" if r.met is None else (" met" if r.met else " MISSED")
        lines.append(
            f"{r.request_id.split('/', 1)[-1]:<22}{wait:>8}{first:>8}{total:>8}{budget:>8}"
            f"  {r.outcome}{met}"
        )
    return "\n".join(lines)


def _ms(x: float | None) -> str:
    return "-" if x is None else f"{x * 1000:.0f}"


def save_reply(result: TalkResult, path: str | Path) -> None:
    audio = b"".join(bytes(t.audio) for t in result.turns)
    write_wav(path, audio, result.output_rate)
