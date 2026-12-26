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

from dars.audio import duration_s, read_wav, silence, write_wav
from dars.client import Connection
from dars.protocol import INPUT_SAMPLE_RATE, StartOptions, turn_of
from dars.trace import Event, StageRecord, Trace
from dars.viewer import table

FRAME_S = 0.02


@dataclass
class TurnResult:
    transcript: str = ""
    reply: str = ""
    cancelled: bool = False
    first_audio_ms: float | None = None  # client-side: speech end sent -> first audio received
    audio: bytearray = field(default_factory=bytearray)
    last_audio: float = 0.0
    answered: asyncio.Event = field(default_factory=asyncio.Event, repr=False)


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
    speech_end_sent = interrupt_sent = 0.0
    turns: dict[str, TurnResult] = {}  # by turn id: an old turn can end after a new one began
    # Set per utterance once its turn is heard or over, which is when the next one may start.
    answered = [asyncio.Event() for _ in utterances]

    async def speak(pcm: bytes) -> None:
        nonlocal speech_end_sent
        n = int(FRAME_S * INPUT_SAMPLE_RATE) * 2
        pace = FRAME_S / max(rate, 1e-6)
        next_t = time.perf_counter()
        for i in range(0, len(pcm), n):
            await c.send_audio(pcm[i : i + n])
            next_t += pace
            delay = next_t - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
        speech_end_sent = time.perf_counter()
        tail = silence(0.5, INPUT_SAMPLE_RATE)
        for i in range(0, len(tail), n):
            await c.send_audio(tail[i : i + n])
            next_t += pace
            delay = next_t - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)

    async def receive() -> None:
        speaking = TurnResult()  # whose audio is arriving, as told by audio_start
        over = 0
        while over < len(utterances):
            frame = await c.recv(timeout=120)
            if on_frame is not None:
                on_frame(frame)
            now = time.perf_counter()
            if isinstance(frame, bytes):
                speaking.audio.extend(frame)
                speaking.last_audio = now
                if speaking.first_audio_ms is None:
                    speaking.first_audio_ms = (now - speech_end_sent) * 1000.0
                    speaking.answered.set()
                continue
            kind = frame["type"]
            if kind == "event":
                detail = {k: v for k, v in frame.items() if k not in ("type", "kind", "t")}
                result.events.append(Event(frame["t"], c.session_id, frame["kind"], detail))
                if frame["kind"] == "turn_start":
                    turn = TurnResult()
                    if len(result.turns) < len(answered):
                        turn.answered = answered[len(result.turns)]
                    turns[frame["turn"]] = turn
                    result.turns.append(turn)
                elif frame["kind"] == "barge_in":
                    result.barge_in_server_ms = frame["latency_ms"]
            elif kind == "stage":
                result.records.append(StageRecord(**frame["record"]))
            elif kind == "error":
                raise RuntimeError(frame["message"])
            elif kind in ("transcript", "token", "audio_start", "done"):
                turn = turns[turn_of(frame["request"])]
                if kind == "transcript" and frame["final"]:
                    turn.transcript = frame["text"]
                elif kind == "token":
                    turn.reply += frame["text"]
                elif kind == "audio_start":
                    speaking = turn
                elif kind == "done":
                    turn.cancelled = bool(frame.get("cancelled"))
                    turn.answered.set()
                    over += 1

    async def send() -> None:
        nonlocal speech_end_sent, interrupt_sent
        for i, utterance in enumerate(utterances):
            if i > 0:
                await answered[i - 1].wait()
                await asyncio.sleep(interrupt_after_s)
                interrupt_sent = time.perf_counter()
            if isinstance(utterance, str):
                speech_end_sent = time.perf_counter()
                await c.send_text(utterance)
            else:
                await speak(utterance)

    async with Connection(url, options) as c:
        result.output_rate = int(c.ready.get("output_sample_rate", 24000))
        receiver, sender = asyncio.create_task(receive()), asyncio.create_task(send())
        try:
            await asyncio.wait({receiver, sender}, return_when=asyncio.FIRST_EXCEPTION)
            for task in (receiver, sender):
                if task.done():
                    task.result()
        finally:
            receiver.cancel()
            sender.cancel()
    if len(result.turns) > 1 and result.barge_in_server_ms is not None:
        # Audio of the interrupted reply that still arrived after we started talking.
        last = result.turns[-2].last_audio
        result.barge_in_client_ms = max(0.0, (last - interrupt_sent) * 1000.0)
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
    lines.append(table(result.records))
    return "\n".join(lines)


def save_reply(result: TalkResult, path: str | Path) -> None:
    audio = b"".join(bytes(t.audio) for t in result.turns)
    write_wav(path, audio, result.output_rate)
