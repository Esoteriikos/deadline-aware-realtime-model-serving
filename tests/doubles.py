"""Test doubles for the scheduler, gateway and voice pipeline.

They produce the right shape of output (a transcript, a stream of words,
PCM audio, action chunks) with configurable compute time, so the ordering,
preemption, cancellation and streaming logic can be checked without a
model. They live here, under tests, and are not part of the package.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

from dars.audio import duration_s, silence, tone
from dars.gateway import Handler
from dars.workers.base import CancelToken, Worker

CANNED_REPLY = (
    "I heard you. This is a canned reply from the test language model, "
    "long enough to split into two sentences. Here is the second one."
)


class StepWorker(Worker):
    """Yields ``steps`` labelled outputs, each after ``step_seconds``."""

    def __init__(
        self,
        name: str = "step",
        step_seconds: float = 0.01,
        default_steps: int = 5,
        busy: bool = False,
        slots: int = 1,
    ) -> None:
        self.name = name
        self.step_seconds = step_seconds
        self.default_steps = default_steps
        self.busy = busy
        self.slots = slots
        self.steps_run = 0

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        return float(inputs.get("step_seconds", self.step_seconds))

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        return int(inputs.get("steps", self.default_steps))

    async def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        steps = int(inputs.get("steps", self.default_steps))
        step_seconds = float(inputs.get("step_seconds", self.step_seconds))
        label = str(inputs.get("label", "out"))
        for i in range(steps):
            if cancel.cancelled:
                return
            if self.busy:
                await asyncio.to_thread(_spin, step_seconds)
            else:
                await asyncio.sleep(step_seconds)
            self.steps_run += 1
            yield f"{label}-{i}"


def _spin(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


class DoubleSTT(Worker):
    """Transcribes any audio to a fixed sentence (``text`` attribute)."""

    name = "stt"

    def __init__(self, seconds_per_audio_second: float = 0.1, floor_s: float = 0.02) -> None:
        self.per_audio_s = seconds_per_audio_second
        self.floor_s = floor_s
        self.text = "hello there"

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        audio_s = duration_s(inputs.get("pcm", b""), int(inputs.get("sample_rate", 16000)))
        return self.floor_s + audio_s * self.per_audio_s

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        return 1

    async def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        await asyncio.sleep(self.estimate_step_seconds(inputs))
        yield {"text": self.text, "final": True}


class DoubleLLM(Worker):
    """Streams the words of a canned reply, one per step."""

    def __init__(
        self,
        step_seconds: float = 0.02,
        reply: str = CANNED_REPLY,
        name: str = "llm",
        first_seconds: float | None = None,  # what the first word really takes
        fails: bool = False,
        slots: int = 1,
    ) -> None:
        self.name = name
        self.step_seconds = step_seconds
        self.reply = reply
        self.first_seconds = step_seconds if first_seconds is None else first_seconds
        self.fails = fails
        self.slots = slots
        self.runs = 0

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        return self.step_seconds

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        return min(int(inputs.get("max_tokens", 64)), len(self.reply.split()))

    async def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        self.runs += 1
        words = self.reply.split()[: int(inputs.get("max_tokens", 64))]
        for i, word in enumerate(words):
            if cancel.cancelled:
                return
            await asyncio.sleep(self.first_seconds if i == 0 else self.step_seconds)
            if self.fails:
                raise RuntimeError("model crashed")
            yield word if i == 0 else " " + word


class DoubleTTS(Worker):
    """Turns text into a low tone, 60 ms per word, in 200 ms chunks."""

    name = "tts"
    sample_rate = 22050

    def __init__(self, step_seconds: float = 0.03, chunk_s: float = 0.2, audible: bool = True):
        self.step_seconds = step_seconds
        self.chunk_s = chunk_s
        self.audible = audible

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        return self.step_seconds

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        words = len(str(inputs.get("text", "")).split()) or 1
        return max(1, int(words * 0.06 / self.chunk_s + 0.999))

    async def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        words = len(str(inputs.get("text", "")).split()) or 1
        total = words * 0.06
        made = 0.0
        while made < total:
            if cancel.cancelled:
                return
            await asyncio.sleep(self.step_seconds)
            piece = min(self.chunk_s, total - made)
            made += piece
            if self.audible:
                yield tone(piece, self.sample_rate, freq=180.0, amplitude=0.2)
            else:
                yield silence(piece, self.sample_rate)


class TextHandler(Handler):
    """Gateway mode for protocol tests: one token per word through a StepWorker."""

    resource = "step"

    async def on_text(self, text: str) -> None:
        words = text.split() or ["."]
        handle = self.session.submit(
            "step",
            self.resource,
            {"steps": len(words), "label": "tok"},
            self.session.budget("step", 1000.0),
        )
        i = 0
        async for _ in handle:
            await self.session.send({"type": "token", "text": words[i], "request": handle.id})
            i += 1
        record = await handle.wait()
        await self.session.send_record(record)
        await self.session.send({"type": "done", "request": handle.id})
