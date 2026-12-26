"""Fake speech workers so the voice path runs without any model.

They produce the right *shape* of output (a transcript, a stream of words,
PCM audio) with configurable compute time, which is what the scheduler and
the pipeline tests need.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from dars.audio import duration_s, silence, tone
from dars.workers.base import CancelToken, Worker

CANNED_REPLY = (
    "I heard you. This is a canned reply from the fake language model, "
    "long enough to split into two sentences. Here is the second one."
)


class FakeSTT(Worker):
    """Transcribes any audio to the text hint, or a fixed sentence."""

    name = "stt"

    def __init__(self, seconds_per_audio_second: float = 0.1, floor_s: float = 0.02) -> None:
        self.per_audio_s = seconds_per_audio_second
        self.floor_s = floor_s

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        audio_s = duration_s(inputs.get("pcm", b""), int(inputs.get("sample_rate", 16000)))
        return self.floor_s + audio_s * self.per_audio_s

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        return 1

    async def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        await asyncio.sleep(self.estimate_step_seconds(inputs))
        yield {"text": str(inputs.get("text_hint") or "hello there"), "final": True}


class FakeLLM(Worker):
    """Streams the words of a canned reply, one per step."""

    name = "llm"

    def __init__(self, step_seconds: float = 0.02, reply: str = CANNED_REPLY) -> None:
        self.step_seconds = step_seconds
        self.reply = reply

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        return self.step_seconds

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        return min(int(inputs.get("max_tokens", 64)), len(self.reply.split()))

    async def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        words = self.reply.split()[: int(inputs.get("max_tokens", 64))]
        for i, word in enumerate(words):
            if cancel.cancelled:
                return
            await asyncio.sleep(self.step_seconds)
            yield word if i == 0 else " " + word


class FakeTTS(Worker):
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
