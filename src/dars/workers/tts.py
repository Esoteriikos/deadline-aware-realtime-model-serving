"""Text-to-speech on CUDA with Kokoro-82M.

Kokoro voices up to 510 phonemes per forward pass at 24 kHz, so a normal
sentence is one step. The voice pipeline sends one sentence per request,
which keeps steps short; a cancelled reply stops after the sentence being
voiced, and that sentence's audio is dropped.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator
from typing import Any

import numpy as np

from dars.audio import float_to_pcm
from dars.workers.base import CancelToken, Worker, WorkerError


class KokoroWorker(Worker):
    name = "tts"
    sample_rate = 24000

    def __init__(
        self,
        voice: str = "af_heart",
        lang_code: str = "a",
        device: str = "cuda",
        speed: float = 1.0,
        repo_id: str = "hexgrad/Kokoro-82M",
    ) -> None:
        self.voice = voice
        self.lang_code = lang_code
        self.device = device
        self.speed = speed
        self.repo_id = repo_id
        self.pipeline: Any = None
        self.seconds_per_word = 0.01  # refined at warmup
        self.floor_s = 0.03

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        words = len(str(inputs.get("text", "")).split()) or 1
        return self.floor_s + words * self.seconds_per_word

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        return 1

    async def warmup(self) -> None:
        from kokoro import KPipeline

        self.pipeline = await asyncio.to_thread(
            KPipeline, lang_code=self.lang_code, repo_id=self.repo_id, device=self.device
        )
        probe = "This is a short sentence used to warm up the voice model."
        t0 = time.perf_counter()
        n_chunks = 0
        async for _ in self._synthesize(probe, CancelToken()):
            n_chunks += 1
        elapsed = time.perf_counter() - t0
        self.seconds_per_word = max(0.001, (elapsed - self.floor_s) / len(probe.split()))

    async def _synthesize(self, text: str, cancel: CancelToken) -> AsyncIterator[bytes]:
        """Run the Kokoro generator in a thread, handing chunks to the loop."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes | None | BaseException] = asyncio.Queue()

        def produce() -> None:
            try:
                for result in self.pipeline(text, voice=self.voice, speed=self.speed):
                    if cancel.cancelled:
                        break
                    audio = result.audio
                    if audio is None:
                        continue
                    if hasattr(audio, "detach"):
                        audio = audio.detach().cpu().numpy()
                    loop.call_soon_threadsafe(
                        queue.put_nowait, float_to_pcm(np.asarray(audio, dtype=np.float32))
                    )
            except BaseException as exc:  # noqa: BLE001 - forwarded to the loop
                loop.call_soon_threadsafe(queue.put_nowait, exc)
                return
            loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=produce, name="kokoro", daemon=True).start()
        while True:
            item = await queue.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise WorkerError(f"kokoro failed: {item!r}") from item
            if cancel.cancelled:
                return
            yield item

    async def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        if self.pipeline is None:
            raise WorkerError("KokoroWorker.warmup() was not called")
        async for chunk in self._synthesize(str(inputs["text"]), cancel):
            yield chunk
