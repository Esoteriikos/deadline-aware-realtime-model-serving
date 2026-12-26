"""Speech-to-text on CUDA with faster-whisper (CTranslate2).

One step is one transcribed segment, so a long utterance streams partial
transcripts and can be cancelled between segments.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import numpy as np

from dars.audio import pcm_to_float
from dars.workers.base import CancelToken, Worker, WorkerError


class WhisperWorker(Worker):
    name = "stt"

    def __init__(
        self,
        model: str = "small",
        device: str = "cuda",
        compute_type: str = "float16",
        language: str | None = "en",
        beam_size: int = 1,
        download_root: str | None = None,
    ) -> None:
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.download_root = download_root
        self.model: Any = None
        # Seconds of compute per second of audio; refined at warmup.
        self.seconds_per_audio_second = 0.05
        self.floor_s = 0.03

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        pcm = inputs.get("pcm", b"")
        audio_s = len(pcm) / 2 / int(inputs.get("sample_rate", 16000))
        return self.floor_s + audio_s * self.seconds_per_audio_second

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        return 1

    async def warmup(self) -> None:
        from faster_whisper import WhisperModel

        self.model = await asyncio.to_thread(
            WhisperModel,
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
            download_root=self.download_root,
        )
        # Time a three second utterance to calibrate the estimate used for slack.
        probe = np.zeros(16000 * 3, dtype=np.float32)
        t0 = time.perf_counter()
        await asyncio.to_thread(self._transcribe_all, probe)
        elapsed = time.perf_counter() - t0
        self.seconds_per_audio_second = max(0.005, (elapsed - self.floor_s) / 3.0)

    def _segments(self, audio: np.ndarray):
        segments, _info = self.model.transcribe(
            audio,
            beam_size=self.beam_size,
            language=self.language,
            vad_filter=False,
            condition_on_previous_text=False,
            temperature=0.0,  # no fallback passes, which would make step time unbounded
        )
        return segments

    def _transcribe_all(self, audio: np.ndarray) -> list[Any]:
        return list(self._segments(audio))

    async def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        if self.model is None:
            raise WorkerError("WhisperWorker.warmup() was not called")
        pcm: bytes = inputs["pcm"]
        rate = int(inputs.get("sample_rate", 16000))
        audio = pcm_to_float(pcm)
        if rate != 16000:
            from dars.audio import resample

            audio = resample(audio, rate, 16000)
        segments = await asyncio.to_thread(self._segments, audio)
        it = iter(segments)
        sentinel = object()
        while not cancel.cancelled:
            seg = await asyncio.to_thread(next, it, sentinel)
            if seg is sentinel:
                return
            yield {"text": seg.text, "start": seg.start, "end": seg.end, "final": False}
