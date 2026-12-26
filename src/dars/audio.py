"""Small audio helpers: PCM16 conversion, WAV files, energy-based speech detection."""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PCM_DTYPE = np.int16


def pcm_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype=PCM_DTYPE).astype(np.float32) / 32768.0


def float_to_pcm(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype(PCM_DTYPE).tobytes()


def resample(samples: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    """Linear resampling. Good enough for speech models at 16 kHz."""
    if rate_in == rate_out or len(samples) == 0:
        return samples
    n_out = int(round(len(samples) * rate_out / rate_in))
    x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def read_wav(path: str | Path, rate: int = 16000) -> bytes:
    """Read any PCM WAV as mono PCM16 at ``rate``."""
    with wave.open(str(path), "rb") as w:
        channels, width, rate_in = w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if width == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported sample width {width}")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return float_to_pcm(resample(samples, rate_in, rate))


def write_wav(path: str | Path, pcm: bytes, rate: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


def duration_s(pcm: bytes, rate: int) -> float:
    return len(pcm) / 2 / rate


def tone(seconds: float, rate: int = 16000, freq: float = 220.0, amplitude: float = 0.3) -> bytes:
    """A sine tone, used as stand-in speech in tests."""
    n = int(seconds * rate)
    t = np.arange(n, dtype=np.float32) / rate
    return float_to_pcm(amplitude * np.sin(2 * math.pi * freq * t))


def silence(seconds: float, rate: int = 16000) -> bytes:
    return bytes(int(seconds * rate) * 2)


def rms(pcm: bytes) -> float:
    if not pcm:
        return 0.0
    x = pcm_to_float(pcm)
    return float(np.sqrt(np.mean(x * x)))


@dataclass
class SpeechDetector:
    """Energy threshold with hangover, fed fixed-size frames.

    ``update`` returns ``"start"`` when speech begins, ``"end"`` when the
    silence after speech reaches ``end_silence_s``, else ``None``. Timing is
    in audio seconds, so the result depends only on the audio, never on
    wall-clock timing.
    """

    rate: int = 16000
    threshold: float = 0.015
    start_frames: int = 2
    end_silence_s: float = 0.4
    in_speech: bool = False
    _loud_run: int = 0
    _quiet_s: float = 0.0
    audio_t: float = 0.0
    speech_start_t: float | None = None
    speech_end_t: float | None = None
    buffer: bytearray = field(default_factory=bytearray)

    def update(self, frame: bytes) -> str | None:
        frame_s = duration_s(frame, self.rate)
        loud = rms(frame) >= self.threshold
        result: str | None = None
        if not self.in_speech:
            self._loud_run = self._loud_run + 1 if loud else 0
            if self._loud_run >= self.start_frames:
                self.in_speech = True
                self.speech_start_t = self.audio_t - frame_s * (self.start_frames - 1)
                self.speech_end_t = None
                self._quiet_s = 0.0
                self.buffer = bytearray()
                result = "start"
        if self.in_speech:
            self.buffer.extend(frame)
            if loud:
                self._quiet_s = 0.0
                self.speech_end_t = self.audio_t + frame_s
            else:
                self._quiet_s += frame_s
                if self._quiet_s >= self.end_silence_s:
                    self.in_speech = False
                    self._loud_run = 0
                    result = "end"
        self.audio_t += frame_s
        return result

    def take(self) -> bytes:
        """The buffered utterance, trimmed of the trailing silence."""
        trim = int(self._quiet_s * self.rate) * 2
        data = bytes(self.buffer[: len(self.buffer) - trim]) if trim else bytes(self.buffer)
        self.buffer = bytearray()
        return data

    def force_end(self) -> bool:
        """End the utterance now (an ``end`` frame). True if there was speech."""
        if not self.in_speech:
            return False
        self.in_speech = False
        self._loud_run = 0
        if self.speech_end_t is None:
            self.speech_end_t = self.audio_t
        return True
