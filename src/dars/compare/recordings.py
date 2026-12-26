"""Conversations for the voice comparison, spoken by Kokoro.

Each has a question and a second one that interrupts the reply. The voice is
not the one the gateway answers with, and the timing of the interruption
differs between conversations.
"""

from __future__ import annotations

from pathlib import Path

from dars.audio import float_to_pcm, pcm_to_float, resample, silence
from dars.protocol import INPUT_SAMPLE_RATE, StartOptions
from dars.recording import Recording
from dars.workers.base import CancelToken
from dars.workers.tts import KokoroWorker

CONVERSATIONS = [
    ("What should I pack for a week in Norway in March?", 2.5, "Wait, I meant in July."),
    ("How do I keep basil alive on a windowsill?", 3.5, "And how often should I water it?"),
    ("Explain why the sky is blue.", 3.0, "Can you say that more simply?"),
    ("What is a good dinner with rice and two eggs?", 4.0, "I also have some spinach."),
]
FRAME_S = 0.02


def conversation(first: bytes, pause_s: float, second: bytes) -> Recording:
    """Lay the speech out in 20 ms frames, silence included, like an open microphone."""
    audio = silence(0.3) + first + silence(pause_s) + second + silence(1.0)
    n = int(FRAME_S * INPUT_SAMPLE_RATE) * 2
    recording = Recording(StartOptions(mode="voice"))
    recording.frames = [
        (i * FRAME_S, audio[k : k + n]) for i, k in enumerate(range(0, len(audio), n))
    ]
    return recording


async def make_recordings(folder: str | Path, voice: str = "am_michael", device: str = "cuda"):
    worker = KokoroWorker(voice=voice, device=device)
    await worker.warmup()

    async def say(text: str) -> bytes:
        pcm = b"".join([c async for c in worker.run({"text": text}, CancelToken())])
        return float_to_pcm(resample(pcm_to_float(pcm), worker.sample_rate, INPUT_SAMPLE_RATE))

    paths = []
    for i, (first, pause_s, second) in enumerate(CONVERSATIONS, 1):
        path = Path(folder) / f"conversation{i}.jsonl"
        conversation(await say(first), pause_s, await say(second)).save(path)
        paths.append(path)
    return paths
