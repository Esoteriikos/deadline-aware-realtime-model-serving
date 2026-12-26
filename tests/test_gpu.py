"""The real models on a CUDA device: one request through each worker."""

from __future__ import annotations

import numpy as np
import pytest

from dars.audio import pcm_to_float, resample
from dars.workers import CancelToken

pytestmark = pytest.mark.gpu


async def outputs(worker, inputs: dict) -> list:
    return [out async for out in worker.run(inputs, CancelToken())]


async def test_speech_round_trip():
    pytest.importorskip("kokoro")
    pytest.importorskip("faster_whisper")
    from dars.audio import float_to_pcm
    from dars.workers.stt import WhisperWorker
    from dars.workers.tts import KokoroWorker

    tts, stt = KokoroWorker(), WhisperWorker()
    await tts.warmup()
    await stt.warmup()
    pcm = b"".join(await outputs(tts, {"text": "The weather is cold today."}))
    speech = float_to_pcm(resample(pcm_to_float(pcm), tts.sample_rate, 16000))
    text = " ".join(s["text"] for s in await outputs(stt, {"pcm": speech, "sample_rate": 16000}))
    assert "weather" in text.lower()


async def test_vllm_replies():
    pytest.importorskip("vllm")
    from dars.workers.llm import VLLMWorker

    worker = VLLMWorker()
    await worker.warmup()
    try:
        messages = [{"role": "user", "content": "What is the capital of France?"}]
        reply = "".join(await outputs(worker, {"messages": messages, "max_tokens": 32}))
        assert "Paris" in reply
    finally:
        await worker.close()


async def test_two_vllm_engines_share_the_device():
    pytest.importorskip("vllm")
    from dars.workers.llm import VLLMWorker

    main = VLLMWorker(gpu_memory_utilization=0.4)
    small = VLLMWorker("Qwen/Qwen2.5-0.5B-Instruct", gpu_memory_utilization=0.15, name="llm-small")
    try:
        await main.warmup()
        await small.warmup()
        inputs = {"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 16}
        for worker in (main, small):
            assert "".join(await outputs(worker, inputs)).strip()
    finally:
        await small.close()
        await main.close()


async def test_smolvla_returns_a_chunk_of_actions():
    pytest.importorskip("lerobot")
    from dars.workers.policy import SmolVLAWorker

    worker = SmolVLAWorker()
    await worker.warmup()
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    obs = {"state": [0.0] * 6, "images": {f"camera{i}": image for i in (1, 2, 3)}}
    (chunk,) = await outputs(worker, {"observation": obs})
    assert np.asarray(chunk["actions"]).shape == (worker.policy.config.n_action_steps, 6)
