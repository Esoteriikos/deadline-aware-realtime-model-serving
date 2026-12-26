"""Worker adapters against stand-ins for the model libraries.

These check what the adapter does with the library: priorities, aborts,
audio conversion. ``test_gpu.py`` runs the libraries themselves.
"""

from __future__ import annotations

import asyncio
import sys
import types

import numpy as np
import pytest

from dars.audio import pcm_to_float
from dars.cli import build_parser, make_workers
from dars.scheduler import Scheduler
from dars.workers import CancelToken
from dars.workers.llm import VLLMWorker
from dars.workers.stt import WhisperWorker
from dars.workers.tts import KokoroWorker


class Engine:
    """The part of vLLM's AsyncLLM the worker uses."""

    def __init__(self, token_s: float = 0.005) -> None:
        self.token_s = token_s
        self.priorities: list[int] = []
        self.prompts: list[dict] = []
        self.aborted: list[str] = []
        self.closed = False
        self._aborts: dict[str, asyncio.Event] = {}

    @classmethod
    def from_engine_args(cls, args):
        engine = cls()
        engine.args = args
        return engine

    def get_tokenizer(self):
        return types.SimpleNamespace(
            apply_chat_template=lambda messages, **kw: messages[-1]["content"],
            encode=lambda text, **kw: [len(w) for w in text.split()],
        )

    async def generate(self, prompt, params, request_id, *, priority=0):
        self.prompts.append(prompt)
        self.priorities.append(priority)
        stop = self._aborts.setdefault(request_id, asyncio.Event())
        for i in range(params.max_tokens):
            try:
                await asyncio.wait_for(stop.wait(), self.token_s)
            except TimeoutError:
                yield types.SimpleNamespace(outputs=[types.SimpleNamespace(text=f"w{i} ")])
            else:
                yield types.SimpleNamespace(outputs=[types.SimpleNamespace(text="")])
                return

    async def abort(self, request_id):
        self.aborted.append(request_id)
        self._aborts[request_id].set()

    def shutdown(self):
        self.closed = True


@pytest.fixture
def vllm(monkeypatch):
    module = types.ModuleType("vllm")
    module.AsyncLLMEngine = Engine
    module.AsyncEngineArgs = lambda **kw: types.SimpleNamespace(**kw)
    module.SamplingParams = lambda **kw: types.SimpleNamespace(**kw)
    sampling = types.ModuleType("vllm.sampling_params")
    sampling.RequestOutputKind = types.SimpleNamespace(DELTA=1)
    monkeypatch.setitem(sys.modules, "vllm", module)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", sampling)


def ask(max_tokens: int, **extra) -> dict:
    return {"messages": [{"role": "user", "content": "hi"}], "max_tokens": max_tokens, **extra}


async def test_vllm_streams_deltas_and_passes_the_deadline_as_priority(vllm):
    worker = VLLMWorker()
    await worker.warmup()
    assert worker.engine.args.scheduling_policy == "priority"
    out = [d async for d in worker.run(ask(3, deadline=1.5), CancelToken())]
    assert out == ["w0 ", "w1 ", "w2 "]
    assert worker.engine.priorities[-1] == 1500
    assert worker.engine.prompts[-1] == {"prompt_token_ids": [2]}
    assert worker.engine.aborted == []


async def test_scheduler_deadlines_order_the_vllm_queue(vllm):
    worker = VLLMWorker()
    async with Scheduler([worker]) as s:
        now = s.clock.now()
        later = s.submit("a", "llm", "llm", ask(2), now + 9, deadline_on="first_output")
        sooner = s.submit("b", "llm", "llm", ask(2), now + 3, deadline_on="first_output")
        await asyncio.gather(later.wait(), sooner.wait())
        first, second = worker.engine.priorities[-2:]
        assert {first, second} == {int((now + 3) * 1000), int((now + 9) * 1000)}
        engine = worker.engine
    assert engine.closed


async def test_vllm_cancel_aborts_while_waiting_for_the_first_token(vllm):
    worker = VLLMWorker()
    await worker.warmup()
    worker.engine.token_s = 30.0  # queued behind other work: no token is coming
    cancel = CancelToken()
    asyncio.get_running_loop().call_later(0.05, cancel.cancel)

    async def drain():
        return [d async for d in worker.run(ask(5), cancel)]

    assert await asyncio.wait_for(drain(), timeout=2) == []
    assert len(worker.engine.aborted) == 1


async def test_kokoro_converts_audio_and_reports_failures():
    worker = KokoroWorker()

    def pipeline(text, voice, speed):
        yield types.SimpleNamespace(audio=np.full(2400, 0.5, dtype=np.float32))
        yield types.SimpleNamespace(audio=None)
        if text == "bad":
            raise ValueError("no voice")

    worker.pipeline = pipeline
    chunks = [c async for c in worker.run({"text": "hello"}, CancelToken())]
    assert len(chunks) == 1
    assert pcm_to_float(chunks[0]) == pytest.approx(np.full(2400, 0.5), abs=1e-3)
    with pytest.raises(RuntimeError, match="no voice"):
        [c async for c in worker.run({"text": "bad"}, CancelToken())]


async def test_whisper_yields_segments_and_stops_on_cancel():
    worker = WhisperWorker()
    segments = [types.SimpleNamespace(text=f" s{i}", start=i, end=i + 1) for i in range(3)]
    worker.model = types.SimpleNamespace(transcribe=lambda audio, **kw: (iter(segments), None))
    cancel = CancelToken()
    texts = []
    async for seg in worker.run({"pcm": bytes(3200), "sample_rate": 16000}, cancel):
        texts.append(seg["text"])
        if len(texts) == 2:
            cancel.cancel()
    assert texts == [" s0", " s1"]


def test_cli_builds_the_requested_workers():
    args = build_parser().parse_args(["serve", "--workers", "stt,policy", "--order", "fifo"])
    assert [w.name for w in make_workers(args)] == ["stt", "policy"]
    args = build_parser().parse_args(["serve", "--workers", "nope"])
    with pytest.raises(SystemExit, match="unknown workers"):
        make_workers(args)
