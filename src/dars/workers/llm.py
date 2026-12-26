"""Language model on CUDA with vLLM, streaming text deltas.

vLLM batches concurrent requests on the GPU itself and keeps generating
whether or not anyone reads the stream, so ordering has to reach the engine:
each request's deadline becomes its vLLM priority (lower runs first) and the
engine runs with ``scheduling_policy="priority"``. Cancellation aborts the
request inside the engine at once, even while it is still waiting for its
first token.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from dars.workers.base import CancelToken, Worker, WorkerError


class VLLMWorker(Worker):
    step_timeout_s = 60.0  # the first token includes the wait in vLLM's own queue

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        dtype: str = "auto",
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.5,
        temperature: float = 0.0,
        slots: int = 32,
        use_deadlines: bool = True,
        name: str = "llm",
    ) -> None:
        self.name = name
        self.model_name = model
        self.dtype = dtype
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.temperature = temperature
        self.slots = slots  # streams read at once; the engine does the batching
        self.use_deadlines = use_deadlines
        self.engine: Any = None
        self.tokenizer: Any = None
        self.seconds_per_token = 0.02  # both refined at warmup
        self.first_token_s = 0.05

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        return self.seconds_per_token

    def estimate_first_step_seconds(self, inputs: dict[str, Any]) -> float:
        return self.first_token_s

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        return int(inputs.get("max_tokens", 64))

    async def warmup(self) -> None:
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        args = AsyncEngineArgs(
            model=self.model_name,
            dtype=self.dtype,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization,
            scheduling_policy="priority",  # equal priorities run in arrival order
        )
        self.engine = AsyncLLMEngine.from_engine_args(args)
        self.tokenizer = self.engine.get_tokenizer()
        probe = {"messages": [{"role": "user", "content": "Count to ten."}], "max_tokens": 16}
        async for _ in self.run(probe, CancelToken()):  # first call pays one-off setup
            pass
        t0 = time.perf_counter()
        times = [time.perf_counter() - t0 async for _ in self.run(probe, CancelToken())]
        if times:
            self.first_token_s = times[0]
        if len(times) > 1:
            self.seconds_per_token = max(0.001, (times[-1] - times[0]) / (len(times) - 1))

    async def close(self) -> None:
        if self.engine is not None:
            self.engine.shutdown()
            self.engine = None

    async def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        if self.engine is None:
            raise WorkerError("VLLMWorker.warmup() was not called")
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        text = self.tokenizer.apply_chat_template(
            inputs["messages"], tokenize=False, add_generation_prompt=True
        )
        prompt = {"prompt_token_ids": self.tokenizer.encode(text, add_special_tokens=False)}
        params = SamplingParams(
            max_tokens=int(inputs.get("max_tokens", 64)),
            temperature=self.temperature,
            output_kind=RequestOutputKind.DELTA,
        )
        priority = int(float(inputs.get("deadline", 0.0)) * 1000) if self.use_deadlines else 0
        request_id = uuid.uuid4().hex

        async def abort_on_cancel() -> None:
            await cancel.wait()
            await self.engine.abort(request_id)

        watcher = asyncio.create_task(abort_on_cancel())
        stream = self.engine.generate(prompt, params, request_id, priority=priority)
        try:
            async for output in stream:
                if cancel.cancelled:
                    return
                delta = output.outputs[0].text
                if delta:
                    yield delta
        finally:
            if not cancel.cancelled:
                watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher
            await stream.aclose()
