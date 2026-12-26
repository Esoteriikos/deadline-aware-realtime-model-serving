"""Robot policy on CUDA: SmolVLA, a vision-language-action model from LeRobot.

One step is one action chunk. The control loop asks for the next chunk while
the robot still executes the current one, so the time left in the current
chunk is the budget the policy has to answer in.

The observation is ``{"state": [...], "images": {camera name: HxWx3 uint8}}``.
Camera names are matched to the checkpoint's ``observation.images.*`` inputs.
The checkpoint's own processors normalise the state, tokenise the task and
turn the output back into robot units.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import numpy as np

from dars.workers.base import CancelToken, Worker, WorkerError

STATE_KEY = "observation.state"
IMAGE_PREFIX = "observation.images."


class SmolVLAWorker(Worker):
    name = "policy"

    def __init__(
        self,
        checkpoint: str = "lerobot/smolvla_base",
        device: str = "cuda",
        task: str = "Reach the red target.",
    ) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self.task = task
        self.policy: Any = None
        self.preprocess: Any = None
        self.postprocess: Any = None
        self.chunk_seconds = 0.1  # refined at warmup

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        return self.chunk_seconds

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        return 1

    async def warmup(self) -> None:
        await asyncio.to_thread(self._load)
        shapes = {k: f.shape for k, f in self.policy.config.input_features.items()}
        probe = {
            "state": [0.0] * shapes[STATE_KEY][0],
            "images": {
                k.removeprefix(IMAGE_PREFIX): np.zeros((s[1], s[2], 3), dtype=np.uint8)
                for k, s in shapes.items()
                if k.startswith(IMAGE_PREFIX)
            },
        }
        await asyncio.to_thread(self._predict, probe, self.task)  # pays one-off setup
        t0 = time.perf_counter()
        for _ in range(3):
            await asyncio.to_thread(self._predict, probe, self.task)
        self.chunk_seconds = (time.perf_counter() - t0) / 3

    def _load(self) -> None:
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.policy = SmolVLAPolicy.from_pretrained(self.checkpoint).to(self.device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=self.checkpoint,
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )

    def _predict(self, observation: dict[str, Any], task: str) -> list[list[float]]:
        import torch
        from lerobot.policies.utils import prepare_observation_for_inference

        frame = {STATE_KEY: np.asarray(observation["state"], dtype=np.float32)}
        for camera, image in observation.get("images", {}).items():
            frame[IMAGE_PREFIX + camera] = np.asarray(image, dtype=np.uint8)
        with torch.inference_mode():
            batch = prepare_observation_for_inference(frame, torch.device(self.device), task)
            chunk = self.policy.predict_action_chunk(self.preprocess(batch))
            chunk = self.postprocess(chunk[:, : self.policy.config.n_action_steps])
        return chunk[0].float().cpu().tolist()

    async def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        if self.policy is None:
            raise WorkerError("SmolVLAWorker.warmup() was not called")
        task = str(inputs.get("task") or self.task)
        actions = await asyncio.to_thread(self._predict, inputs["observation"], task)
        if not cancel.cancelled:
            yield {"actions": actions}
