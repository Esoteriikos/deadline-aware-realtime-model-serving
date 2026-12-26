"""Inverse kinematics that is told where the target is.

The learned policy sees only cameras and joint positions. This controller reads
the target from the simulator. It has two uses: recording demonstrations to
fine-tune the policy, and planning in the comparisons, where it shows how well
the arm can do at a given latency with the policy's own mistakes taken out.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from dars.robot.arm import CAMERAS, HOME, JOINTS, ReachArm
from dars.workers.base import CancelToken, Worker

MAX_STEP = 0.12  # radians per control tick


def plan(arm: ReachArm, steps: int) -> list[list[float]]:
    """Joint targets for the next ``steps`` ticks, each aimed at the target of its tick."""
    now = arm.data.time
    return follow(arm, steps, arm.data.ctrl, lambda dt: arm.target_at(now + dt))


def follow(
    arm: ReachArm,
    steps: int,
    command: np.ndarray | list[float],
    goal_in: Callable[[float], np.ndarray],
) -> list[list[float]]:
    """Joint targets from ``command`` on, for a goal given by seconds from now."""
    data = mujoco.MjData(arm.model)
    q = np.array(command, dtype=float)
    jac = np.zeros((3, arm.model.nv))
    site = arm.model.site("tip").id
    actions = []
    for i in range(steps):
        data.qpos[:] = q
        mujoco.mj_forward(arm.model, data)
        mujoco.mj_jacSite(arm.model, data, jac, None, site)
        error = goal_in((i + 1) * arm.dt) - data.site_xpos[site]
        step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(3), error)
        step += 0.02 * (HOME - q)  # settle the joints the target does not constrain
        q = np.clip(q + np.clip(step, -MAX_STEP, MAX_STEP), arm.low, arm.high)
        actions.append(q.tolist())
    return actions


class IKPlanner(Worker):
    """Plans a chunk from the target's position and velocity at the observation.

    It assumes the target keeps moving in a straight line. The target moves in
    a circle, so the end of a plan is worth less than its start, as it is for
    a learned policy.
    """

    name = "policy"

    def __init__(self, steps: int = 50) -> None:
        self.steps = steps
        self.arm = ReachArm()  # for its geometry only
        self.seconds = 0.005

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        return self.seconds

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        return 1

    async def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        scene = inputs["observation"]["scene"]
        target, velocity = np.array(scene["target"]), np.array(scene["velocity"])
        actions = await asyncio.to_thread(
            follow, self.arm, self.steps, scene["command"], lambda dt: target + dt * velocity
        )
        yield {"actions": actions}


def record_demonstrations(
    root: str | Path,
    episodes: int = 100,
    seconds: float = 6.0,
    rate_hz: int = 20,
    task: str = "Reach the red target.",
    repo_id: str = "local/reach",
) -> None:
    """Write a LeRobot dataset of the expert, ready for ``lerobot-train``."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    vector = {"dtype": "float32", "shape": (JOINTS,), "names": [f"joint{i}" for i in range(JOINTS)]}
    camera = {"dtype": "video", "shape": (256, 256, 3), "names": ["height", "width", "channels"]}
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=rate_hz,
        root=root,
        features={
            "observation.state": vector,
            "action": vector,
            **{f"observation.images.{name}": camera for name in CAMERAS},
        },
    )
    arm = ReachArm(rate_hz=rate_hz)
    try:
        for episode in range(episodes):
            arm.reset(seed=10_000 + episode)  # evaluation uses seeds below 10,000
            for _ in range(int(seconds * rate_hz)):
                action = plan(arm, 1)[0]
                frame = {f"observation.images.{k}": im for k, im in arm.images().items()}
                frame["observation.state"] = arm.state.astype(np.float32)
                frame["action"] = np.asarray(action, dtype=np.float32)
                dataset.add_frame({**frame, "task": task})
                arm.command(action)
                arm.tick()
            dataset.save_episode()
    finally:
        arm.close()
        dataset.finalize()
