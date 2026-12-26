"""A six-joint arm in MuJoCo that must keep its tip on a drifting target.

Five revolute joints and a gripper, the layout of the SO-100 arms SmolVLA was
trained on. State and actions are the six joint positions in radians. The
target drifts, so acting on an old plan costs accuracy.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from copy import copy

import mujoco
import numpy as np

CAMERAS = ("camera1", "camera2", "camera3")
JOINTS = 6
MAX_STEP = 0.25  # radians a joint target may move in one tick
HOME = np.array([0.0, -0.6, 1.2, 0.6, 0.0, 0.2])

_XML = """
<mujoco model="reach">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="implicitfast"/>
  <visual><global offwidth="256" offheight="256"/></visual>
  <default>
    <joint type="hinge" damping="0.6" armature="0.02"/>
    <geom type="capsule" size="0.018" density="600" contype="0" conaffinity="0"
          rgba="0.85 0.85 0.8 1"/>
    <position kp="40" kv="3"/>
  </default>
  <worldbody>
    <light pos="0.3 -0.5 1.5" dir="-0.1 0.3 -1"/>
    <light pos="0.3 0.8 1.2" dir="-0.1 -0.6 -1"/>
    <geom type="plane" size="1.5 1.5 0.1" rgba="0.35 0.4 0.45 1"/>
    <camera name="camera1" pos="0.95 -0.65 0.65" xyaxes="0.62 0.78 0 -0.4 0.32 0.86"/>
    <camera name="camera2" pos="0.25 0 1.25" xyaxes="0 -1 0 1 0 0"/>
    <body name="target" mocap="true" pos="0.3 0 0.2">
      <geom type="sphere" size="0.025" rgba="0.9 0.1 0.1 1"/>
    </body>
    <body name="base" pos="0 0 0.06">
      <joint name="yaw" axis="0 0 1" range="-1.9 1.9"/>
      <geom fromto="0 0 -0.05 0 0 0.05" size="0.035"/>
      <body pos="0 0 0.05">
        <joint name="shoulder" axis="0 1 0" range="-1.7 1.7"/>
        <geom fromto="0 0 0 0 0 0.2"/>
        <body pos="0 0 0.2">
          <joint name="elbow" axis="0 1 0" range="-0.2 2.7"/>
          <geom fromto="0 0 0 0 0 0.17"/>
          <body pos="0 0 0.17">
            <joint name="wrist" axis="0 1 0" range="-1.8 1.8"/>
            <geom fromto="0 0 0 0 0 0.06"/>
            <body pos="0 0 0.06">
              <joint name="roll" axis="0 0 1" range="-2.8 2.8"/>
              <camera name="camera3" pos="0.07 0 -0.06" xyaxes="0 -1 0 -1 0 -0.45" fovy="70"/>
              <geom fromto="0 0 0 0 0 0.04" size="0.012"/>
              <site name="tip" pos="0 0 0.06" size="0.008"/>
              <body pos="0.012 0 0.04">
                <joint name="gripper" axis="0 1 0" range="0 1.2"/>
                <geom fromto="0 0 0 0 0 0.035" size="0.006" rgba="0.2 0.2 0.2 1"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position joint="yaw"/><position joint="shoulder" kp="80"/><position joint="elbow" kp="60"/>
    <position joint="wrist"/><position joint="roll" kp="10"/><position joint="gripper" kp="5"/>
  </actuator>
</mujoco>
"""


class ReachArm:
    def __init__(self, seed: int = 0, rate_hz: float = 20.0, target_speed: float = 0.05) -> None:
        self.model = mujoco.MjModel.from_xml_string(_XML)
        self.data = mujoco.MjData(self.model)
        self.substeps = max(1, round(1.0 / rate_hz / self.model.opt.timestep))
        self.dt = self.substeps * self.model.opt.timestep
        self.target_speed = target_speed
        self.low, self.high = self.model.jnt_range.T
        self._renderer: mujoco.Renderer | None = None
        self._cameras = ThreadPoolExecutor(1, thread_name_prefix="cameras")
        self.reset(seed)

    def reset(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = HOME
        self.data.ctrl[:] = HOME
        self.center = np.array([rng.uniform(0.22, 0.32), rng.uniform(-0.12, 0.12), 0.2])
        self.radius = rng.uniform(0.05, 0.08)
        self.phase = rng.uniform(0, 2 * np.pi)
        self.direction = rng.choice([-1.0, 1.0])
        self._place_target()

    def target_at(self, time_s: float) -> np.ndarray:
        """Where the target is at a simulation time, for the teacher only."""
        angle = self.phase + self.direction * time_s * self.target_speed / self.radius
        offset = np.array([0.3 * np.cos(angle), np.cos(angle), np.sin(angle)])
        return self.center + self.radius * offset

    def scene(self) -> dict[str, list[float]]:
        """What a planner without cameras needs: the target now, and the last command."""
        now = self.data.time
        velocity = (self.target_at(now + self.dt) - self.target_at(now)) / self.dt
        return {
            "target": self.target_at(now).tolist(),
            "velocity": velocity.tolist(),
            "command": self.data.ctrl.tolist(),
        }

    def _place_target(self) -> None:
        self.data.mocap_pos[0] = self.target_at(self.data.time)
        mujoco.mj_forward(self.model, self.data)

    @property
    def state(self) -> np.ndarray:
        return self.data.qpos.copy()

    @property
    def error(self) -> float:
        """Distance from tip to target, in metres."""
        return float(np.linalg.norm(self.data.site("tip").xpos - self.data.mocap_pos[0]))

    def images(self) -> dict[str, np.ndarray]:
        """What the cameras see now. Waits for the picture."""
        return self._cameras.submit(self._render, copy(self.data)).result()

    async def images_async(self) -> dict[str, np.ndarray]:
        """What the cameras see now, rendered while the arm moves on."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._cameras, self._render, copy(self.data))

    def _render(self, data: mujoco.MjData) -> dict[str, np.ndarray]:
        # An OpenGL context belongs to one thread, so everything happens in this one.
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 256, 256)
        out = {}
        for name in CAMERAS:
            self._renderer.update_scene(data, camera=name)
            out[name] = self._renderer.render().copy()
        return out

    def command(self, action: list[float] | np.ndarray) -> None:
        """Set joint targets, clipped to the joint limits and to ``MAX_STEP`` per tick."""
        old = self.data.ctrl
        step = np.clip(np.asarray(action, dtype=float) - old, -MAX_STEP, MAX_STEP)
        self.data.ctrl[:] = np.clip(old + step, self.low, self.high)

    def brake(self) -> None:
        """Safe stop: hold the joints where they are now."""
        self.data.ctrl[:] = np.clip(self.data.qpos, self.low, self.high)

    def tick(self) -> None:
        """Advance one control period."""
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self._place_target()

    def close(self) -> None:
        if self._renderer is not None:
            self._cameras.submit(self._renderer.close).result()
            self._renderer = None
        self._cameras.shutdown()
