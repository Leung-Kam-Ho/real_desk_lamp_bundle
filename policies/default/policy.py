"""Standalone zero-dependency runner for an exported ItWalks policy.

Requires only the Python standard library (json, math, pathlib) -- no PyTorch,
MuJoCo, NumPy, or ItWalks installation needed.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else (high if value > high else value)


class ItWalksPolicy:
    """Pure-Python inference wrapper around an exported ``policy.json``."""

    def __init__(self, policy_path: str | Path | None = None) -> None:
        path = Path(policy_path) if policy_path is not None else Path(__file__).with_name("policy.json")
        self.meta: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        self.object_name: str = str(self.meta["object_name"])
        self.obs_mode: str = str(self.meta["obs_mode"])
        self.imu_body: str | None = self.meta.get("imu_body")
        self.obs_dim: int = int(self.meta["obs_dim"])
        self.act_dim: int = int(self.meta["act_dim"])
        self.hidden_dim: int = int(self.meta["hidden_dim"])
        self.num_joints: int = int(self.meta["num_joints"])
        self.control_dt: float = float(self.meta["control_dt"])
        self.control_hz: float = float(self.meta["control_hz"])
        self.obs_clip: float = float(self.meta["normalization"]["clip"])
        self.joint_vel_clip: float = float(self.meta["joint_vel_clip"])
        raw_clock = self.meta.get("phase_clock_hz", (1.0, 2.5))
        if len(raw_clock) != 2:
            raise ValueError(f"Expected 2 phase_clock_hz entries, got {raw_clock!r}.")
        self.phase_clock_hz: tuple[float, float] = (float(raw_clock[0]), float(raw_clock[1]))

        self._obs_mean: list[float] = [float(x) for x in self.meta["normalization"]["mean"]]
        self._obs_inv_std: list[float] = [float(x) for x in self.meta["normalization"]["inv_std"]]
        self._ctrl_low: list[float] = [float(a["ctrl_low"]) for a in self.meta["actuators"]]
        self._ctrl_high: list[float] = [float(a["ctrl_high"]) for a in self.meta["actuators"]]
        self._layers: list[tuple[list[list[float]], list[float]]] = [
            (
                [[float(v) for v in row] for row in layer["weight"]],
                [float(v) for v in layer["bias"]],
            )
            for layer in self.meta["layers"]
        ]

        self.prev_action: list[float] = [0.0] * self.act_dim
        self.time_sec: float = 0.0

    def reset(self) -> None:
        self.prev_action = [0.0] * self.act_dim
        self.time_sec = 0.0

    def phase_clock(self, time_sec: float) -> list[float]:
        two_pi = 2.0 * math.pi
        f1, f2 = self.phase_clock_hz
        return [
            math.sin(two_pi * f1 * time_sec),
            math.cos(two_pi * f1 * time_sec),
            math.sin(two_pi * f2 * time_sec),
            math.cos(two_pi * f2 * time_sec),
        ]

    def build_obs(
        self,
        joint_pos: Sequence[float],
        joint_vel: Sequence[float],
        *,
        gravity_local: Sequence[float] | None = None,
        ang_vel_local: Sequence[float] | None = None,
        z: float | None = None,
        lin_vel_local: Sequence[float] | None = None,
        prev_action: Sequence[float] | None = None,
        time_sec: float | None = None,
    ) -> list[float]:
        if len(joint_pos) != self.num_joints or len(joint_vel) != self.num_joints:
            raise ValueError(
                f"Expected {self.num_joints} joint positions/velocities, "
                f"got {len(joint_pos)} and {len(joint_vel)}."
            )
        prev = list(self.prev_action if prev_action is None else prev_action)
        if len(prev) != self.act_dim:
            raise ValueError(f"Expected prev_action of length {self.act_dim}, got {len(prev)}.")
        t = self.time_sec if time_sec is None else float(time_sec)

        obs: list[float] = []
        if self.obs_mode == "full":
            if z is None or gravity_local is None or lin_vel_local is None or ang_vel_local is None:
                raise ValueError(
                    "obs_mode='full' requires z, gravity_local, lin_vel_local, and ang_vel_local."
                )
            obs.append(float(z))
            obs.extend(float(v) for v in gravity_local)
            obs.extend(float(v) for v in lin_vel_local)
            obs.extend(float(v) for v in ang_vel_local)
        elif self.obs_mode == "imu":
            if gravity_local is None or ang_vel_local is None:
                raise ValueError("obs_mode='imu' requires gravity_local and ang_vel_local.")
            obs.extend(float(v) for v in gravity_local)
            obs.extend(float(v) for v in ang_vel_local)

        obs.extend(float(v) for v in joint_pos)
        obs.extend(_clamp(float(v), -self.joint_vel_clip, self.joint_vel_clip) for v in joint_vel)
        obs.extend(float(v) for v in prev)
        obs.extend(self.phase_clock(t))
        return obs

    def forward(self, obs: Sequence[float]) -> list[float]:
        if len(obs) != self.obs_dim:
            raise ValueError(f"Expected obs of length {self.obs_dim}, got {len(obs)}.")
        x = [
            _clamp((float(obs[i]) - self._obs_mean[i]) * self._obs_inv_std[i], -self.obs_clip, self.obs_clip)
            for i in range(self.obs_dim)
        ]
        for weight, bias in self._layers:
            x = [
                math.tanh(bias[o] + sum(w_oi * x_i for w_oi, x_i in zip(weight[o], x)))
                for o in range(len(bias))
            ]
        return [_clamp(v, -1.0, 1.0) for v in x]

    def map_action(self, action: Sequence[float]) -> list[float]:
        if len(action) != self.act_dim:
            raise ValueError(f"Expected action of length {self.act_dim}, got {len(action)}.")
        return [
            0.5 * (_clamp(float(action[i]), -1.0, 1.0) + 1.0) * (self._ctrl_high[i] - self._ctrl_low[i])
            + self._ctrl_low[i]
            for i in range(self.act_dim)
        ]

    def step(
        self,
        joint_pos: Sequence[float],
        joint_vel: Sequence[float],
        *,
        gravity_local: Sequence[float] | None = None,
        ang_vel_local: Sequence[float] | None = None,
        z: float | None = None,
        lin_vel_local: Sequence[float] | None = None,
        dt: float | None = None,
    ) -> list[float]:
        obs = self.build_obs(
            joint_pos,
            joint_vel,
            gravity_local=gravity_local,
            ang_vel_local=ang_vel_local,
            z=z,
            lin_vel_local=lin_vel_local,
        )
        action = self.forward(obs)
        self.prev_action = action
        self.time_sec += self.control_dt if dt is None else float(dt)
        return self.map_action(action)


if __name__ == "__main__":
    policy = ItWalksPolicy()
    sample_action = policy.forward([0.0] * policy.obs_dim)
    sample_ctrl = policy.map_action(sample_action)
    print(
        f"Loaded {policy.object_name} | obs_mode={policy.obs_mode} | "
        f"obs_dim={policy.obs_dim} | act_dim={policy.act_dim} | "
        f"control_hz={policy.control_hz:.1f} Hz"
    )
    print("Zero-obs action:", [round(v, 4) for v in sample_action])
    print("Mapped ctrl:    ", [round(v, 4) for v in sample_ctrl])
