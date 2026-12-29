"""Standalone PyTorch runner for an exported ItWalks ``policy.pt`` checkpoint.

Depends only on ``torch`` and the Python standard library -- no ``itwalks`` or
``mujoco`` installation needed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

_DEFAULT_OBS_MODE: str = 'imu'
_DEFAULT_IMU_BODY: str | None = 'h30_imu_1'
_DEFAULT_PHASE_CLOCK_HZ: tuple[float, float] = (1.2, 2.4)
_NUM_JOINTS: int = 3
_CONTROL_DT: float = 0.02
_CONTROL_HZ: float = 50.0
_OBS_CLIP: float = 10.0
_JOINT_VEL_CLIP: float = 20.0
_CTRL_LOW: list[float] = [-1.1, -1.25, -1.85]
_CTRL_HIGH: list[float] = [1.1, 0.78, 0.85]


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else (high if value > high else value)


class _ActorMLP(nn.Module):
    """2-layer Tanh MLP matching ItWalks ``ActorCritic.actor_mean``."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.actor_mean = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.actor_mean(x), -1.0, 1.0)


class ItWalksTorchPolicy:
    """Standalone PyTorch inference wrapper around an exported ``policy.pt``."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
    ) -> None:
        path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else Path(__file__).with_name("policy.pt")
        )
        self.device = torch.device(device)
        ckpt: dict[str, Any] = torch.load(path, map_location=self.device, weights_only=False)
        self.ckpt = ckpt

        self.object_name: str = str(ckpt.get("object_name", 'real_desk_lamp'))
        self.obs_mode: str = str(ckpt.get("obs_mode", _DEFAULT_OBS_MODE))
        self.imu_body: str | None = ckpt.get("imu_body", _DEFAULT_IMU_BODY)
        self.obs_dim: int = int(ckpt["obs_dim"])
        self.act_dim: int = int(ckpt["act_dim"])
        self.hidden_dim: int = int(ckpt.get("hidden_dim", 64))
        self.num_joints: int = _NUM_JOINTS
        self.control_dt: float = _CONTROL_DT
        self.control_hz: float = _CONTROL_HZ
        self.obs_clip: float = _OBS_CLIP
        self.joint_vel_clip: float = _JOINT_VEL_CLIP
        raw_clock = ckpt.get("phase_clock_hz", _DEFAULT_PHASE_CLOCK_HZ)
        if raw_clock is None:
            raw_clock = _DEFAULT_PHASE_CLOCK_HZ
        if len(raw_clock) != 2:
            raise ValueError(f"Expected 2 phase_clock_hz entries, got {raw_clock!r}.")
        self.phase_clock_hz: tuple[float, float] = (float(raw_clock[0]), float(raw_clock[1]))

        self._ctrl_low: list[float] = list(_CTRL_LOW)
        self._ctrl_high: list[float] = list(_CTRL_HIGH)

        obs_rms = ckpt["obs_rms"]
        self._obs_mean = torch.as_tensor(obs_rms["mean"], dtype=torch.float64, device=self.device)
        obs_var = torch.as_tensor(obs_rms["var"], dtype=torch.float64, device=self.device)
        self._obs_std = torch.sqrt(obs_var + 1e-8)

        self.actor = _ActorMLP(self.obs_dim, self.act_dim, self.hidden_dim).to(self.device)
        actor_state = {
            k: v for k, v in ckpt["model_state_dict"].items() if k.startswith("actor_mean.")
        }
        self.actor.load_state_dict(actor_state, strict=True)
        self.actor.eval()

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

    @torch.no_grad()
    def forward(self, obs: Sequence[float]) -> list[float]:
        if len(obs) != self.obs_dim:
            raise ValueError(f"Expected obs of length {self.obs_dim}, got {len(obs)}.")
        raw = torch.tensor([float(v) for v in obs], dtype=torch.float64, device=self.device)
        normed = torch.clamp((raw - self._obs_mean) / self._obs_std, -self.obs_clip, self.obs_clip)
        action = self.actor(normed.to(dtype=torch.float32).unsqueeze(0)).squeeze(0)
        return [float(v) for v in action.cpu().tolist()]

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
    policy = ItWalksTorchPolicy()
    sample_action = policy.forward([0.0] * policy.obs_dim)
    sample_ctrl = policy.map_action(sample_action)
    print(
        f"Loaded {policy.object_name} (PyTorch) | obs_mode={policy.obs_mode} | "
        f"obs_dim={policy.obs_dim} | act_dim={policy.act_dim} | "
        f"control_hz={policy.control_hz:.1f} Hz"
    )
    print("Zero-obs action:", [round(v, 4) for v in sample_action])
    print("Mapped ctrl:    ", [round(v, 4) for v in sample_ctrl])
