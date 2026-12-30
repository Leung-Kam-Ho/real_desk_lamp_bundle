"""Pure-NumPy multi-action policy engine for exported ItWalks deployment bundles."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class LoadedActionPolicy:
    """In-memory weights and normalization stats for one exported action."""

    name: str
    obs_mode: str
    obs_dim: int
    act_dim: int
    num_joints: int
    control_dt: float
    phase_clock_hz: tuple[float, float]
    ctrl_low: np.ndarray
    ctrl_high: np.ndarray
    obs_mean: np.ndarray
    obs_inv_std: np.ndarray
    obs_clip: float
    joint_vel_clip: float
    w0: np.ndarray
    b0: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    @classmethod
    def from_json(cls, name: str, path: Path) -> LoadedActionPolicy:
        data = json.loads(path.read_text(encoding="utf-8"))
        layers = data["layers"]
        actuators = data["actuators"]
        hz = data.get("phase_clock_hz", [1.0, 2.5])
        return cls(
            name=name,
            obs_mode=str(data["obs_mode"]),
            obs_dim=int(data["obs_dim"]),
            act_dim=int(data["act_dim"]),
            num_joints=int(data["num_joints"]),
            control_dt=float(data.get("control_dt", 0.02)),
            phase_clock_hz=(float(hz[0]), float(hz[1])),
            ctrl_low=np.asarray([a["ctrl_low"] for a in actuators], dtype=np.float64),
            ctrl_high=np.asarray([a["ctrl_high"] for a in actuators], dtype=np.float64),
            obs_mean=np.asarray(data["normalization"]["mean"], dtype=np.float64),
            obs_inv_std=np.asarray(data["normalization"]["inv_std"], dtype=np.float64),
            obs_clip=float(data["normalization"].get("clip", 10.0)),
            joint_vel_clip=float(data.get("joint_vel_clip", 20.0)),
            w0=np.asarray(layers[0]["weight"], dtype=np.float64),
            b0=np.asarray(layers[0]["bias"], dtype=np.float64),
            w1=np.asarray(layers[1]["weight"], dtype=np.float64),
            b1=np.asarray(layers[1]["bias"], dtype=np.float64),
            w2=np.asarray(layers[2]["weight"], dtype=np.float64),
            b2=np.asarray(layers[2]["bias"], dtype=np.float64),
        )

    def build_obs(
        self,
        *,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        prev_action: np.ndarray,
        phase_time: float,
        gravity_local: np.ndarray | None = None,
        ang_vel_local: np.ndarray | None = None,
        z: float = 0.0,
        lin_vel_local: np.ndarray | None = None,
    ) -> np.ndarray:
        f1, f2 = self.phase_clock_hz
        phase_clock = np.array(
            [
                math.sin(2.0 * math.pi * f1 * phase_time),
                math.cos(2.0 * math.pi * f1 * phase_time),
                math.sin(2.0 * math.pi * f2 * phase_time),
                math.cos(2.0 * math.pi * f2 * phase_time),
            ],
            dtype=np.float64,
        )
        j_pos = np.asarray(joint_pos, dtype=np.float64).reshape(self.num_joints)
        j_vel = np.clip(
            np.asarray(joint_vel, dtype=np.float64).reshape(self.num_joints),
            -self.joint_vel_clip,
            self.joint_vel_clip,
        )
        prev = np.asarray(prev_action, dtype=np.float64).reshape(self.act_dim)

        parts: list[np.ndarray] = []
        if self.obs_mode == "full":
            g = np.array([0.0, 0.0, -1.0]) if gravity_local is None else np.asarray(gravity_local, dtype=np.float64).reshape(3)
            lv = np.zeros(3) if lin_vel_local is None else np.asarray(lin_vel_local, dtype=np.float64).reshape(3)
            av = np.zeros(3) if ang_vel_local is None else np.asarray(ang_vel_local, dtype=np.float64).reshape(3)
            parts.extend([np.array([float(z)], dtype=np.float64), g, lv, av])
        elif self.obs_mode == "imu":
            g = np.array([0.0, 0.0, -1.0]) if gravity_local is None else np.asarray(gravity_local, dtype=np.float64).reshape(3)
            av = np.zeros(3) if ang_vel_local is None else np.asarray(ang_vel_local, dtype=np.float64).reshape(3)
            parts.extend([g, av])
        parts.extend([j_pos, j_vel, prev, phase_clock])
        return np.concatenate(parts)

    def infer(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(normalized_action [-1, 1], physical_ctrl [ctrl_low, ctrl_high])``."""
        norm = np.clip((obs - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)
        h0 = np.tanh(self.w0 @ norm + self.b0)
        h1 = np.tanh(self.w1 @ h0 + self.b1)
        action = np.clip(np.tanh(self.w2 @ h1 + self.b2), -1.0, 1.0)
        ctrl = 0.5 * (action + 1.0) * (self.ctrl_high - self.ctrl_low) + self.ctrl_low
        return action, ctrl


class ServoDynamicsEstimator:
    """Sub-stepped 2nd-order PD actuator tracker matching MuJoCo joint dynamics.

    Prevents unphysical single-tick joint teleportation and Nyquist joint-velocity
    oscillations when running closed-loop policies in hardware / Real IMU Mirror mode
    without blocking the 50 Hz loop on half-duplex servo position reads.
    """

    def __init__(
        self,
        *,
        ctrl_low: np.ndarray,
        ctrl_high: np.ndarray,
        kp: np.ndarray,
        kv: np.ndarray,
        fmin: np.ndarray,
        fmax: np.ndarray,
        inertia: np.ndarray,
        damping: float = 0.04,
        substeps: int = 5,
        max_vel_rad_s: float = 11.1,
    ) -> None:
        self.ctrl_low = np.asarray(ctrl_low, dtype=np.float64)
        self.ctrl_high = np.asarray(ctrl_high, dtype=np.float64)
        self.kp = np.asarray(kp, dtype=np.float64)
        self.kv = np.asarray(kv, dtype=np.float64)
        self.fmin = np.asarray(fmin, dtype=np.float64)
        self.fmax = np.asarray(fmax, dtype=np.float64)
        self.inertia = np.maximum(np.asarray(inertia, dtype=np.float64), 1e-4)
        self.damping = max(0.0, float(damping))
        self.substeps = max(1, int(substeps))
        self.max_vel_rad_s = max(0.1, float(max_vel_rad_s))

    @classmethod
    def from_manifest(
        cls,
        manifest: dict[str, Any],
        *,
        inertia_override: np.ndarray | None = None,
    ) -> ServoDynamicsEstimator:
        acts = list(manifest.get("actuators", []))
        n = len(acts)
        ctrl_low = np.asarray([float(a["ctrl_low"]) for a in acts], dtype=np.float64)
        ctrl_high = np.asarray([float(a["ctrl_high"]) for a in acts], dtype=np.float64)
        kp = np.asarray([float(a.get("kp", 10.0)) for a in acts], dtype=np.float64)
        kv = np.asarray([float(a.get("kv", 0.2)) for a in acts], dtype=np.float64)
        fmin = np.asarray([float(a.get("forcerange", [-5.0, 5.0])[0]) for a in acts], dtype=np.float64)
        fmax = np.asarray([float(a.get("forcerange", [-5.0, 5.0])[1]) for a in acts], dtype=np.float64)
        armature = float(manifest.get("joint_armature", 0.0))
        damping = float(manifest.get("joint_damping", 0.04))
        substeps = max(1, int(manifest.get("frame_skip", 5)))
        raw_inertia = inertia_override if inertia_override is not None else manifest.get("joint_inertia_diag")
        if raw_inertia is not None and len(raw_inertia) == n:
            inertia = np.asarray(raw_inertia, dtype=np.float64)
        else:
            inertia = np.full(n, max(armature * 4.0, 0.005), dtype=np.float64)
        return cls(
            ctrl_low=ctrl_low,
            ctrl_high=ctrl_high,
            kp=kp,
            kv=kv,
            fmin=fmin,
            fmax=fmax,
            inertia=inertia,
            damping=damping,
            substeps=substeps,
        )

    def step(
        self,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        targets: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(joint_pos, dtype=np.float64).copy()
        vel = np.asarray(joint_vel, dtype=np.float64).copy()
        tgt = np.clip(np.asarray(targets, dtype=np.float64), self.ctrl_low, self.ctrl_high)
        h = max(float(dt), 1e-4) / float(self.substeps)
        for _ in range(self.substeps):
            tau = np.clip(self.kp * (tgt - pos) - self.kv * vel, self.fmin, self.fmax)
            acc = (tau - self.damping * vel) / self.inertia
            vel = np.clip(vel + acc * h, -self.max_vel_rad_s, self.max_vel_rad_s)
            pos = pos + vel * h
            low_hit = pos < self.ctrl_low
            high_hit = pos > self.ctrl_high
            pos = np.clip(pos, self.ctrl_low, self.ctrl_high)
            vel = np.where((low_hit & (vel < 0.0)) | (high_hit & (vel > 0.0)), 0.0, vel)
        return pos, vel


class BundlePolicyEngine:
    """Multi-action controller with smooth auto-idle pose return and E-stop."""

    def __init__(self, bundle_root: str | Path) -> None:
        self.root = Path(bundle_root).resolve()
        self.manifest: dict[str, Any] = json.loads(
            (self.root / "manifest.json").read_text(encoding="utf-8")
        )
        self.object_name: str = str(self.manifest["object_name"])
        self.display_name: str = str(self.manifest["display_name"])
        self.control_dt: float = float(self.manifest.get("control_dt", 0.02))
        self.control_hz: float = float(self.manifest.get("control_hz", 50.0))
        self.actuators: list[dict[str, Any]] = list(self.manifest["actuators"])
        self.ctrl_low = np.asarray([a["ctrl_low"] for a in self.actuators], dtype=np.float64)
        self.ctrl_high = np.asarray([a["ctrl_high"] for a in self.actuators], dtype=np.float64)
        self.idle_pose = np.asarray(self.manifest["idle_pose"], dtype=np.float64)
        self.num_joints = len(self.actuators)

        self.policies: dict[str, LoadedActionPolicy] = {}
        for entry in self.manifest["actions"]:
            name = str(entry["name"])
            policy_json = self.root / "policies" / name / "policy.json"
            self.policies[name] = LoadedActionPolicy.from_json(name, policy_json)

        self.targets: np.ndarray = self.idle_pose.copy()
        self.prev_action: np.ndarray = self.targets_to_normalized(self.targets)
        self.active_action: str | None = None
        self.phase_time: float = 0.0
        self.auto_idle: bool = True
        self.idle_returning: bool = False
        self.idle_delay_remaining: float = 0.0
        self.idle_speed_rad_s: float = 0.85
        self.idle_min_duration_s: float = 0.55
        self.idle_min_upright: float = 0.70
        self._idle_start_pose: np.ndarray | None = None
        self._idle_elapsed: float = 0.0
        self._idle_duration: float = 0.0
        self.estopped: bool = False

    def targets_to_normalized(self, targets: np.ndarray) -> np.ndarray:
        span = np.maximum(self.ctrl_high - self.ctrl_low, 1e-6)
        return np.clip(2.0 * (np.asarray(targets, dtype=np.float64) - self.ctrl_low) / span - 1.0, -1.0, 1.0)

    def set_active_action(
        self, name: str | None, *, hold_pos: np.ndarray | None = None
    ) -> None:
        if name is None:
            if self.active_action is not None:
                self.active_action = None
                if hold_pos is not None:
                    self.targets = np.clip(
                        np.asarray(hold_pos, dtype=np.float64), self.ctrl_low, self.ctrl_high
                    )
                    self.prev_action = self.targets_to_normalized(self.targets)
                if self.auto_idle:
                    self.idle_delay_remaining = 0.25
                    self.idle_returning = True
                    self._idle_start_pose = None
                    self._idle_elapsed = 0.0
                    self._idle_duration = 0.0
            return
        if name not in self.policies:
            raise KeyError(f"Unknown action {name!r}; available: {sorted(self.policies)}")
        self.estopped = False
        self.idle_returning = False
        self.idle_delay_remaining = 0.0
        self._idle_start_pose = None
        if self.active_action != name:
            self.active_action = name
            self.phase_time = 0.0
            self.prev_action = self.targets_to_normalized(self.targets)

    def go_to_idle(self) -> None:
        self.estopped = False
        self.active_action = None
        self.idle_delay_remaining = 0.0
        self.idle_returning = True
        self._idle_start_pose = None
        self._idle_elapsed = 0.0
        self._idle_duration = 0.0

    def set_manual_target(self, index: int, value_rad: float) -> None:
        if index < 0 or index >= self.num_joints:
            raise IndexError(f"Joint index {index} out of range 0..{self.num_joints - 1}")
        self.estopped = False
        self.active_action = None
        self.idle_returning = False
        self._idle_start_pose = None
        self.targets[index] = float(np.clip(value_rad, self.ctrl_low[index], self.ctrl_high[index]))

    def estop(self) -> None:
        self.estopped = True
        self.active_action = None
        self.idle_returning = False
        self._idle_start_pose = None

    def step(
        self,
        *,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        gravity_local: np.ndarray,
        ang_vel_local: np.ndarray,
        dt: float | None = None,
    ) -> np.ndarray:
        """Compute next joint position targets (rad) for one control tick."""
        step_dt = self.control_dt if dt is None else float(dt)
        if self.estopped:
            return self.targets.copy()

        if self.active_action is not None:
            pol = self.policies[self.active_action]
            obs = pol.build_obs(
                joint_pos=joint_pos,
                joint_vel=joint_vel,
                prev_action=self.prev_action,
                phase_time=self.phase_time,
                gravity_local=gravity_local,
                ang_vel_local=ang_vel_local,
            )
            action, ctrl = pol.infer(obs)
            self.prev_action = action
            self.targets = ctrl
            self.phase_time += step_dt
            return self.targets.copy()

        if self.idle_returning:
            upright = float(-gravity_local[2])
            if upright < self.idle_min_upright:
                return self.targets.copy()
            if self.idle_delay_remaining > 0.0:
                self.idle_delay_remaining = max(0.0, self.idle_delay_remaining - step_dt)
                return self.targets.copy()
            if self._idle_start_pose is None:
                self._idle_start_pose = self.targets.copy()
                max_delta = float(np.max(np.abs(self.idle_pose - self._idle_start_pose)))
                if max_delta <= 1e-4:
                    self.targets = self.idle_pose.copy()
                    self.idle_returning = False
                    self._idle_start_pose = None
                    return self.targets.copy()
                self._idle_duration = max(
                    self.idle_min_duration_s,
                    max_delta / max(self.idle_speed_rad_s, 1e-3),
                )
                self._idle_elapsed = 0.0
            self._idle_elapsed += step_dt
            u = min(1.0, self._idle_elapsed / max(self._idle_duration, 1e-6))
            # Minimum-jerk quintic smoothstep (zero velocity & zero acceleration at both ends).
            s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
            self.targets = np.clip(
                self._idle_start_pose + s * (self.idle_pose - self._idle_start_pose),
                self.ctrl_low,
                self.ctrl_high,
            )
            if u >= 1.0:
                self.targets = self.idle_pose.copy()
                self.idle_returning = False
                self._idle_start_pose = None
        return self.targets.copy()
