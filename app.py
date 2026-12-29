"""Standalone Real-Robot + 3D MuJoCo Playground for exported ItWalks bundles.

Launch with:
    uv run playground

Runs an ItWalks-style web UI with:
- Live 3D MuJoCo viewport (orbit/zoom camera, Reset, Tip Over, Sim vs. Real-IMU mode)
- Pure-NumPy 50 Hz multi-action policy engine (hold-to-run 1..9, Auto-Idle, E-Stop)
- Live in-browser serial device selectors for ST3215-HS servos & IMU (H30 USB-serial / UDP ROS 2 / Mock)
"""

from __future__ import annotations

import argparse
import asyncio
import threading
import time
import webbrowser
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from runtime.h30_imu_bridge import DEFAULT_H30_BAUDRATE, H30ImuBridge
from runtime.hardware import ImuSource, MockImuSource, UdpImuSource
from runtime.policy_engine import BundlePolicyEngine, ServoDynamicsEstimator
from runtime.sim_viewer import BundleSimViewer, FrameHub
from runtime.st3215_bridge import (
    DEFAULT_BAUDRATE,
    SUPPORTED_BAUDRATES,
    ST3215Bridge,
    list_serial_ports,
)

BUNDLE_ROOT = Path(__file__).resolve().parent


class ActionRequest(BaseModel):
    name: str | None = None


class TargetRequest(BaseModel):
    index: int
    value: float


class AutoIdleRequest(BaseModel):
    enabled: bool


class ModeRequest(BaseModel):
    mode: str  # "sim" or "hardware"


class CameraRequest(BaseModel):
    preset: str | None = None
    d_azimuth: float = 0.0
    d_elevation: float = 0.0
    d_distance: float = 0.0


class ServoConnectRequest(BaseModel):
    port: str | None = None
    transport: str = "esp32_s3"
    baudrate: int | None = None


class ServoTorqueRequest(BaseModel):
    enabled: bool


class ServoSyncSourceRequest(BaseModel):
    sync_source: str  # "sim_pos" (PD-filtered qpos) or "target" (raw policy setpoint)


class ImuConnectRequest(BaseModel):
    source: str = "h30"  # "h30", "udp", or "mock"
    port: str | None = None
    baudrate: int = DEFAULT_H30_BAUDRATE
    mount_rpy_deg: str = "0,0,0"
    udp_port: int = 9870


def _parse_rpy(raw: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in str(raw or "0,0,0").replace(" ", ",").split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated angles (roll,pitch,yaw), got {raw!r}.")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


class DeploymentRuntime:
    """Owns the 50 Hz policy engine, MuJoCo 3D viewer, IMU source, and ST3215 servo bridge."""

    def __init__(
        self,
        bundle_root: Path = BUNDLE_ROOT,
        *,
        imu_source: ImuSource | None = None,
        enable_sim: bool = True,
        width: int = 1280,
        height: int = 720,
    ) -> None:
        self.engine = BundlePolicyEngine(bundle_root)
        self.imu: ImuSource = imu_source if imu_source is not None else MockImuSource()
        self.hub = FrameHub()
        self.sim: BundleSimViewer | None = (
            BundleSimViewer(bundle_root, self.engine.manifest, width=width, height=height)
            if enable_sim
            else None
        )
        self.mode: str = "sim" if self.sim is not None else "hardware"

        offsets_map = self.engine.manifest.get("urdf_joint_offsets_deg", {})
        joint_names = [a["joint"] for a in self.engine.actuators]
        offsets_seq = [float(offsets_map.get(name, 0.0)) for name in joint_names]
        self.servo = ST3215Bridge(
            joint_labels=joint_names,
            default_offsets_deg=offsets_seq,
        )
        # Default to PD-filtered joint positions so stiff physical ST3215 servos track the
        # smooth actuator trajectory from MuJoCo/ServoDynamicsEstimator instead of snapping
        # directly to raw soft-PD policy setpoints.
        self.servo.configure(sync_source="sim_pos")

        self._lock = threading.Lock()
        self._imu_lock = threading.Lock()
        self._pending_reset = False
        self._pending_tip = False
        self._joint_pos = self.engine.idle_pose.copy()
        self._joint_vel = np.zeros(self.engine.num_joints, dtype=np.float64)
        self._sim_g = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._sim_w = np.zeros(3, dtype=np.float64)
        self._upright = 1.0
        self._distance_x = 0.0
        self._tick_count = 0

        if self.sim is not None:
            self.sim.reset(self.engine.idle_pose)
            self._joint_pos, self._joint_vel, self._sim_g, self._sim_w, self._upright, self._distance_x = (
                self.sim.read_sim_sensors()
            )
            inertia_override = (
                None if self.engine.manifest.get("joint_inertia_diag") else self.sim.joint_inertia_diag()
            )
        else:
            inertia_override = None
        self._servo_estimator = ServoDynamicsEstimator.from_manifest(
            self.engine.manifest,
            inertia_override=inertia_override,
        )

    def set_mode(self, mode: str) -> dict[str, Any]:
        clean = mode.strip().lower()
        if clean not in ("sim", "hardware"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'sim' or 'hardware'.")
        if clean == "sim" and self.sim is None:
            raise RuntimeError("MuJoCo simulation is disabled (--no-sim).")
        with self._lock:
            self.mode = clean
            if clean == "hardware":
                self._joint_vel = np.zeros(self.engine.num_joints, dtype=np.float64)
        return self.get_state()

    def request_reset(self) -> dict[str, Any]:
        with self._lock:
            self._pending_reset = True
            self.engine.estopped = False
            self.engine.active_action = None
            self.engine.idle_returning = False
            self.engine.targets = self.engine.idle_pose.copy()
        return self.get_state()

    def request_tip_over(self) -> dict[str, Any]:
        with self._lock:
            self._pending_tip = True
            self.engine.estopped = False
            self.engine.active_action = None
            self.engine.idle_returning = False
        return self.get_state()

    def step_once(self) -> None:
        """Advance one 50 Hz control tick (must be called on the MuJoCo owner thread)."""
        dt = self.engine.control_dt
        with self._imu_lock:
            imu = self.imu
        real_g, real_w = imu.get_imu_observation()

        with self._lock:
            if self.sim is not None and self._pending_reset:
                self._pending_reset = False
                self.sim.reset(self.engine.idle_pose)
                self._joint_pos, self._joint_vel, self._sim_g, self._sim_w, self._upright, self._distance_x = (
                    self.sim.read_sim_sensors()
                )
            elif self.sim is not None and self._pending_tip:
                self._pending_tip = False
                self.sim.tip_over()
                self._joint_pos, self._joint_vel, self._sim_g, self._sim_w, self._upright, self._distance_x = (
                    self.sim.read_sim_sensors()
                )
                self.engine.targets = self._joint_pos.copy()

            use_sim = self.mode == "sim" and self.sim is not None
            g_obs = self._sim_g if use_sim else real_g
            w_obs = self._sim_w if use_sim else real_w

            targets = self.engine.step(
                joint_pos=self._joint_pos,
                joint_vel=self._joint_vel,
                gravity_local=g_obs,
                ang_vel_local=w_obs,
                dt=dt,
            )

            if use_sim and self.sim is not None:
                self._joint_pos, self._joint_vel, self._sim_g, self._sim_w, self._upright, self._distance_x = (
                    self.sim.step_physics(targets)
                )
            else:
                self._joint_pos, self._joint_vel = self._servo_estimator.step(
                    self._joint_pos,
                    self._joint_vel,
                    targets,
                    dt=dt,
                )
                self._upright = float(-real_g[2])
                if self.sim is not None:
                    self.sim.mirror_kinematics(self._joint_pos, real_g)

            self._tick_count += 1
            estopped = self.engine.estopped
            servo_cmd = (
                self._joint_pos.copy()
                if self.servo.sync_source == "sim_pos"
                else targets.copy()
            )

        if not estopped and self.servo.connected:
            self.servo.enqueue_all(servo_cmd)

    def publish_frame(self) -> bytes | None:
        if self.sim is None:
            return None
        with self._lock:
            jpeg = self.sim.render_jpeg(quality=80)
        self.hub.publish(jpeg)
        return jpeg

    def stop(self) -> None:
        self.hub.close()
        self.servo.close()
        with self._imu_lock:
            self.imu.close()
        if self.sim is not None:
            self.sim.close()

    def connect_imu(
        self,
        *,
        source: str,
        port: str | None = None,
        baudrate: int = DEFAULT_H30_BAUDRATE,
        mount_rpy_deg: str = "0,0,0",
        udp_port: int = 9870,
    ) -> dict[str, Any]:
        mode = source.strip().lower()
        new_imu: ImuSource
        if mode == "mock":
            new_imu = MockImuSource()
        elif mode == "udp":
            new_imu = UdpImuSource(port=int(udp_port))
        elif mode == "h30":
            clean_port = (port or "").strip()
            if not clean_port:
                ports = list_serial_ports()
                if not ports:
                    raise ValueError("No serial ports found for H30 IMU.")
                clean_port = str(ports[0]["device"])
            rpy = _parse_rpy(mount_rpy_deg)
            bridge = H30ImuBridge(mount_rpy_deg=rpy)
            bridge.connect(port=clean_port, baudrate=int(baudrate))
            new_imu = bridge
        else:
            raise ValueError(f"Unsupported IMU source {source!r}; expected mock, h30, or udp.")

        with self._imu_lock:
            old_imu = self.imu
            self.imu = new_imu
        try:
            old_imu.close()
        except Exception:
            pass
        return self.get_state()

    def disconnect_imu(self) -> dict[str, Any]:
        return self.connect_imu(source="mock")

    def calibrate_imu_gyro(self) -> dict[str, Any]:
        with self._imu_lock:
            imu = self.imu
        cal_fn = getattr(imu, "calibrate_level_and_gyro", None)
        if not callable(cal_fn):
            raise RuntimeError("Level & gyro calibration requires an H30 USB-Serial or UDP IMU connection.")
        cal = cal_fn(samples=50, timeout=3.0)
        state = self.get_state()
        state["calibrated_gyro_bias_rad_s"] = cal["gyro_bias_rad_s"]
        state["calibrated_level_offset_rpy_deg"] = cal["level_offset_rpy_deg"]
        return state

    def get_state(self) -> dict[str, Any]:
        with self._imu_lock:
            imu_status = self.imu.get_status()
        with self._lock:
            use_sim = self.mode == "sim" and self.sim is not None
            active_g = self._sim_g.tolist() if use_sim else imu_status.get("gravity_local", [0.0, 0.0, -1.0])
            active_w = self._sim_w.tolist() if use_sim else imu_status.get("ang_vel_local", [0.0, 0.0, 0.0])
            return {
                "object_name": self.engine.object_name,
                "display_name": self.engine.display_name,
                "caption": self.engine.manifest.get("caption", ""),
                "sim_available": self.sim is not None,
                "mode": self.mode,
                "control_hz": self.engine.control_hz,
                "tick_count": self._tick_count,
                "distance_x": round(self._distance_x, 3),
                "upright": round(self._upright, 4),
                "active_gravity_local": [round(float(v), 4) for v in active_g],
                "active_ang_vel_local": [round(float(v), 4) for v in active_w],
                "actions": list(self.engine.policies.keys()),
                "active_action": self.engine.active_action,
                "auto_idle": self.engine.auto_idle,
                "idle_returning": self.engine.idle_returning,
                "estopped": self.engine.estopped,
                "actuators": self.engine.actuators,
                "targets": [round(float(v), 4) for v in self.engine.targets],
                "joint_pos": [round(float(v), 4) for v in self._joint_pos],
                "idle_pose": [round(float(v), 4) for v in self.engine.idle_pose],
                "imu": imu_status,
                "servo": self.servo.get_status(),
                "serial_ports": list_serial_ports(),
                "supported_servo_baudrates": list(SUPPORTED_BAUDRATES),
                "default_servo_baudrate": DEFAULT_BAUDRATE,
            }


_HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no, viewport-fit=cover" />
<title>ItWalks Playground</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --card: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    gap: 12px;
    flex-shrink: 0;
  }
  .brand { display: flex; align-items: baseline; gap: 10px; min-width: 0; }
  .brand h1 { margin: 0; font-size: 16px; font-weight: 700; white-space: nowrap; }
  .obj-badge {
    font-size: 12px; padding: 2px 8px; border-radius: 999px;
    background: #172554; color: var(--accent); border: 1px solid #1d4ed8;
  }
  .caption { font-size: 12px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .pills {
    display: flex; align-items: center; gap: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; flex-shrink: 0;
  }
  .pill { padding: 3px 9px; border-radius: 999px; background: var(--card); border: 1px solid var(--border); }
  .pill.live { border-color: #15803d; color: #86efac; }
  .pill.policy { border-color: #10b981; background: #064e3b; color: #a7f3d0; }
  .pill.estop { border-color: #b91c1c; background: #450a0a; color: #fca5a5; }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 400px;
    min-height: 0;
  }
  @media (max-width: 960px) {
    body { height: auto; min-height: 100dvh; overflow-y: auto; -webkit-tap-highlight-color: transparent; }
    header { padding: 8px 12px; flex-wrap: wrap; gap: 6px; }
    .brand h1 { font-size: 14px; }
    .caption, .kbd { display: none; }
    .pills { gap: 5px; font-size: 11px; flex-wrap: wrap; }
    .pill { padding: 2px 7px; }
    main { grid-template-columns: 1fr; flex: none; }
    .stage { position: sticky; top: 0; z-index: 20; border-bottom: 1px solid var(--border); }
    .viewport-wrap { height: 34vh; min-height: 200px; max-height: 300px; touch-action: none; }
    .cam-bar { bottom: 8px; left: 8px; right: 8px; gap: 5px; flex-wrap: wrap; }
    .cam-bar .group { gap: 4px; }
    .cam-btn { padding: 6px 8px; font-size: 11px; }
    .sidebar { border-left: none; padding: 10px 10px calc(24px + env(safe-area-inset-bottom)); overflow: visible; }
    #actions { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 9px; }
    button.action-btn {
      width: 100%; min-height: 56px; font-size: 15px; border-radius: 12px;
      touch-action: none; -webkit-touch-callout: none;
    }
    .action-safety-row { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; }
    .action-safety-row button { width: 100%; min-height: 46px; font-size: 14px; border-radius: 10px; }
    button { min-height: 38px; font-size: 13px; }
    button.sm { min-height: 28px; }
    select, input[type="text"], input[type="number"] { font-size: 16px; padding: 8px 10px; }
    input[type="range"] { height: 28px; }
  }
  .stage {
    padding: 0;
    display: flex;
    flex-direction: column;
    min-height: 0;
    position: relative;
    background: #060b16;
  }
  .viewport-wrap {
    position: relative;
    flex: 1;
    width: 100%;
    height: 100%;
    min-height: 0;
    background: #060b16;
    overflow: hidden;
    cursor: grab;
    user-select: none;
    -webkit-user-select: none;
    touch-action: none;
  }
  .viewport-wrap:active { cursor: grabbing; }
  .viewport-wrap img {
    width: 100%; height: 100%; object-fit: cover; display: block; pointer-events: none;
  }
  .cam-bar {
    position: absolute; bottom: 14px; left: 14px; right: 14px;
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    pointer-events: none;
  }
  .cam-bar .group { display: flex; gap: 6px; pointer-events: auto; flex-wrap: wrap; }
  .cam-btn {
    background: rgba(15, 23, 42, 0.84); color: var(--text);
    border: 1px solid rgba(148, 163, 184, 0.35);
    border-radius: 6px; padding: 5px 10px; font-size: 11px; font-weight: 600; cursor: pointer;
    backdrop-filter: blur(6px);
  }
  .cam-btn:hover { border-color: var(--accent); }
  .cam-btn.active { background: #1d4ed8; border-color: #60a5fa; }
  .sidebar {
    background: var(--panel);
    border-left: 1px solid var(--border);
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    overflow-y: auto;
  }
  details.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0;
    overflow: hidden;
    flex-shrink: 0;
  }
  details.card > summary {
    list-style: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 12px;
    cursor: pointer;
    user-select: none;
    gap: 8px;
  }
  details.card > summary::-webkit-details-marker { display: none; }
  details.card > summary:hover { background: rgba(255,255,255,0.03); }
  .sum-title {
    display: flex; align-items: center; gap: 7px;
    font-size: 11px; font-weight: 700;
    color: var(--muted); text-transform: uppercase; letter-spacing: .06em;
  }
  .chev {
    display: inline-block; font-size: 10px; color: var(--muted);
    transition: transform .15s ease;
  }
  details.card[open] > summary .chev { transform: rotate(90deg); }
  .card-body {
    padding: 0 12px 12px;
    border-top: 1px solid rgba(51, 65, 85, 0.55);
    padding-top: 10px;
  }
  .btn-row { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
  button {
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 11px; cursor: pointer; font-size: 12px; font-weight: 600;
  }
  button:hover { border-color: var(--accent); }
  button.primary { background: #1d4ed8; border-color: #3b82f6; }
  button.action-btn {
    padding: 9px 14px; font-size: 13px; background: #0f172a;
    border: 1px solid #475569; user-select: none; -webkit-user-select: none;
    -webkit-touch-callout: none; touch-action: none;
  }
  button.action-btn.active { background: #059669; border-color: #34d399; color: #ecfdf5; }
  button.danger { background: #991b1b; border-color: #ef4444; color: #fef2f2; }
  button.sm { padding: 4px 8px; font-size: 11px; }
  .kbd {
    display: inline-block; font-family: ui-monospace, monospace; font-size: 10px;
    padding: 1px 4px; margin-right: 5px; border-radius: 4px;
    background: rgba(255,255,255,0.12); color: #cbd5e1;
  }
  .field { display: flex; flex-direction: column; gap: 3px; margin-bottom: 8px; }
  .field label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
  .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  select, input[type="text"], input[type="number"] {
    width: 100%; background: #0f172a; color: var(--text);
    border: 1px solid var(--border); border-radius: 7px; padding: 6px 8px;
    font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .slider-row { margin-bottom: 8px; }
  .slider-row:last-child { margin-bottom: 0; }
  .slider-label { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 2px; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  input[type="range"] { width: 100%; accent-color: var(--accent); }
  .telemetry-grid { display: grid; grid-template-columns: 78px 1fr; gap: 12px; align-items: center; }
  .kv { display: grid; grid-template-columns: auto 1fr; gap: 2px 10px; font-size: 11px; }
  .kv .k { color: var(--muted); }
  .ch-list { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
  .ch-chip { font-size: 11px; padding: 2px 7px; border-radius: 6px; background: #0f172a; border: 1px solid var(--border); }
  .ch-chip.on { border-color: #15803d; color: #86efac; }
  .err {
    margin-top: 8px; padding: 6px 8px; border-radius: 7px; font-size: 11px;
    background: #450a0a; border: 1px solid #b91c1c; color: #fecaca; display: none;
  }
  .hint { font-size: 11px; color: var(--muted); margin-top: 5px; }
  label.toggle { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; color: var(--muted); cursor: pointer; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>ItWalks Playground</h1>
    <span class="obj-badge" id="obj-badge">loading...</span>
    <span class="caption" id="caption"></span>
  </div>
  <div class="pills">
    <span class="pill" id="dist-pill">+0.00m</span>
    <span class="pill" id="mode-pill">IDLE</span>
    <span class="pill" id="imu-pill">IMU: mock</span>
    <span class="pill" id="servo-pill">ST3215: offline</span>
  </div>
</header>

<main>
  <section class="stage">
    <div class="viewport-wrap" id="viewport-wrap">
      <img id="stream-img" src="/stream.mjpg" alt="MuJoCo 3D Viewport" />
      <div class="cam-bar">
        <div class="group">
          <button class="cam-btn" onclick="camPreset('3/4')">3/4</button>
          <button class="cam-btn" onclick="camPreset('front')">Front</button>
          <button class="cam-btn" onclick="camPreset('side')">Side</button>
          <button class="cam-btn" onclick="camPreset('back')">Back</button>
          <button class="cam-btn" onclick="camPreset('top')">Top</button>
        </div>
        <div class="group">
          <button class="cam-btn" id="btn-sim-mode" onclick="post('/api/mode', {mode:'sim'})">Sim Physics</button>
          <button class="cam-btn" id="btn-hw-mode" onclick="post('/api/mode', {mode:'hardware'})">Real IMU Mirror</button>
          <button class="cam-btn" onclick="post('/api/reset', {})">Reset (R)</button>
          <button class="cam-btn" onclick="post('/api/tip', {})">Tip Over</button>
        </div>
      </div>
    </div>
  </section>

  <aside class="sidebar">
    <details class="card" open>
      <summary>
        <span class="sum-title"><span class="chev">&#9654;</span>Policy Actions (Hold)</span>
        <label class="toggle" onclick="event.stopPropagation()">
          <input type="checkbox" id="auto-idle" checked onchange="post('/api/auto-idle', {enabled: this.checked})" />
          Auto Idle
        </label>
      </summary>
      <div class="card-body">
        <div id="actions" class="btn-row"></div>
        <div class="btn-row action-safety-row" style="margin-top: 9px;">
          <button onclick="post('/api/idle', {})"><span class="kbd">I</span>Idle Pose</button>
          <button class="danger" onclick="post('/api/estop', {})"><span class="kbd">Space</span>E-STOP</button>
        </div>
      </div>
    </details>

    <details class="card" id="card-sliders" open>
      <summary>
        <span class="sum-title"><span class="chev">&#9654;</span>Joint Sliders</span>
        <span class="mono" style="font-size: 11px; color: var(--muted);" id="hz-label">50 Hz</span>
      </summary>
      <div class="card-body">
        <div id="sliders"></div>
      </div>
    </details>

    <details class="card" open>
      <summary>
        <span class="sum-title"><span class="chev">&#9654;</span>ST3215-HS Servo Bridge</span>
        <button class="sm" onclick="event.preventDefault(); event.stopPropagation(); refreshPorts()">&#8635; Ports</button>
      </summary>
      <div class="card-body">
        <div class="field">
          <label>Serial Device</label>
          <select id="servo-port"></select>
        </div>
        <div class="row-2">
          <div class="field">
            <label>Transport</label>
            <select id="servo-transport">
              <option value="esp32_s3">esp32_s3 (USB CDC)</option>
              <option value="usb_ttl">usb_ttl (scservo_sdk)</option>
            </select>
          </div>
          <div class="field">
            <label>Bus Baud</label>
            <select id="servo-baud">
              <option value="1000000" selected>1000000</option>
              <option value="500000">500000</option>
              <option value="250000">250000</option>
              <option value="115200">115200</option>
            </select>
          </div>
        </div>
        <div class="field">
          <label>Command Stream</label>
          <select id="servo-sync-source" onchange="post('/api/servo/sync-source', {sync_source: this.value}, 'servo-err')">
            <option value="sim_pos" selected>PD-filtered qpos (recommended)</option>
            <option value="target">Raw policy target (q_des)</option>
          </select>
        </div>
        <div class="btn-row">
          <button class="primary sm" onclick="connectServo()">Connect</button>
          <button class="sm" onclick="post('/api/servo/disconnect', {})">Disconnect</button>
          <button class="sm" onclick="post('/api/servo/torque', {enabled: false})">Torque Off</button>
          <button class="sm" onclick="post('/api/servo/torque', {enabled: true})">Torque On</button>
        </div>
        <div class="ch-list mono" id="servo-channels"></div>
        <div class="err" id="servo-err"></div>
      </div>
    </details>

    <details class="card" open>
      <summary>
        <span class="sum-title"><span class="chev">&#9654;</span>IMU Bridge &amp; Attitude</span>
        <button class="sm" onclick="event.preventDefault(); event.stopPropagation(); refreshPorts()">&#8635; Ports</button>
      </summary>
      <div class="card-body">
        <div class="telemetry-grid" style="margin-bottom: 10px;">
          <svg viewBox="-50 -50 100 100" width="76" height="76" style="background:#0f172a;border-radius:50%;border:1px solid #334155;">
            <line x1="-42" y1="0" x2="42" y2="0" stroke="#334155" stroke-width="1"/>
            <line x1="0" y1="-42" x2="0" y2="42" stroke="#334155" stroke-width="1"/>
            <line id="g-line" x1="0" y1="0" x2="0" y2="0" stroke="#38bdf8" stroke-width="3" stroke-linecap="round"/>
            <circle id="g-dot" cx="0" cy="0" r="5" fill="#22c55e"/>
          </svg>
          <div class="kv mono">
            <span class="k">upright</span><span id="imu-up">-</span>
            <span class="k">g_local</span><span id="imu-g">-</span>
            <span class="k">w_local</span><span id="imu-w">-</span>
            <span class="k">rate</span><span id="imu-rate">-</span>
          </div>
        </div>
        <div class="field">
          <label>IMU Source</label>
          <select id="imu-source" onchange="syncImuForm()">
            <option value="h30">H30 USB-Serial (Yesense 0x59 0x53)</option>
            <option value="udp">UDP (ROS 2 / Wi-Fi forwarder)</option>
            <option value="mock">Mock (upright dry-run)</option>
          </select>
        </div>
        <div id="imu-h30-fields">
          <div class="field">
            <label>Serial Device</label>
            <select id="imu-port"></select>
          </div>
          <div class="row-2">
            <div class="field">
              <label>Baudrate</label>
              <select id="imu-baud">
                <option value="460800" selected>460800</option>
                <option value="921600">921600</option>
                <option value="230400">230400</option>
                <option value="115200">115200</option>
              </select>
            </div>
            <div class="field">
              <label>Mount RPY (deg)</label>
              <input type="text" id="imu-rpy" value="0,0,0" />
            </div>
          </div>
        </div>
        <div id="imu-udp-fields" style="display:none;">
          <div class="field">
            <label>UDP Listen Port</label>
            <input type="number" id="imu-udp-port" value="9870" min="1" max="65535" />
          </div>
          <div class="hint mono">python3 runtime/ros2_imu_bridge.py --topic /imu/data --udp-port 9870</div>
        </div>
        <div class="btn-row" style="margin-top: 8px;">
          <button class="primary sm" onclick="connectImu()">Connect IMU</button>
          <button class="sm" onclick="post('/api/imu/disconnect', {})">Disconnect</button>
          <button class="sm" onclick="post('/api/imu/calibrate', {}, 'imu-err')">Zero Level &amp; Gyro</button>
        </div>
        <div class="hint mono" id="imu-cal-info"></div>
        <div class="err" id="imu-err"></div>
      </div>
    </details>
  </aside>
</main>

<script>
let initialized = false;
let actionList = [];
let dragging = false;
let lastX = 0, lastY = 0;

async function post(url, body, errElId) {
  if (errElId) { const el = document.getElementById(errElId); el.style.display = 'none'; }
  const res = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok && errElId) {
    const el = document.getElementById(errElId);
    el.textContent = data.detail || ('HTTP ' + res.status);
    el.style.display = 'block';
  }
  return data;
}

function camPreset(preset) { post('/api/camera', { preset }); }

const vp = document.getElementById('viewport-wrap');
vp.addEventListener('pointerdown', (e) => {
  if (e.target.closest('button')) return;
  dragging = true; lastX = e.clientX; lastY = e.clientY;
});
window.addEventListener('pointerup', () => { dragging = false; });
window.addEventListener('pointermove', (e) => {
  if (!dragging) return;
  const dx = e.clientX - lastX;
  const dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  post('/api/camera', { d_azimuth: -dx * 0.4, d_elevation: -dy * 0.35 });
});
vp.addEventListener('wheel', (e) => {
  e.preventDefault();
  post('/api/camera', { d_distance: e.deltaY * 0.002 });
}, { passive: false });

function populatePortSelect(selectId, ports) {
  const sel = document.getElementById(selectId);
  const prev = sel.value;
  sel.innerHTML = '';
  if (!ports || ports.length === 0) {
    const opt = document.createElement('option');
    opt.value = ''; opt.textContent = '(no serial devices detected)';
    sel.appendChild(opt);
    return;
  }
  ports.forEach((p) => {
    const opt = document.createElement('option');
    opt.value = p.device;
    opt.textContent = p.description ? `${p.device} — ${p.description}` : p.device;
    sel.appendChild(opt);
  });
  if (prev && ports.some((p) => p.device === prev)) {
    sel.value = prev;
  } else if (selectId === 'servo-port') {
    const esp = ports.find((p) => p.is_esp32) || ports.find((p) => p.is_usb);
    if (esp) sel.value = esp.device;
  } else if (selectId === 'imu-port') {
    const imu = ports.find((p) => p.is_usb && !p.is_esp32) || ports.find((p) => p.is_usb);
    if (imu) sel.value = imu.device;
  }
}

async function refreshPorts() {
  const res = await fetch('/api/ports');
  const data = await res.json();
  populatePortSelect('servo-port', data.ports);
  populatePortSelect('imu-port', data.ports);
}

function syncImuForm() {
  const src = document.getElementById('imu-source').value;
  document.getElementById('imu-h30-fields').style.display = src === 'h30' ? 'block' : 'none';
  document.getElementById('imu-udp-fields').style.display = src === 'udp' ? 'block' : 'none';
}

function connectServo() {
  post('/api/servo/connect', {
    port: document.getElementById('servo-port').value || null,
    transport: document.getElementById('servo-transport').value,
    baudrate: parseInt(document.getElementById('servo-baud').value, 10),
  }, 'servo-err');
}

function connectImu() {
  post('/api/imu/connect', {
    source: document.getElementById('imu-source').value,
    port: document.getElementById('imu-port').value || null,
    baudrate: parseInt(document.getElementById('imu-baud').value, 10),
    mount_rpy_deg: document.getElementById('imu-rpy').value,
    udp_port: parseInt(document.getElementById('imu-udp-port').value, 10),
  }, 'imu-err');
}

async function poll() {
  const res = await fetch('/api/state');
  const st = await res.json();
  document.getElementById('obj-badge').textContent = st.object_name;
  document.getElementById('caption').textContent = st.display_name;
  document.getElementById('hz-label').textContent = `${st.control_hz.toFixed(0)} Hz`;
  document.getElementById('dist-pill').textContent = `${st.distance_x >= 0 ? '+' : ''}${Number(st.distance_x).toFixed(2)}m`;
  document.getElementById('viewport-wrap').style.display = st.sim_available ? 'block' : 'none';
  document.getElementById('btn-sim-mode').classList.toggle('active', st.mode === 'sim');
  document.getElementById('btn-hw-mode').classList.toggle('active', st.mode === 'hardware');

  if (!initialized) {
    initialized = true;
    if (window.matchMedia && window.matchMedia('(max-width: 960px)').matches) {
      const slCard = document.getElementById('card-sliders');
      if (slCard) slCard.open = false;
    }
    actionList = st.actions;
    populatePortSelect('servo-port', st.serial_ports);
    populatePortSelect('imu-port', st.serial_ports);
    const actDiv = document.getElementById('actions');
    st.actions.forEach((name, idx) => {
      const b = document.createElement('button');
      b.className = 'action-btn';
      b.id = 'act-' + name;
      b.innerHTML = `<span class="kbd">${idx + 1}</span>${name}`;
      b.oncontextmenu = (e) => e.preventDefault();
      b.onpointerdown = (e) => {
        e.preventDefault();
        if (b.setPointerCapture) { try { b.setPointerCapture(e.pointerId); } catch (_) {} }
        post('/api/action', { name });
      };
      b.onpointerup = (e) => { e.preventDefault(); post('/api/action', { name: null }); };
      b.onpointercancel = () => { post('/api/action', { name: null }); };
      actDiv.appendChild(b);
    });
    const slDiv = document.getElementById('sliders');
    st.actuators.forEach((a, i) => {
      const row = document.createElement('div');
      row.className = 'slider-row';
      row.innerHTML = `<div class="slider-label"><span>${a.joint}</span><span class="mono" id="val-${i}">0.000 rad</span></div>`
        + `<input id="sl-${i}" type="range" min="${a.ctrl_low}" max="${a.ctrl_high}" step="0.01" value="${st.targets[i]}" />`;
      slDiv.appendChild(row);
      row.querySelector('input').oninput = (e) => post('/api/targets', { index: i, value: parseFloat(e.target.value) });
    });
    syncImuForm();
  }

  document.getElementById('auto-idle').checked = !!st.auto_idle;
  const modePill = document.getElementById('mode-pill');
  if (st.estopped) {
    modePill.textContent = 'E-STOP'; modePill.className = 'pill estop';
  } else if (st.active_action) {
    modePill.textContent = `POLICY · ${st.active_action}`; modePill.className = 'pill policy';
  } else if (st.idle_returning) {
    modePill.textContent = 'IDLE…'; modePill.className = 'pill live';
  } else {
    modePill.textContent = st.mode === 'sim' ? 'SIM · IDLE' : 'HW · IDLE'; modePill.className = 'pill live';
  }

  st.actions.forEach((name) => {
    const b = document.getElementById('act-' + name);
    if (b) b.classList.toggle('active', st.active_action === name);
  });
  st.targets.forEach((v, i) => {
    const el = document.getElementById('val-' + i);
    const sl = document.getElementById('sl-' + i);
    if (el) el.textContent = `${v >= 0 ? '+' : ''}${v.toFixed(3)} rad (${(v * 57.2958).toFixed(0)}°)`;
    if (sl && document.activeElement !== sl) sl.value = v;
  });

  const imu = st.imu || {};
  const imuPill = document.getElementById('imu-pill');
  imuPill.textContent = `IMU: ${imu.source || 'mock'} (${imu.connected ? 'ok' : 'wait'})`;
  imuPill.className = imu.connected ? 'pill live' : 'pill';
  const g = st.active_gravity_local || [0, 0, -1];
  const w = st.active_ang_vel_local || [0, 0, 0];
  document.getElementById('imu-up').textContent = Number(st.upright).toFixed(3);
  document.getElementById('imu-g').textContent = g.map((x) => Number(x).toFixed(2)).join(', ');
  document.getElementById('imu-w').textContent = w.map((x) => Number(x).toFixed(2)).join(', ');
  document.getElementById('imu-rate').textContent = `${Number(imu.hz || 0).toFixed(1)} Hz (${imu.frames ?? 0})`;
  const lvl = imu.level_offset_rpy_deg || [0, 0, 0];
  const calEl = document.getElementById('imu-cal-info');
  if (calEl) {
    const hasLvl = Math.abs(lvl[0]) > 0.01 || Math.abs(lvl[1]) > 0.01;
    calEl.textContent = hasLvl ? `Level offset: roll ${lvl[0] >= 0 ? '+' : ''}${Number(lvl[0]).toFixed(1)}°, pitch ${lvl[1] >= 0 ? '+' : ''}${Number(lvl[1]).toFixed(1)}°` : '';
  }
  const gx = Math.max(-1, Math.min(1, g[0])) * 36;
  const gy = Math.max(-1, Math.min(1, g[1])) * 36;
  document.getElementById('g-line').setAttribute('x2', gx.toFixed(1));
  document.getElementById('g-line').setAttribute('y2', gy.toFixed(1));
  document.getElementById('g-dot').setAttribute('cx', gx.toFixed(1));
  document.getElementById('g-dot').setAttribute('cy', gy.toFixed(1));
  document.getElementById('g-dot').setAttribute('fill', st.upright > 0.7 ? '#22c55e' : '#ef4444');

  const sv = st.servo || {};
  const svPill = document.getElementById('servo-pill');
  svPill.textContent = sv.connected ? `ST3215: ${sv.online_count}/${sv.enabled_count} online` : 'ST3215: offline';
  svPill.className = sv.connected ? 'pill live' : 'pill';
  const syncSel = document.getElementById('servo-sync-source');
  if (syncSel && sv.sync_source && document.activeElement !== syncSel) {
    syncSel.value = sv.sync_source;
  }
  const chDiv = document.getElementById('servo-channels');
  chDiv.innerHTML = '';
  (sv.channels || []).forEach((ch) => {
    const span = document.createElement('span');
    span.className = 'ch-chip' + (ch.online ? ' on' : '');
    span.textContent = `ID ${ch.servo_id} ${ch.role} (${ch.offset_deg}°)`;
    chDiv.appendChild(span);
  });
}

window.addEventListener('keydown', (e) => {
  if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
  if (e.code === 'Space') { e.preventDefault(); post('/api/estop', {}); return; }
  if (e.key === 'i' || e.key === 'I') { post('/api/idle', {}); return; }
  if (e.key === 'r' || e.key === 'R') { post('/api/reset', {}); return; }
  const idx = parseInt(e.key, 10) - 1;
  if (!e.repeat && idx >= 0 && idx < actionList.length) {
    post('/api/action', { name: actionList[idx] });
  }
});
window.addEventListener('keyup', (e) => {
  if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
  const idx = parseInt(e.key, 10) - 1;
  if (idx >= 0 && idx < actionList.length) {
    post('/api/action', { name: null });
  }
});

setInterval(poll, 100);
poll();
</script>
</body>
</html>
"""


def create_app(runtime: DeploymentRuntime) -> FastAPI:
    app = FastAPI(title="ItWalks Playground")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _HTML_PAGE

    @app.get("/frame.jpg")
    def frame_jpg() -> Response:
        jpeg = runtime.hub.get_latest()
        if jpeg is None:
            jpeg = runtime.publish_frame()
        if jpeg is None:
            raise HTTPException(status_code=404, detail="MuJoCo simulation is disabled.")
        return Response(content=jpeg, media_type="image/jpeg")

    @app.get("/stream.mjpg")
    async def stream_mjpg() -> StreamingResponse:
        async def _gen() -> AsyncIterator[bytes]:
            last_seq = -1
            while True:
                jpeg, last_seq = await asyncio.to_thread(runtime.hub.wait_for_next, last_seq, 0.5)
                if jpeg is None:
                    break
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode("ascii")
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )

        return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/ports")
    def get_ports() -> dict[str, Any]:
        return {"ports": list_serial_ports()}

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        return runtime.get_state()

    @app.post("/api/mode")
    def set_mode(req: ModeRequest) -> dict[str, Any]:
        try:
            return runtime.set_mode(req.mode)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/reset")
    def reset_sim() -> dict[str, Any]:
        return runtime.request_reset()

    @app.post("/api/tip")
    def tip_sim() -> dict[str, Any]:
        return runtime.request_tip_over()

    @app.post("/api/camera")
    def update_camera(req: CameraRequest) -> dict[str, Any]:
        if runtime.sim is not None:
            if req.preset:
                runtime.sim.set_camera_preset(req.preset)
            else:
                runtime.sim.orbit_camera(req.d_azimuth, req.d_elevation, req.d_distance)
        return {"ok": True}

    @app.post("/api/action")
    def set_action(req: ActionRequest) -> dict[str, Any]:
        try:
            with runtime._lock:
                hold = runtime._joint_pos if req.name is None else None
                runtime.engine.set_active_action(req.name, hold_pos=hold)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return runtime.get_state()

    @app.post("/api/targets")
    def set_target(req: TargetRequest) -> dict[str, Any]:
        try:
            with runtime._lock:
                runtime.engine.set_manual_target(req.index, req.value)
        except IndexError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return runtime.get_state()

    @app.post("/api/idle")
    def go_idle() -> dict[str, Any]:
        with runtime._lock:
            runtime.engine.go_to_idle()
        return runtime.get_state()

    @app.post("/api/auto-idle")
    def set_auto_idle(req: AutoIdleRequest) -> dict[str, Any]:
        with runtime._lock:
            runtime.engine.auto_idle = bool(req.enabled)
        return runtime.get_state()

    @app.post("/api/estop")
    def estop() -> dict[str, Any]:
        with runtime._lock:
            runtime.engine.estop()
        if runtime.servo.connected:
            runtime.servo.set_torque(False)
        return runtime.get_state()

    @app.post("/api/imu/connect")
    def imu_connect(req: ImuConnectRequest) -> dict[str, Any]:
        try:
            return runtime.connect_imu(
                source=req.source,
                port=req.port,
                baudrate=req.baudrate,
                mount_rpy_deg=req.mount_rpy_deg,
                udp_port=req.udp_port,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/imu/disconnect")
    def imu_disconnect() -> dict[str, Any]:
        return runtime.disconnect_imu()

    @app.post("/api/imu/calibrate")
    def imu_calibrate() -> dict[str, Any]:
        try:
            return runtime.calibrate_imu_gyro()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/servo/connect")
    def servo_connect(req: ServoConnectRequest) -> dict[str, Any]:
        port = (req.port or "").strip()
        if not port:
            ports = list_serial_ports()
            if not ports:
                raise HTTPException(status_code=400, detail="No serial ports found.")
            port = str(ports[0]["device"])
        try:
            kwargs: dict[str, Any] = {"transport": req.transport}
            if req.baudrate is not None:
                kwargs["baudrate"] = int(req.baudrate)
            runtime.servo.connect(port=port, **kwargs)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return runtime.get_state()

    @app.post("/api/servo/disconnect")
    def servo_disconnect() -> dict[str, Any]:
        runtime.servo.disconnect(disable_torque=True)
        return runtime.get_state()

    @app.post("/api/servo/torque")
    def servo_torque(req: ServoTorqueRequest) -> dict[str, Any]:
        try:
            runtime.servo.set_torque(req.enabled)
            if req.enabled:
                runtime.servo.configure(live_sync=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return runtime.get_state()

    @app.post("/api/servo/sync-source")
    def servo_sync_source(req: ServoSyncSourceRequest) -> dict[str, Any]:
        try:
            runtime.servo.configure(sync_source=req.sync_source)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return runtime.get_state()

    return app


class _ThreadedUvicornServer(uvicorn.Server):
    def install_signal_handlers(self) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="ItWalks standalone real-robot + MuJoCo playground.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--fps", type=int, default=30, help="3D MJPEG render FPS (default: 30).")
    parser.add_argument("--no-sim", action="store_true", help="Run headless without MuJoCo 3D viewport.")
    parser.add_argument("--imu", choices=["mock", "h30", "udp"], default="mock")
    parser.add_argument("--imu-port", default=None, help="USB serial port for --imu h30.")
    parser.add_argument("--imu-baud", type=int, default=DEFAULT_H30_BAUDRATE)
    parser.add_argument("--mount-rpy", default="0,0,0", help="IMU mount rotation 'roll,pitch,yaw' deg.")
    parser.add_argument("--udp-port", type=int, default=9870, help="UDP port for --imu udp.")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser window.")
    args = parser.parse_args()

    runtime = DeploymentRuntime(BUNDLE_ROOT, enable_sim=not args.no_sim)
    if args.imu != "mock":
        runtime.connect_imu(
            source=args.imu,
            port=args.imu_port,
            baudrate=args.imu_baud,
            mount_rpy_deg=args.mount_rpy,
            udp_port=args.udp_port,
        )
        runtime.set_mode("hardware")

    app = create_app(runtime)
    server = _ThreadedUvicornServer(
        uvicorn.Config(app, host=args.host, port=args.port, log_level="warning", access_log=False)
    )
    server_thread = threading.Thread(target=server.run, name="playground-uvicorn", daemon=True)
    server_thread.start()

    url = f"http://{args.host}:{args.port}/"
    print(f"[ItWalks Playground] Serving '{runtime.engine.display_name}' at {url}", flush=True)
    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    # Main thread owns MuJoCo physics & offscreen rendering (macOS-safe without mjpython).
    sim_dt = runtime.engine.control_dt
    render_period = 1.0 / max(1, int(args.fps))
    runtime.publish_frame()
    next_sim = time.perf_counter()
    next_render = next_sim
    try:
        while server_thread.is_alive():
            now = time.perf_counter()
            if now >= next_sim:
                runtime.step_once()
                next_sim = max(next_sim + sim_dt, now)
            if now >= next_render:
                runtime.publish_frame()
                next_render = max(next_render + render_period, now)
            sleep_for = min(next_sim, next_render) - time.perf_counter()
            if sleep_for > 0.001:
                time.sleep(sleep_for)
    except KeyboardInterrupt:
        print("\n[ItWalks Playground] Shutting down...")
    finally:
        server.should_exit = True
        server_thread.join(timeout=1.5)
        runtime.stop()


if __name__ == "__main__":
    main()
