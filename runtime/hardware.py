"""Pluggable IMU and servo hardware interfaces (Mock, UDP/ROS2, H30 serial, ST3215)."""

from __future__ import annotations

import json
import math
import socket
import threading
import time
from typing import Any, Protocol

import numpy as np


def level_rotation_from_gravity(g_vec: np.ndarray) -> np.ndarray:
    """Return shortest-arc SO(3) rotation mapping resting ``g_vec`` to ``[0, 0, -1]``."""
    u = np.asarray(g_vec, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(u))
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float64)
    u = u / norm
    v = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    c = float(np.dot(u, v))
    if s < 1e-9:
        if c >= 0.0:
            return np.eye(3, dtype=np.float64)
        return np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    kx, ky, kz = axis
    k_mat = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + k_mat + (k_mat @ k_mat) * ((1.0 - c) / (s * s))


class ImuSource(Protocol):
    """Minimal IMU interface matching ItWalks obs_mode='imu'."""

    def get_imu_observation(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(gravity_local (3,), ang_vel_local (3,))`` in the mounted imu_body frame."""
        ...

    def get_status(self) -> dict[str, Any]:
        """Return a JSON-serializable telemetry/connection snapshot."""
        ...

    def close(self) -> None:
        ...


class MockImuSource:
    """Static upright IMU stub for dry-run testing without hardware."""

    def __init__(self) -> None:
        self._g = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._w = np.zeros(3, dtype=np.float64)

    def get_imu_observation(self) -> tuple[np.ndarray, np.ndarray]:
        return self._g.copy(), self._w.copy()

    def get_status(self) -> dict[str, Any]:
        return {
            "source": "mock",
            "connected": True,
            "upright": float(-self._g[2]),
            "gravity_local": self._g.tolist(),
            "ang_vel_local": self._w.tolist(),
            "hz": 0.0,
            "last_error": None,
        }

    def close(self) -> None:
        pass


class UdpImuSource:
    """Receives JSON IMU packets ``{gravity_local, ang_vel_local}`` over localhost UDP.

    Works seamlessly with ``runtime/ros2_imu_bridge.py`` or a Wi-Fi ESP32 IMU streamer
    without pulling ROS 2 into your Python virtualenv.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9870) -> None:
        self._host = host
        self._port = int(port)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._g = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._w = np.zeros(3, dtype=np.float64)
        self._last_raw_g = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._last_raw_w = np.zeros(3, dtype=np.float64)
        self._level_rot = np.eye(3, dtype=np.float64)
        self._gyro_bias = np.zeros(3, dtype=np.float64)
        self._level_offset_rpy_deg = (0.0, 0.0, 0.0)
        self._frames = 0
        self._hz = 0.0
        self._win_start = time.monotonic()
        self._win_frames = 0
        self._last_rx = 0.0
        self._last_error: str | None = None

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self._host, self._port))
        self._sock.settimeout(0.1)
        self._thread = threading.Thread(target=self._loop, name="udp-imu-rx", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                data, _addr = self._sock.recvfrom(4096)
            except TimeoutError:
                continue
            except OSError as exc:
                if not self._stop.is_set():
                    with self._lock:
                        self._last_error = str(exc)
                break
            try:
                msg = json.loads(data.decode("utf-8"))
                g = np.asarray(msg["gravity_local"], dtype=np.float64).reshape(3)
                w = np.asarray(msg["ang_vel_local"], dtype=np.float64).reshape(3)
                g_norm = float(np.linalg.norm(g))
                if g_norm > 1e-6:
                    g = g / g_norm
            except (ValueError, KeyError, TypeError) as exc:
                with self._lock:
                    self._last_error = f"Malformed UDP IMU packet: {exc}"
                continue

            now = time.monotonic()
            with self._lock:
                self._last_raw_g = g.copy()
                self._last_raw_w = w.copy()
                g_loc = self._level_rot @ g
                g_loc = g_loc / max(1e-12, float(np.linalg.norm(g_loc)))
                self._g = g_loc
                self._w = self._level_rot @ (w - self._gyro_bias)
                self._frames += 1
                self._last_rx = time.time()
                self._win_frames += 1
                elapsed = now - self._win_start
                if elapsed >= 0.5:
                    self._hz = self._win_frames / elapsed
                    self._win_start = now
                    self._win_frames = 0
                self._last_error = None

    def calibrate_level_and_gyro(self, *, samples: int = 50, timeout: float = 3.0) -> dict[str, Any]:
        """Average resting UDP gravity + gyro and align resting gravity to ``[0, 0, -1]``."""
        deadline = time.monotonic() + max(0.2, float(timeout))
        g_samples: list[np.ndarray] = []
        w_samples: list[np.ndarray] = []
        last_frames = -1
        while len(g_samples) < samples and time.monotonic() < deadline:
            with self._lock:
                cur = self._frames
                if cur != last_frames and cur > 0:
                    last_frames = cur
                    g_samples.append(self._last_raw_g.copy())
                    w_samples.append(self._last_raw_w.copy())
            time.sleep(0.01)
        if not g_samples:
            raise TimeoutError("No UDP IMU frames received during calibration.")
        mean_g = np.mean(np.stack(g_samples, axis=0), axis=0)
        mean_g = mean_g / max(1e-12, float(np.linalg.norm(mean_g)))
        level_rot = level_rotation_from_gravity(mean_g)
        roll_deg = math.degrees(math.atan2(-float(mean_g[1]), -float(mean_g[2])))
        pitch_deg = math.degrees(math.atan2(float(mean_g[0]), math.hypot(float(mean_g[1]), float(mean_g[2]))))
        bias = np.mean(np.stack(w_samples, axis=0), axis=0)
        with self._lock:
            self._level_rot = level_rot
            self._gyro_bias = bias
            self._level_offset_rpy_deg = (round(roll_deg, 2), round(pitch_deg, 2), 0.0)
            g_loc = self._level_rot @ self._last_raw_g
            self._g = g_loc / max(1e-12, float(np.linalg.norm(g_loc)))
            self._w = self._level_rot @ (self._last_raw_w - self._gyro_bias)
        return {
            "gyro_bias_rad_s": [round(float(v), 6) for v in bias],
            "level_offset_rpy_deg": list(self._level_offset_rpy_deg),
        }

    def get_imu_observation(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            return self._g.copy(), self._w.copy()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "source": "udp",
                "connected": self._frames > 0,
                "listen": f"{self._host}:{self._port}",
                "frames": self._frames,
                "hz": round(self._hz, 1),
                "upright": round(float(-self._g[2]), 4),
                "gravity_local": [round(float(v), 5) for v in self._g],
                "ang_vel_local": [round(float(v), 5) for v in self._w],
                "level_offset_rpy_deg": list(self._level_offset_rpy_deg),
                "last_rx": self._last_rx,
                "last_error": self._last_error,
            }

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
