"""Pure-Python serial bridge for the Wheeltec / Yesense H30 IMU (0x59 0x53 protocol).

Reads binary Yesense YIS/H30 frames over USB-TTL / UART with zero ROS dependencies and
outputs ``(gravity_local, ang_vel_local)`` matching ItWalks' ``obs_mode="imu"`` convention
(upright ``gravity_local == [0, 0, -1]``, ``ang_vel_local`` in rad/s).
"""

from __future__ import annotations

import math
import struct
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

H30_FRAME_HEADER = b"\x59\x53"
H30_MIN_FRAME_BYTES = 7
H30_MAX_BUFFER_BYTES = 8192

YS_ID_TEMP = 0x01
YS_ID_ACCEL = 0x10
YS_ID_GYRO = 0x20
YS_ID_EULER = 0x40
YS_ID_QUATERNION = 0x41
YS_ID_SAMPLE_TIMESTAMP = 0x51

YS_TEMP_SCALE = 0.01
YS_DATA_SCALE = 1e-6
DEFAULT_H30_BAUDRATE = 460_800


def compute_yesense_checksum(data: bytes | bytearray | memoryview) -> tuple[int, int]:
    ck1 = 0
    ck2 = 0
    for byte in data:
        ck1 = (ck1 + byte) & 0xFF
        ck2 = (ck2 + ck1) & 0xFF
    return ck1, ck2


def _rpy_deg_to_matrix(rpy_deg: tuple[float, float, float]) -> np.ndarray:
    roll, pitch, yaw = (math.radians(float(a)) for a in rpy_deg)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def quat_wxyz_to_rotmat(quat_wxyz: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat_wxyz)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class H30ImuReading:
    tid: int
    received_time: float
    gravity_local: tuple[float, float, float]
    ang_vel_local: tuple[float, float, float]
    upright: float
    quat_wxyz: tuple[float, float, float, float] | None
    euler_rpy_deg: tuple[float, float, float] | None
    accel_m_s2: tuple[float, float, float] | None
    temp_c: float | None


class YesenseFrameParser:
    def __init__(self) -> None:
        self._buf = bytearray()
        self.frames_parsed = 0
        self.checksum_errors = 0

    def feed(self, data: bytes | bytearray) -> list[dict[str, Any]]:
        if not data:
            return []
        self._buf.extend(data)
        if len(self._buf) > H30_MAX_BUFFER_BYTES:
            del self._buf[: len(self._buf) - H30_MAX_BUFFER_BYTES]
        out: list[dict[str, Any]] = []
        while True:
            idx = self._buf.find(H30_FRAME_HEADER)
            if idx < 0:
                if self._buf and self._buf[-1] == H30_FRAME_HEADER[0]:
                    del self._buf[:-1]
                else:
                    self._buf.clear()
                break
            if idx > 0:
                del self._buf[:idx]
            if len(self._buf) < H30_MIN_FRAME_BYTES:
                break
            plen = self._buf[4]
            flen = H30_MIN_FRAME_BYTES + plen
            if len(self._buf) < flen:
                break
            ck1, ck2 = compute_yesense_checksum(memoryview(self._buf)[2 : 5 + plen])
            if ck1 != self._buf[5 + plen] or ck2 != self._buf[6 + plen]:
                self.checksum_errors += 1
                del self._buf[:1]
                continue
            tid = struct.unpack_from("<H", self._buf, 2)[0]
            payload = bytes(self._buf[5 : 5 + plen])
            del self._buf[:flen]
            self.frames_parsed += 1
            out.append(self._decode(tid, payload))
        return out

    @staticmethod
    def _decode(tid: int, payload: bytes) -> dict[str, Any]:
        fields: dict[str, Any] = {"tid": tid}
        pos = 0
        n = len(payload)
        while pos + 2 <= n:
            did, dlen = payload[pos], payload[pos + 1]
            end = pos + 2 + dlen
            if end > n:
                break
            chunk = payload[pos + 2 : end]
            if did == YS_ID_TEMP and dlen == 2:
                fields["temp_c"] = struct.unpack("<h", chunk)[0] * YS_TEMP_SCALE
            elif did == YS_ID_ACCEL and dlen == 12:
                fields["accel"] = tuple(v * YS_DATA_SCALE for v in struct.unpack("<iii", chunk))
            elif did == YS_ID_GYRO and dlen == 12:
                fields["gyro_rad"] = tuple(math.radians(v * YS_DATA_SCALE) for v in struct.unpack("<iii", chunk))
            elif did == YS_ID_EULER and dlen == 12:
                p, r, y = (v * YS_DATA_SCALE for v in struct.unpack("<iii", chunk))
                fields["euler_rpy"] = (r, p, y)
            elif did == YS_ID_QUATERNION and dlen == 16:
                fields["quat"] = tuple(v * YS_DATA_SCALE for v in struct.unpack("<iiii", chunk))
            pos = end
        return fields


def _level_rotation_from_gravity(g_vec: np.ndarray) -> np.ndarray:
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


class H30ImuBridge:
    """Thread-safe Yesense H30 serial reader implementing ``ImuSource``."""

    def __init__(
        self,
        *,
        mount_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        serial_factory: Callable[[str, int, float], Any] | None = None,
    ) -> None:
        self._mount_rpy_deg = tuple(float(v) for v in mount_rpy_deg)
        self._mount_rot = _rpy_deg_to_matrix(self._mount_rpy_deg)
        self._level_rot = np.eye(3, dtype=np.float64)
        self._level_offset_rpy_deg = (0.0, 0.0, 0.0)
        self._serial_factory = serial_factory
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ser: Any = None
        self._parser = YesenseFrameParser()
        self._connected = False
        self._port: str | None = None
        self._baudrate = DEFAULT_H30_BAUDRATE
        self._gyro_bias = np.zeros(3, dtype=np.float64)
        self._last_raw_gyro = np.zeros(3, dtype=np.float64)
        self._last_mounted_g = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._g = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._w = np.zeros(3, dtype=np.float64)
        self._latest: H30ImuReading | None = None
        self._last_error: str | None = None
        self._hz = 0.0
        self._win_start = 0.0
        self._win_frames = 0

    def connect(self, port: str, baudrate: int = DEFAULT_H30_BAUDRATE) -> dict[str, Any]:
        self.disconnect()
        if self._serial_factory is not None:
            ser = self._serial_factory(port, int(baudrate), 0.005)
        else:
            import serial

            ser = serial.Serial(port=port, baudrate=int(baudrate), timeout=0.005)
        reset_fn = getattr(ser, "reset_input_buffer", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except OSError:
                pass
        with self._lock:
            self._ser = ser
            self._port = port
            self._baudrate = int(baudrate)
            self._connected = True
            self._last_error = None
            self._parser = YesenseFrameParser()
            self._win_start = time.monotonic()
            self._win_frames = 0
            self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="h30-imu-rx", daemon=True)
        self._thread.start()
        return self.get_status()

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        with self._lock:
            ser = self._ser
            self._ser = None
            self._connected = False
        if ser is not None:
            try:
                ser.close()
            except OSError:
                pass

    def _loop(self) -> None:
        g_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        while not self._stop.is_set():
            ser = self._ser
            if ser is None:
                break
            try:
                waiting = int(getattr(ser, "in_waiting", 0) or 0)
                raw = ser.read(max(1, min(waiting, 4096)))
            except OSError as exc:
                with self._lock:
                    self._last_error = str(exc)
                    self._connected = False
                break
            if not raw:
                continue
            frames = self._parser.feed(raw)
            if not frames:
                continue
            f = frames[-1]
            if "quat" in f:
                g_sensor = quat_wxyz_to_rotmat(f["quat"]).T @ g_world
            elif "euler_rpy" in f:
                g_sensor = _rpy_deg_to_matrix(f["euler_rpy"]).T @ g_world
            elif "accel" in f:
                a = np.asarray(f["accel"], dtype=np.float64)
                nrm = float(np.linalg.norm(a))
                g_sensor = (-a / nrm) if nrm > 1e-6 else g_world
            else:
                g_sensor = g_world
            g_mounted = self._mount_rot @ g_sensor
            g_mounted = g_mounted / max(1e-12, float(np.linalg.norm(g_mounted)))
            w_raw = np.asarray(f.get("gyro_rad", (0.0, 0.0, 0.0)), dtype=np.float64)
            now = time.monotonic()
            with self._lock:
                self._last_mounted_g = g_mounted.copy()
                self._last_raw_gyro = w_raw.copy()
                g_loc = self._level_rot @ g_mounted
                g_loc = g_loc / max(1e-12, float(np.linalg.norm(g_loc)))
                w_loc = self._level_rot @ (self._mount_rot @ (w_raw - self._gyro_bias))
                self._g = g_loc
                self._w = w_loc
                self._win_frames += len(frames)
                elapsed = now - self._win_start
                if elapsed >= 0.5:
                    self._hz = self._win_frames / elapsed
                    self._win_start = now
                    self._win_frames = 0
                self._latest = H30ImuReading(
                    tid=int(f["tid"]),
                    received_time=time.time(),
                    gravity_local=(float(g_loc[0]), float(g_loc[1]), float(g_loc[2])),
                    ang_vel_local=(float(w_loc[0]), float(w_loc[1]), float(w_loc[2])),
                    upright=float(-g_loc[2]),
                    quat_wxyz=f.get("quat"),
                    euler_rpy_deg=f.get("euler_rpy"),
                    accel_m_s2=f.get("accel"),
                    temp_c=f.get("temp_c"),
                )

    def calibrate_level_and_gyro(self, *, samples: int = 50, timeout: float = 3.0) -> dict[str, Any]:
        """Average resting gravity + gyro while upright & still, and remove static mount tilt.

        Computes the shortest-arc SO(3) rotation aligning the measured resting gravity to
        ``[0, 0, -1]`` while preserving yaw and true dynamic/tip-over tilt.
        """
        deadline = time.monotonic() + max(0.2, float(timeout))
        g_samples: list[np.ndarray] = []
        w_samples: list[np.ndarray] = []
        last_frames = -1
        while len(g_samples) < samples and time.monotonic() < deadline:
            with self._lock:
                if not self._connected:
                    raise RuntimeError("H30 IMU is not connected.")
                cur = self._parser.frames_parsed
                if cur != last_frames and cur > 0:
                    last_frames = cur
                    g_samples.append(self._last_mounted_g.copy())
                    w_samples.append(self._last_raw_gyro.copy())
            time.sleep(0.01)
        if not g_samples:
            raise TimeoutError("No H30 IMU frames received during calibration.")
        mean_g = np.mean(np.stack(g_samples, axis=0), axis=0)
        mean_g = mean_g / max(1e-12, float(np.linalg.norm(mean_g)))
        level_rot = _level_rotation_from_gravity(mean_g)
        roll_deg = math.degrees(math.atan2(-float(mean_g[1]), -float(mean_g[2])))
        pitch_deg = math.degrees(math.atan2(float(mean_g[0]), math.hypot(float(mean_g[1]), float(mean_g[2]))))
        bias = np.mean(np.stack(w_samples, axis=0), axis=0)
        with self._lock:
            self._level_rot = level_rot
            self._gyro_bias = bias
            self._level_offset_rpy_deg = (round(roll_deg, 2), round(pitch_deg, 2), 0.0)
            g_loc = self._level_rot @ self._last_mounted_g
            self._g = g_loc / max(1e-12, float(np.linalg.norm(g_loc)))
            self._w = self._level_rot @ (self._mount_rot @ (self._last_raw_gyro - self._gyro_bias))
        return {
            "gyro_bias_rad_s": [round(float(v), 6) for v in bias],
            "level_offset_rpy_deg": list(self._level_offset_rpy_deg),
        }

    def calibrate_gyro_bias(self, *, samples: int = 50, timeout: float = 3.0) -> list[float]:
        """Average incoming raw gyro readings while still and apply static bias."""
        deadline = time.monotonic() + max(0.2, float(timeout))
        collected: list[np.ndarray] = []
        last_frames = -1
        while len(collected) < samples and time.monotonic() < deadline:
            with self._lock:
                if not self._connected:
                    raise RuntimeError("H30 IMU is not connected.")
                cur = self._parser.frames_parsed
                if cur != last_frames and cur > 0:
                    last_frames = cur
                    collected.append(self._last_raw_gyro.copy())
            time.sleep(0.01)
        if not collected:
            raise TimeoutError("No H30 IMU frames received during gyro calibration.")
        bias = np.mean(np.stack(collected, axis=0), axis=0)
        with self._lock:
            self._gyro_bias = bias
        return [round(float(v), 6) for v in bias]

    def get_imu_observation(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            return self._g.copy(), self._w.copy()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "source": "h30",
                "connected": self._connected,
                "port": self._port,
                "baudrate": self._baudrate,
                "mount_rpy_deg": list(self._mount_rpy_deg),
                "level_offset_rpy_deg": list(self._level_offset_rpy_deg),
                "hz": round(self._hz, 1),
                "frames": self._parser.frames_parsed,
                "checksum_errors": self._parser.checksum_errors,
                "upright": round(float(-self._g[2]), 4),
                "gravity_local": [round(float(v), 5) for v in self._g],
                "ang_vel_local": [round(float(v), 5) for v in self._w],
                "temp_c": round(self._latest.temp_c, 2) if (self._latest and self._latest.temp_c is not None) else None,
                "last_error": self._last_error,
            }

    def close(self) -> None:
        self.disconnect()
