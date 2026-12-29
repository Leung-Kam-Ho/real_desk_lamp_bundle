"""Standalone MuJoCo 3D physics + offscreen JPEG renderer for exported ItWalks bundles.

Loads ``model/model.urdf`` (or ``model.xml``) using ``manifest.json`` with zero
``itwalks`` or ``torch`` dependencies. Runs MuJoCo physics and offscreen rendering on a
single owner thread so it works cleanly on macOS (without mjpython), Linux, and Windows.
"""

from __future__ import annotations

import io
import math
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image

ARENA_XML = """
<mujoco model="bundle_arena">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <headlight diffuse="0.55 0.58 0.65" ambient="0.32 0.35 0.42" specular="0.15 0.15 0.18"/>
    <rgba haze="0.10 0.18 0.32 1"/>
    <global offwidth="1920" offheight="1080"/>
    <map znear="0.02" zfar="120"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient"
             rgb1="0.30 0.48 0.72" rgb2="0.05 0.10 0.20"
             width="512" height="3072"/>
    <texture type="2d" name="floor_tex" builtin="checker" mark="edge"
             rgb1="0.16 0.30 0.48" rgb2="0.23 0.40 0.62"
             markrgb="0.30 0.48 0.70" width="512" height="512"/>
    <material name="floor_mat" texture="floor_tex" texuniform="true"
              texrepeat="2 2" reflectance="0.12" specular="0.15" shininess="0.25"/>
    <material name="start_dot_mat" rgba="0.96 0.44 0.12 1" specular="0.2" shininess="0.3"/>
  </asset>
  <worldbody>
    <light name="sun" pos="4 -6 10" dir="-0.3 0.4 -1" directional="true"
           diffuse="0.85 0.88 0.92" specular="0.25 0.25 0.28" castshadow="true"/>
    <light name="fill" pos="-5 5 6" dir="0.4 -0.4 -0.8" directional="true"
           diffuse="0.30 0.35 0.45" specular="0.05 0.05 0.05" castshadow="false"/>
    <geom name="floor" type="plane" pos="0 0 0" size="0 0 0.05"
          material="floor_mat" friction="0.95 0.02 0.002" contype="1" conaffinity="0"/>
    <geom name="start_dot" type="cylinder" pos="0 0 0.0015" size="0.08 0.0015"
          material="start_dot_mat" contype="0" conaffinity="0"/>
  </worldbody>
</mujoco>
"""


def _prepare_urdf_xml(urdf_text: str) -> str:
    root = ET.fromstring(urdf_text)
    if root.find("mujoco") is None:
        mj_el = ET.Element("mujoco")
        ET.SubElement(
            mj_el,
            "compiler",
            {
                "balanceinertia": "true",
                "discardvisual": "false",
                "fusestatic": "false",
                "strippath": "false",
            },
        )
        root.insert(0, mj_el)
    mat_colors: dict[str, str] = {}
    for mat in root.findall("material"):
        mname = mat.attrib.get("name")
        col = mat.find("color")
        if mname and col is not None and "rgba" in col.attrib:
            mat_colors[mname] = col.attrib["rgba"]
    for link in root.findall("link"):
        for vis in link.findall("visual"):
            mat = vis.find("material")
            if mat is not None and mat.find("color") is None:
                mname = mat.attrib.get("name")
                if mname and mname in mat_colors:
                    ET.SubElement(mat, "color", {"rgba": mat_colors[mname]})
    return ET.tostring(root, encoding="unicode")


class FrameHub:
    """Thread-safe latest-JPEG broadcaster for MJPEG HTTP streaming."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: bytes | None = None
        self._seq: int = 0
        self._closed: bool = False

    def publish(self, jpeg: bytes) -> None:
        with self._cond:
            self._frame = jpeg
            self._seq += 1
            self._cond.notify_all()

    def get_latest(self) -> bytes | None:
        with self._cond:
            return self._frame

    def wait_for_next(self, last_seq: int, timeout: float = 0.5) -> tuple[bytes | None, int]:
        with self._cond:
            if not self._closed and self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._frame, self._seq

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class BundleSimViewer:
    """Standalone MuJoCo physics & offscreen renderer configured from ``manifest.json``."""

    def __init__(
        self,
        bundle_root: Path,
        manifest: dict[str, Any],
        *,
        width: int = 960,
        height: int = 540,
    ) -> None:
        self.root = Path(bundle_root).resolve()
        self.manifest = manifest
        self.width = int(width)
        self.height = int(height)
        self.frame_skip = max(1, int(manifest.get("frame_skip", 5)))

        model_path = self.root / str(manifest.get("model_file", "model/model.urdf"))
        fmt = str(manifest.get("format", "urdf")).lower()
        raw_text = model_path.read_text(encoding="utf-8")
        prepared = _prepare_urdf_xml(raw_text) if fmt == "urdf" else raw_text

        obj_spec = mujoco.MjSpec.from_string(prepared)
        obj_spec.meshdir = str(model_path.parent / obj_spec.meshdir) if obj_spec.meshdir else str(model_path.parent)

        joint_damping = float(manifest.get("joint_damping", 0.0))
        joint_armature = float(manifest.get("joint_armature", 0.0))
        for j in obj_spec.joints:
            if j.type == mujoco.mjtJoint.mjJNT_FREE:
                continue
            if joint_damping > 0.0:
                d_arr = np.asarray(j.damping)
                if d_arr.ndim == 0:
                    j.damping = max(float(d_arr), joint_damping)
                else:
                    j.damping[0] = max(float(d_arr[0]), joint_damping)
            if joint_armature > 0.0:
                a_arr = np.asarray(j.armature)
                if a_arr.ndim == 0:
                    j.armature = max(float(a_arr), joint_armature)
                else:
                    j.armature[:] = np.maximum(a_arr, joint_armature)

        friction = manifest.get("friction", [0.95, 0.02, 0.002])
        self_collision = bool(manifest.get("self_collision", False))
        for g in obj_spec.geoms:
            g.friction[:] = friction
            if not self_collision and not (g.contype == 0 and g.conaffinity == 0):
                g.contype = 0
                g.conaffinity = 1
        if fmt == "urdf":
            for body in obj_spec.bodies:
                has_vis = any(g.contype == 0 and g.conaffinity == 0 for g in body.geoms)
                if has_vis:
                    for g in body.geoms:
                        if g.contype != 0 or g.conaffinity != 0:
                            g.group = 3

        existing_acts = {a.target for a in obj_spec.actuators}
        for act_cfg in manifest.get("actuators", []):
            jname = str(act_cfg["joint"])
            if jname in existing_acts:
                continue
            act = obj_spec.add_actuator()
            act.name = f"act_{jname}"
            act.target = jname
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            fr = act_cfg.get("forcerange", [-5.0, 5.0])
            act.forcelimited = True
            act.forcerange[:] = [float(fr[0]), float(fr[1])]
            act.ctrllimited = True
            act.ctrlrange[:] = [float(act_cfg["ctrl_low"]), float(act_cfg["ctrl_high"])]
            kp = float(act_cfg.get("kp", 10.0))
            kv = float(act_cfg.get("kv", 0.2))
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp
            act.biasprm[0] = 0.0
            act.biasprm[1] = -kp
            act.biasprm[2] = -kv

        arena = mujoco.MjSpec.from_string(ARENA_XML)
        prefix = "obj_"
        root_body = arena.worldbody.add_body()
        root_body.name = f"{prefix}root_body"
        root_body.pos[:] = [0.0, 0.0, float(manifest.get("spawn_z", 0.05))]
        yaw_deg = float(manifest.get("spawn_yaw", 0.0))
        if yaw_deg != 0.0:
            hy = 0.5 * math.radians(yaw_deg)
            root_body.quat[:] = [math.cos(hy), 0.0, 0.0, math.sin(hy)]
        free_jnt = root_body.add_freejoint()
        free_jnt.name = f"{prefix}root_free"
        frame = root_body.add_frame()
        frame.name = f"{prefix}mount"
        frame.attach_body(obj_spec.worldbody, prefix, "")

        self.model = arena.compile()
        self.data = mujoco.MjData(self.model)

        self.root_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}root_body"))
        imu_name = manifest.get("imu_body")
        if imu_name:
            imu_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}{imu_name}"))
            self.imu_body_id = imu_id if imu_id >= 0 else self.root_body_id
        else:
            self.imu_body_id = self.root_body_id

        self.joint_qpos_adrs: list[int] = []
        self.joint_qvel_adrs: list[int] = []
        for act_cfg in manifest.get("actuators", []):
            jid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{act_cfg['joint']}"))
            self.joint_qpos_adrs.append(int(self.model.jnt_qposadr[jid]))
            self.joint_qvel_adrs.append(int(self.model.jnt_dofadr[jid]))

        self.actuator_ids = np.arange(self.model.nu, dtype=np.int32)
        self.start_x = 0.0

        self._cam_lock = threading.Lock()
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.cam)
        self._default_dist = max(0.6, float(manifest.get("camera_distance", 1.5)))
        self.set_camera_preset("3/4")

        self._renderer: mujoco.Renderer | None = None
        self.reset()

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        return self._renderer

    def set_camera_preset(self, preset: str) -> None:
        presets = {
            "3/4": (132.0, -22.0, self._default_dist),
            "front": (180.0, -14.0, self._default_dist),
            "side": (90.0, -14.0, self._default_dist),
            "back": (0.0, -18.0, self._default_dist),
            "top": (90.0, -82.0, self._default_dist * 1.15),
        }
        az, el, dist = presets.get(preset, presets["3/4"])
        with self._cam_lock:
            self.cam.azimuth = az
            self.cam.elevation = el
            self.cam.distance = dist

    def orbit_camera(self, d_azimuth: float = 0.0, d_elevation: float = 0.0, d_distance: float = 0.0) -> None:
        with self._cam_lock:
            self.cam.azimuth = (self.cam.azimuth + float(d_azimuth)) % 360.0
            self.cam.elevation = float(np.clip(self.cam.elevation + float(d_elevation), -89.0, 45.0))
            self.cam.distance = float(np.clip(self.cam.distance + float(d_distance), 0.25, 12.0))

    def reset(self, pose_rad: np.ndarray | None = None) -> None:
        mujoco.mj_resetData(self.model, self.data)
        if pose_rad is not None:
            for idx, qadr in enumerate(self.joint_qpos_adrs):
                if idx < len(pose_rad):
                    self.data.qpos[qadr] = float(pose_rad[idx])
                    if idx < self.model.nu:
                        self.data.ctrl[idx] = float(pose_rad[idx])
        mujoco.mj_forward(self.model, self.data)
        self.start_x = float(self.data.subtree_com[self.root_body_id, 0])

    def tip_over(self) -> None:
        """Tip the robot onto its back so self-righting actions like ``get_up`` can be tested."""
        mujoco.mj_resetData(self.model, self.data)
        pitch = math.radians(-95.0)
        self.data.qpos[2] = 0.20
        self.data.qpos[3:7] = [math.cos(pitch / 2.0), 0.0, math.sin(pitch / 2.0), 0.0]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(30):
            mujoco.mj_step(self.model, self.data)

    def read_sim_sensors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_comVel(self.model, self.data)

        j_pos = np.array([float(self.data.qpos[a]) for a in self.joint_qpos_adrs], dtype=np.float64)
        j_vel = np.array([float(self.data.qvel[a]) for a in self.joint_qvel_adrs], dtype=np.float64)

        rot_imu = self.data.xmat[self.imu_body_id].reshape(3, 3)
        g_local = rot_imu.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        vel_w = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.imu_body_id, vel_w, 0
        )
        w_local = rot_imu.T @ vel_w[:3]
        upright = float(-g_local[2])
        dist_x = float(self.data.subtree_com[self.root_body_id, 0]) - self.start_x
        return j_pos, j_vel, g_local, w_local, upright, dist_x

    def step_physics(self, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        for idx in range(min(len(targets), self.model.nu)):
            self.data.ctrl[idx] = float(targets[idx])
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        return self.read_sim_sensors()

    def mirror_kinematics(self, targets: np.ndarray, gravity_local: np.ndarray) -> None:
        """Mirror real hardware targets + IMU tilt in 3D without running floor physics."""
        for idx, qadr in enumerate(self.joint_qpos_adrs):
            if idx < len(targets):
                self.data.qpos[qadr] = float(targets[idx])
        # Align body tilt with measured gravity_local (yaw=0) so real tilting shows in 3D.
        g = np.asarray(gravity_local, dtype=np.float64)
        g_norm = float(np.linalg.norm(g))
        tilt_sin = 0.0
        if g_norm > 1e-6:
            gx, gy, gz = g / g_norm
            roll = math.atan2(-gy, -gz)
            pitch = math.atan2(gx, math.sqrt(gy * gy + gz * gz))
            cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
            cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
            self.data.qpos[3:7] = [cr * cp, sr * cp, cr * sp, -sr * sp]
            tilt_sin = math.hypot(gx, gy)
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        # Lift base slightly as tilt approaches 90 deg so the tilted body stays visible above the floor.
        self.data.qpos[2] = float(self.manifest.get("spawn_z", 0.05)) + 0.08 * tilt_sin
        mujoco.mj_forward(self.model, self.data)

    def joint_inertia_diag(self) -> np.ndarray:
        """Return effective joint inertia diagonal at the current pose."""
        full_m = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)
        mujoco.mj_fullM(self.model, self.data, full_m)
        return np.array([max(float(full_m[d, d]), 1e-4) for d in self.joint_qvel_adrs], dtype=np.float64)

    def render_jpeg(self, quality: int = 80) -> bytes:
        renderer = self._ensure_renderer()
        com = self.data.subtree_com[self.root_body_id]
        with self._cam_lock:
            self.cam.lookat[:] = [float(com[0]), float(com[1]), max(0.08, float(com[2]))]
            renderer.update_scene(self.data, camera=self.cam)
        rgb = renderer.render()
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
