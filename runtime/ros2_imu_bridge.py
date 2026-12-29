#!/usr/bin/env python3
"""Optional ROS 2 -> UDP IMU forwarder for ItWalks exported bundles.

Run this in your ROS 2 sourced shell (outside the uv venv) to stream any
``sensor_msgs/msg/Imu`` topic (e.g. your Wheeltec H30 ROS 2 driver's ``/imu/data``)
to ``app.py --imu udp --udp-port 9870`` with sub-millisecond localhost latency:

    source /opt/ros/humble/setup.bash
    python3 runtime/ros2_imu_bridge.py --topic /imu/data --udp-port 9870
"""

from __future__ import annotations

import argparse
import json
import math
import socket

import numpy as np


def _quat_xyzw_to_rotmat(x: float, y: float, z: float, w: float) -> np.ndarray:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Forward ROS 2 sensor_msgs/Imu to UDP JSON.")
    parser.add_argument("--topic", default="/imu/data", help="ROS 2 IMU topic name.")
    parser.add_argument("--udp-host", default="127.0.0.1", help="Destination UDP host.")
    parser.add_argument("--udp-port", type=int, default=9870, help="Destination UDP port.")
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest = (args.udp_host, args.udp_port)
    g_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    class ImuUdpForwarder(Node):
        def __init__(self) -> None:
            super().__init__("itwalks_imu_udp_forwarder")
            self.create_subscription(Imu, args.topic, self._cb, qos_profile_sensor_data)
            self.get_logger().info(f"Forwarding {args.topic} -> udp://{args.udp_host}:{args.udp_port}")

        def _cb(self, msg: Imu) -> None:
            q = msg.orientation
            rot = _quat_xyzw_to_rotmat(q.x, q.y, q.z, q.w)
            g_local = rot.T @ g_world
            w = msg.angular_velocity
            payload = json.dumps(
                {
                    "gravity_local": [float(g_local[0]), float(g_local[1]), float(g_local[2])],
                    "ang_vel_local": [float(w.x), float(w.y), float(w.z)],
                }
            ).encode("utf-8")
            sock.sendto(payload, dest)

    rclpy.init()
    node = ImuUdpForwarder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        sock.close()


if __name__ == "__main__":
    main()
