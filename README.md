# Real CAD desk lamp (ST3215-HS) standalone deployment bundle

This repository is a standalone deployment bundle exported from [ItWalks](https://github.com/Leung-Kam-Ho/ItWalks) (`objects/real_desk_lamp/`) for `real_desk_lamp`. It has no `itwalks` or `torch` runtime dependencies. Use it as your own firmware, ROS 2, and real-hardware controller repository (training, reward shaping, URDF auditing, and re-export live upstream in [`Leung-Kam-Ho/ItWalks`](https://github.com/Leung-Kam-Ho/ItWalks)).

![Real hardware head nod and two consecutive airborne forward hops of the 671.1 g CAD desk lamp](assets/real_desk_lamp_real_hop.gif)

*Real-hardware sim-to-real transfer: the 3D-printed Pixar desk lamp (`3×` Feetech ST3215-HS 12 V servos + `16 g` 4 mm anti-slip pad + `12.7 g`/`11.7 g` CF tubes + H30 IMU + 3S LiPo/ESP32-S3; video recorded on the `671.1 g` pre-ballast build) performing a head nod followed by two consecutive airborne forward hops driven live from this bundle's 50 Hz playground.*

## Exported actions (50 Hz, `721.1 g` build with `50 g` front ballast)

The bundled `model/model.urdf` and all four checkpoints below are trained for the **`721.1 g`** hardware configuration (`+50.0 g` front ballast bar mounted at `x = +62 mm` inside the front base bowl opposite the rear 3S LiPo battery, raising base mass to `61.2%` and cutting `hop_back` peak torque by `29%` to `1.11 N·m`).

| Action | Obs mode | Phase clock (Hz) | FP32 size | Files |
|---|---|---|---:|---|
| `default` | `imu` | `[1.0, 2.0]` | `22.2 KB` | `policies/default/` |
| `get_up` | `imu` | `[1.0, 2.0]` | `22.2 KB` | `policies/get_up/` |
| `hop_back` | `imu` | `[1.2, 2.4]` | `22.2 KB` | `policies/hop_back/` |
| `nod` | `imu` | `[0.5, 1.0]` | `22.2 KB` | `policies/nod/` |

Each directory under `policies/<action>/` contains six files.

- `policy.json` stores weights and normalization statistics for `runtime/policy_engine.py`.
- `policy.h` provides a C99 header for ESP32, STM32, or Teensy microcontrollers.
- `policy.py` provides a single-action pure-Python runner.
- `policy.pt` and `policy_torch.py` provide the PyTorch checkpoint and runner.
- `README.md` documents the observation layout for that action.

## Quickstart

Install dependencies and launch the local web playground.

```bash
uv sync
uv run playground
```

If you connect Feetech ST3215-HS servos through a direct USB-TTL adapter (`usb_ttl` transport using `scservo_sdk`), install the optional `stservo` extra first.

```bash
uv sync --extra stservo
uv run playground
```

## Playground controls

The browser UI opens at `http://127.0.0.1:8765` with a full-bleed 3D MuJoCo viewport on the left and four collapsible panels in the right sidebar.

- **3D viewport** supports drag-to-orbit, scroll-to-zoom, camera presets (**3/4**, **Front**, **Side**, **Back**, **Top**), **Reset (`R`)**, and **Tip Over** to test self-righting.
- **Mode toggle** switches between **Sim Physics** (full 50 Hz MuJoCo physics) and **Real IMU Mirror** (policy runs from your connected H30 or UDP IMU while the 3D view mirrors live joint targets and tilt).
- **Policy Actions** provides hold-to-run buttons with hotkeys `1` through `9`, an **Auto Idle** toggle, **Idle Pose (`I`)**, and **E-STOP (`Space`)** to stop actions and disable servo torque.
- **Joint Sliders** moves individual joints manually inside `ctrl_low` and `ctrl_high`.
- **ST3215-HS Servo Bridge** lets you refresh and pick a serial device (auto-selecting ESP32-S3 USB CDC ports), choose `esp32_s3` or `usb_ttl` transport, bus baudrate, and **Command Stream** (`PD-filtered qpos` default vs. `Raw policy target`), connect or disconnect, and toggle holding torque.
- **IMU Bridge & Attitude** displays live `upright`, `gravity_local`, `ang_vel_local`, and packet rate. Switch live between **H30 USB-Serial** (serial device, baudrate, **Mount RPY**, and **Zero Level & Gyro**), **UDP**, and **Mock**.
- **Mobile touch UI** automatically adapts on phones and tablets with a sticky 3D viewport, thumb-sized hold-to-run action pads, and one-tap **Idle Pose** / **E-STOP** (start with `--host 0.0.0.0 --no-open` to control from a phone on the same Wi-Fi).

## CLI options

Pass CLI flags to `uv run playground` to override defaults or connect an IMU on startup.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--host` | `127.0.0.1` | Local HTTP bind address |
| `--port` | `8765` | Local HTTP port |
| `--fps` | `30` | 3D MJPEG stream frame rate |
| `--no-sim` | `False` | Run headless without the MuJoCo 3D viewport |
| `--imu` | `mock` | Initial IMU source (`mock`, `h30`, or `udp`) |
| `--imu-port` | `None` | Serial device path when `--imu h30` is set |
| `--imu-baud` | `460800` | Serial baudrate for the Wheeltec/Yesense H30 IMU |
| `--mount-rpy` | `0,0,0` | Sensor-to-`imu_body` mounting rotation in degrees (`roll,pitch,yaw`) |
| `--udp-port` | `9870` | UDP listen port when `--imu udp` is set |
| `--no-open` | `False` | Skip opening the browser window automatically |

Examples for hardware IMU connections:

```bash
# Direct Wheeltec/Yesense H30 over USB-TTL (no ROS required)
uv run playground --imu h30 --imu-port /dev/cu.usbserial-... --imu-baud 460800 --mount-rpy 0,0,0

# Forward an existing ROS 2 /imu/data topic to localhost UDP
python3 runtime/ros2_imu_bridge.py --topic /imu/data --udp-port 9870
uv run playground --imu udp --udp-port 9870

# Run headless on an SBC without a 3D viewport
uv run playground --no-sim --no-open --imu h30 --imu-port /dev/ttyUSB0
```

## Repository layout

- `app.py` runs the 50 Hz control loop, MuJoCo renderer, FastAPI server, and web UI.
- `manifest.json` stores physics parameters, `idle_pose`, `ctrlrange`, URDF joint offsets, `phase_clock_hz`, and action metadata.
- `model/` holds the copied URDF or MJCF file, `object.yaml`, and STL meshes.
- `policies/` holds exported policy artifacts for each action.
- `runtime/sim_viewer.py` builds the standalone MuJoCo arena and renders JPEG frames.
- `runtime/policy_engine.py` loads `policy.json` files and steps policies in pure NumPy.
- `runtime/hardware.py` defines `ImuSource`, `MockImuSource`, and `UdpImuSource`.
- `runtime/st3215_bridge.py` streams joint targets to Feetech ST3215-HS servos over `esp32_s3` or `usb_ttl`.
- `runtime/h30_imu_bridge.py` parses Wheeltec/Yesense H30 binary frames (`0x59 0x53`, Fletcher checksum).
- `runtime/ros2_imu_bridge.py` forwards a ROS 2 `sensor_msgs/msg/Imu` topic to localhost UDP.

## Refreshing policies after retraining

When you retrain `real_desk_lamp` in ItWalks, pass `--policies-only` to update `policies/`, `model/`, and `manifest.json` without overwriting your edits in `app.py` or `runtime/`.

```bash
uv run itwalks export real_desk_lamp --bundle --policies-only --out <path-to-this-repo>
```
