# Real CAD desk lamp (ST3215-HS) — Standalone Hardware Deployment Bundle

Exported from **ItWalks** (`real_desk_lamp`) with zero `itwalks` or `torch` runtime dependencies.
Includes a live 3D **MuJoCo** viewport, pure-NumPy multi-action policy engine, Feetech ST3215-HS
servo bridge, and Wheeltec/Yesense H30 + ROS 2 IMU bridges.
Use this repository as your own real-robot firmware / deployment codebase.

## Exported Actions (50 Hz)

| Action | Obs Mode | Phase Clock (Hz) | FP32 Size | Files |
|---|---|---|---:|---|
| `default` | `imu` | `[1.0, 2.0]` | `22.2 KB` | `policies/default/` |
| `get_up` | `imu` | `[1.0, 2.0]` | `22.2 KB` | `policies/get_up/` |
| `hop_back` | `imu` | `[1.2, 2.4]` | `22.2 KB` | `policies/hop_back/` |
| `nod` | `imu` | `[1.0, 2.0]` | `22.2 KB` | `policies/nod/` |

Each folder under `policies/<action>/` contains:
- `policy.json` — weights + normalization used by `runtime/policy_engine.py` (pure NumPy)
- `policy.h` — zero-dependency C99 header for ESP32 / STM32 / Teensy MCUs
- `policy.py` — standalone single-action Python runner
- `policy.pt` & `policy_torch.py` — PyTorch checkpoint + runner

## Quickstart

```bash
uv sync
uv run playground
```

Open `http://127.0.0.1:8765` (opens automatically) to:
- Select your **ST3215-HS** serial device (`esp32_s3` or `usb_ttl`) and connect live from the sidebar
- Select your **IMU** source live in the sidebar: **H30 USB-Serial** (pick serial port + baud `460800` + mount RPY), **UDP (ROS 2 / Wi-Fi)**, or **Mock**
- Hold-to-run actions (`1..9`), drag manual sliders, toggle **Auto-Idle** / press `I`, or hit **E-Stop** (`Space`)

CLI flags are also supported if you want auto-connect on startup:

```bash
# Direct Wheeltec / Yesense H30 IMU over USB-TTL (no ROS required)
uv run playground --imu h30 --imu-port /dev/cu.usbserial-... --imu-baud 460800

# Or keep your existing ROS 2 H30 node and forward /imu/data -> localhost UDP:
python3 runtime/ros2_imu_bridge.py --topic /imu/data --udp-port 9870
uv run playground --imu udp --udp-port 9870
```

## Refreshing Policies After Retraining in ItWalks

After retraining `real_desk_lamp` in `ItWalks`, update **only** `policies/`, `model/`, and
`manifest.json` without touching your custom edits in `app.py` or `runtime/`:

```bash
uv run itwalks export real_desk_lamp --bundle --policies-only --out <path-to-this-repo>
```
