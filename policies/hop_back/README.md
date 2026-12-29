# Exported ItWalks Policy: `real_desk_lamp` (hop_back)

Self-contained deployment bundle with **zero** PyTorch, MuJoCo, or ItWalks dependencies.

## Model Summary

- **Object:** Real CAD desk lamp (ST3215-HS) (`real_desk_lamp`)
- **Action:** `hop_back`
- **Observation mode:** `imu`
- **IMU mount body:** `h30_imu_1` — `gravity_local` and `ang_vel_local` are expressed in this link's local frame (mount the physical 6-axis IMU on this link).
- **Phase clock:** `1.2 Hz`, `2.4 Hz`
- **Dimensions:** `obs_dim=19`, `hidden_dim=64`, `act_dim=3`
- **Control rate:** `50.00 Hz` (`dt = 0.0200 s`)
- **FP32 weight footprint:** `22,716 bytes` (`22.18 KB`)

## Files

- `policy.h` — Single-header C99/C++ library for MCUs (ESP32, RP2040, STM32). Zero malloc; depends only on `<math.h>`.
- `policy.json` — Weights, `RunningMeanStd` normalization stats, observation layout, and actuator ranges.
- `policy.py` — Pure-Python stdlib runner for SBCs (Raspberry Pi, Jetson, Linux/macOS) with zero external packages.
- `policy_torch.py` — Standalone PyTorch runner loading `policy.pt` directly (requires only `torch`, no `itwalks` or `mujoco`).
- `policy.pt` — Copy of the trained PyTorch checkpoint used to generate this export.

## Observation Layout (`obs_mode = "imu"`)

| Slice | Field | Size |
|---|---|---|
| `0:3` | `gravity_local` | 3 |
| `3:6` | `ang_vel_local` | 3 |
| `6:9` | `joint_pos` | 3 |
| `9:12` | `joint_vel` | 3 |
| `12:15` | `prev_action` | 3 |
| `15:19` | `phase_clock` | 4 |

## Actuator Mapping

Normalized policy outputs in `[-1, 1]` are mapped linearly to `[ctrl_low, ctrl_high]`:

| Index | Joint | Type | `ctrl_low` | `ctrl_high` |
|---|---|---|---|---|
| 0 | `lower_arm_hinge` | `position` | `-1.1` | `1.1` |
| 1 | `upper_arm_hinge` | `position` | `-1.25` | `0.78` |
| 2 | `shade_hinge` | `position` | `-1.85` | `0.85` |

## C99 / MCU Usage

```c
#include "policy.h"

itwalks_policy_state_t state;
itwalks_policy_reset(&state);

// Run at ITWALKS_CONTROL_HZ (50.0 Hz):
float ctrl_targets[ITWALKS_ACT_DIM];
itwalks_policy_step(&state, gravity_local, ang_vel_local, joint_pos, joint_vel, ITWALKS_CONTROL_DT, ctrl_targets);
```

## Pure-Python / SBC Usage

```python
from policy import ItWalksPolicy

policy = ItWalksPolicy()
policy.reset()
ctrl = policy.step(joint_pos, joint_vel, gravity_local=gravity_local, ang_vel_local=ang_vel_local)
```

## PyTorch Usage (No `itwalks` / `mujoco` Required)

```python
from policy_torch import ItWalksTorchPolicy

policy = ItWalksTorchPolicy()  # loads ./policy.pt
policy.reset()
ctrl = policy.step(joint_pos, joint_vel, gravity_local=gravity_local, ang_vel_local=ang_vel_local)
```
