# ITS RL Racer

Youtube Link : https://youtu.be/HSUbBuT_pAg

Autonomous race car on the custom **Sirkuit ITS** (`1096 m`) in ROS 2 + Gazebo. Supports two pure-LiDAR controllers selectable at launch:
- **Path A2 Semi-RL (`controller:=rl`)** — PPO-trained policy (`awik2.npz` bundled, **9/10** benchmark laps across `0–11` boxes in **~98.1 s**, `seed=42 / 5 boxes` in **97.85 s**).
- **V1.5 Rule-Based (`controller:=v1.5`)** — Topic B reactive LiDAR baseline (`~241–263 s` per lap).

![ITS RL Racer running in Gazebo Sim on Sirkuit ITS](tests/evidence/gazebo-race.png)

## Project Structure

| Component | Path |
|---|---|
| ROS 2 package | `src/its_racer/` (`package.xml`, `setup.py`) |
| Single-command launch | `src/its_racer/launch/race.launch.py` |
| Python nodes & controllers | `src/its_racer/its_racer/race.py`, `driving.py`, `rl_driver.py`, `terminal.py` |
| Custom Gazebo world & models | `src/its_racer/its_racer/world.py`, `src/its_racer/models/sirkuit_its/`, `src/its_racer/models/race_car/model.sdf` |
| Bundled RL policy | `src/its_racer/policies/awik2.npz` |
| GPU RL training & Colab | `training/train.py`, `training/gpu_env.py`, `training/sim_env.py`, `training/colab.ipynb` |
| Automated tests & evidence | `tests/test_logic.py`, `tests/test_rl.py`, `tests/test_monitor.py`, `tests/evidence/` |

## Dependencies

**Supported environments:**
- **Ubuntu 24.04 + ROS 2 Jazzy** (Gazebo Harmonic)
- **Ubuntu 26.04 + ROS 2 Lyrical** (Gazebo Jetty)
- **Windows 11 + WSL2** (`Ubuntu-24.04` / `Ubuntu-26.04` with WSLg)

Install ROS 2 & Gazebo packages on Ubuntu (replace `<distro>` with `jazzy` or `lyrical`):

```bash
sudo apt update
sudo apt install -y \
  ros-<distro>-desktop \
  ros-<distro>-ros-gz \
  python3-colcon-common-extensions \
  python3-tk \
  python3-numpy
```

All ROS package dependencies are declared in `src/its_racer/package.xml`.

*(Optional, only for local RL training/evaluation outside ROS)*:
```bash
pip install torch numpy matplotlib gymnasium
```

## Build & Run (Clean Machine)

### 1. Build and source the workspace

From the repository root (`its-rl-racer/`), replace `jazzy` with `lyrical` if using ROS 2 Lyrical:

```bash
source /opt/ros/jazzy/setup.bash
colcon --log-base ../its-racer-runtime/log build \
  --base-paths src \
  --build-base ../its-racer-runtime/build \
  --install-base ../its-racer-runtime/install
source ../its-racer-runtime/install/setup.bash
```

### 2. Run Semi-RL (`awik2` — bundled)

```bash
ros2 launch its_racer race.launch.py controller:=rl agent:=awik2 seed:=42 boxes:=5 pace:=1.0
```

Click **Play** in Gazebo to start (or add `paused:=false` to auto-start). For a faster headless benchmark without GUI:

```bash
ros2 launch its_racer race.launch.py controller:=rl agent:=awik2 seed:=42 boxes:=5 gui:=false paused:=false pace:=2.0
```

### 3. Run Rule-Based V1.5

```bash
ros2 launch its_racer race.launch.py controller:=v1.5 seed:=42 boxes:=5 pace:=1.0
```

Or open the **Race Control** GUI (`ros2 run its_racer terminal`), or double-click **`Launch Race.cmd`** on Windows.

> Run one Gazebo instance at a time because `/scan`, `/cmd_vel`, and `/race/*` use shared ROS topics. Each run saves logs (`settings.json`, `its.sdf`, `result.json`, `telemetry.csv`, `lidar.csv`) to `../its-racer-runs/<timestamp>/`.

### Recommended Test Scenarios

| Scenario | `seed` | `boxes` | What to observe |
|---|---:|---:|---|
| Clean lap + ramp | `2` | `0` | Cornering and driving over the 0.30 m ramp near 566 m |
| Single box (left pass) | `2` | `1` | Early obstacle dodge near 60 m |
| Single box (right pass) | `86` | `1` | Opposite-side obstacle dodge near 60 m |
| Team comparison | `42` | `5` | Five boxes across straights and bends |
| Dense obstacles | `40` | `11` | Maximum box count (`0–11` supported) |

## Screenshots

| Live Gazebo Simulation (Sirkuit ITS) | Race Control Telemetry & LiDAR Panel |
|---|---|
| ![Gazebo Sim](tests/evidence/gazebo-race.png) | ![Race Control](tests/evidence/race-control.png) |

## How It Works

- **Semi-RL (`rl_driver.py`):** Uses **pure `/scan` LiDAR** (zero world-pose input). Builds a 42-dim observation (`37` front rays from `-90°..+90°`, LiDAR corridor center `4 m` ahead, current steering, current speed, and previous action), runs the NumPy MLP (`awik2.npz`), and converts `(aim_offset, target_speed)` to steering via Pure Pursuit with lateral-grip (`3.5 m/s²`) and actuator rate (`±1.0 rad/s`, `±3.0 m/s²`) clamping.
- **Rule-Based V1.5 (`driving.py`):** Groups 360° LiDAR points into walls and boxes, picks a `≥ 2.1 m` passing gap, and applies speed caps (`5 m/s` max, `3 m/s` cornering, `2.5 m/s` passing).
- **Custom Gazebo World (`world.py`, `race.py`):** Generates `its.sdf` with physical side walls + `/race/contacts` sensors, a `0.30 m` ramp at `566 m`, deterministic seeded `1.3 m` boxes, and an Ackermann-steered race car. Scores one lap across ordered checkpoints (`275`, `550`, `825`, `0 m`) with a `600 s` timeout.

## Training & Comparing RL Policies (Optional)

- **Google Colab (T4 GPU, ~80k steps/s):** Open `training/colab.ipynb`, set `NAMA_AGENT`, `SEED`, and hyperparameters in Cell 1, then **Runtime → Run all**. Download `hasil_<NAMA_AGENT>.zip`, copy `policy.npz` into `src/its_racer/policies/<NAMA_AGENT>.npz`, and rebuild with `colcon`.
- **Local CLI:**
  ```bash
  python training/train.py --agent my_agent --seed 1
  python training/train.py --eval src/its_racer/policies/awik2.npz
  python training/train.py --compare
  ```

## Automated Verification

```bash
PYTHONPATH=src/its_racer python3 -B -m unittest discover -s tests -p "test_logic.py" -v
PYTHONPATH=src/its_racer python3 -B -m unittest discover -s tests -p "test_rl.py" -v
ros2 launch its_racer race.launch.py --show-args
```

See [tests/README.md](tests/README.md) for full test notes and recorded V1.5 team lap logs.

## Asset Credits

The circuit waypoints and road mesh come from the group's ITS project. The camera setup was adapted from V1. The vehicle uses Gazebo's `vehicle_blue` Ackermann example with Kenney Racing Kit visuals (`Apache-2.0` and `CC0` notices included under `src/its_racer/models`).
