# ITS Racer (V1.5 + Path A2 Semi-RL)

An autonomous race car attempting timed laps of the custom ITS Circuit in ROS 2 + Gazebo, supporting both the group's **V1.5** Topic B reactive LiDAR baseline (`controller:=v1.5`) and a **Path A2 Semi-RL** pure-LiDAR policy (`controller:=rl`).

## Final project requirements

| # | Requirement | Where it is |
|---:|---|---|
| 1 | ROS 2 workspace with our own package | This repository is the workspace. The package is [`src/its_racer`](src/its_racer) (`package.xml`, `setup.py`) |
| 2 | One launch file that brings everything up | [`race.launch.py`](src/its_racer/launch/race.launch.py) starts Gazebo, the ROS bridge and the driver node |
| 3 | Our own Python node (at least 30 lines of logic) | [`race.py`](src/its_racer/its_racer/race.py) is the `race` node. Its decisions come from [`driving.py`](src/its_racer/its_racer/driving.py) (rules) or [`rl_driver.py`](src/its_racer/its_racer/rl_driver.py) (RL) |
| 4 | Custom Gazebo world | [`world.py`](src/its_racer/its_racer/world.py) generates the ITS Circuit world at launch: road, walls, ramp and seeded boxes. The result is saved as `its.sdf` in the run folder |
| 5 | README with reproducible instructions | [Quick start](#quick-start-from-a-clean-ubuntu-2404) below |

## Quick start from a clean Ubuntu 24.04

Works on native Ubuntu 24.04 or WSL2 with WSLg. Install [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) first, then run these steps in order.

**1. Install the tools** (once)

```bash
sudo apt update
sudo apt install git ros-jazzy-ros-gz python3-colcon-common-extensions python3-rosdep
sudo rosdep init      # skip if it says the default sources list already exists
rosdep update
```

`ros-jazzy-ros-gz` includes Gazebo Harmonic and the ROS bridge.

**2. Get the code, install its dependencies and build**

```bash
mkdir -p ~/its && cd ~/its
git clone https://github.com/elzaff/its-rl-racer.git
cd its-rl-racer
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -y
colcon --log-base ../its-racer-runtime/log build --base-paths src --build-base ../its-racer-runtime/build --install-base ../its-racer-runtime/install
```

The build should end with `Summary: 1 package finished`.

**3. Run everything with one command**

```bash
source ../its-racer-runtime/install/setup.bash
ros2 launch its_racer race.launch.py seed:=42 boxes:=5 paused:=false
```

Gazebo opens with the ITS Circuit and the car starts driving by itself. The terminal prints `GO | timer started`, then checkpoints 1 to 3 and the final result. The same `seed` and `boxes` always give the same obstacle layout. Press Ctrl+C to stop.

In a new terminal, source both setup files again before launching. To check the installation without driving, use the [automated tests](#automated-unit-tests).

## Run from Windows

1. Double-click **Launch Race.cmd**. The build window closes when the package has built and **ITS / Race Control** opens through WSLg.
2. Set the layout seed, box count and simulation target. Use **42**, **5** and **1.0** to compare against the team's first five-box run. Keep the four driving settings unchanged for the comparison.
3. Click **Open Gazebo**. Arrange the two windows side by side. Wait for the track to appear and **Play** to become available. Click **Play** in Race Control. The camera follows the car and the lap timer starts after the sensors and command bridge are ready.
4. Use **Pause** and **Play** to inspect a decision. The lap timer follows simulation time. A scored result freezes the final readings. **Stop** closes Gazebo and leaves the controller open. Stopping early leaves a partial log. **Reset** restores defaults after the session closes. **Open Gazebo** starts a fresh attempt with the selected values.

| Purpose | Seed | Boxes | What to look for |
|---|---:|---:|---|
| First lap | 2 | 0 | Follow the walls through the bends and drive over the ramp near 566 m. |
| Default | 2 | 1 | Pass left near 60 m, then return to center. |
| Opposite pass | 86 | 1 | Pass right near 60 m, then return to center. |
| Comparison | 42 | 5 | Two early boxes and both passing directions on the lap. |
| Ramp approach | 67 | 5 | Centered boxes and separate passes before and after the ramp. |

Pick 0 through 11 boxes. Seed and count reproduce static boxes on eligible straight sections. The ramp stays fixed. The earlier build completed a zero-box lap and a five-box lap. The updated controller still needs a continuous lap.

### Reading the display

- **Speed** is measured from successive simulator positions. **Target** is the requested speed. The car needs time to accelerate and brake.
- **Sim target** requests 0.5×, 1×, 1.5× or 2× real time before launch. **Actual pace** measures simulation seconds per real second over a rolling window of up to two seconds. Hardware and rendering can limit the achieved rate. The physics step stays at 1 ms for every setting. The controller runs on simulation time. Keep the same target for comparisons because message timing can vary under load.
- **Decision** shows the active behavior, its reason, steering command and lateral aim. L and R are relative to the car. During a pass, the two gaps are the estimates made when committing to a side.
- **LiDAR** shows a sample of the 360° scan with forward at the top, rings every 4 m and an amber steering arrow. Left, front and right give the nearest range within 5° of each direction. No return means there is no valid reading in that sector within 16 m. The tracked box uses its longitudinal position, so a box beside the car can be closer than the front reading.
- **Race events** timestamps controller changes, checkpoints and the final result. Scroll to revisit earlier events. The display listens to ROS topics. Only the simulator playback controls send commands from this window.

### Tuning

Edit these four fields before opening Gazebo. Change one value per comparison and keep the same seed and box count.

| Setting | Default | Effect |
|---|---:|---|
| Maximum speed | 5 m/s | Upper limit on forward speed requests |
| Cornering cap | 3 m/s | Limits speed during large steering corrections |
| Overtaking cap | 2.5 m/s | Limits speed during a pass and return to center |
| Obstacle detection | 10 m | How far ahead to consider a box, up to the LiDAR range of 16 m |

The lowest active cap wins. Cornering begins above 0.045 rad of steering and ends at or below 0.025 rad. The two thresholds reduce speed switching on long bends. Allow enough distance for steering and deceleration.

## Environment and direct ROS launch

**Launch Race.cmd** expects the WSL distribution `Ubuntu-24.04` with ROS 2 Jazzy, WSLg with working OpenGL, and the packages from the [quick start](#quick-start-from-a-clean-ubuntu-2404). For a direct launch, ROS 2 Lyrical (`/opt/ros/lyrical`) can be used instead of Jazzy. On Ubuntu with the ROS 2 package sources configured (replace `<distro>` with `jazzy` or `lyrical`), the main packages are `ros-<distro>-desktop`, `ros-<distro>-ros-gz`, `python3-colcon-common-extensions`, `python3-tk`, and `python3-numpy`. Dependencies are listed in `src/its_racer/package.xml`.

From this workspace root in Ubuntu, build and source the package (use `/opt/ros/lyrical/setup.bash` on ROS 2 Lyrical).

```bash
source /opt/ros/jazzy/setup.bash
colcon --log-base ../its-racer-runtime/log build --base-paths src --build-base ../its-racer-runtime/build --install-base ../its-racer-runtime/install
source ../its-racer-runtime/install/setup.bash
```

The panel requires `python3-tk`. Start the window with `ros2 run its_racer terminal`. For a direct single-command launch without the controller window, use one of the following commands and click Play in Gazebo (or pass `paused:=false` / `gui:=false` for headless runs):

```bash
# V1.5 reactive baseline
ros2 launch its_racer race.launch.py seed:=42 boxes:=5 pace:=1.0

# Path A2 Semi-RL policy (place <agent>.npz in src/its_racer/policies/ first)
ros2 launch its_racer race.launch.py controller:=rl agent:=<agent> seed:=42 boxes:=5 pace:=1.0

# Headless auto-started benchmark
ros2 launch its_racer race.launch.py controller:=rl agent:=<agent> seed:=42 boxes:=5 gui:=false paused:=false pace:=2.0
```

Both start paused. Run one instance at a time because the bridge uses shared ROS topics. The launcher writes build artifacts to the sibling directory `its-racer-runtime`.

## How the car drives

- `driving.py` groups 360-degree LiDAR points into long walls and compact objects. It aims between the walls 4 m ahead. For a box in its path it checks for a 2.1 m gap, follows the chosen wall through the pass and recenters after clearance. The separate speed function applies the active caps.
- `race.py` publishes forward speed and the corresponding yaw rate to `/cmd_vel`. Gazebo's Ackermann plugin steers the wheels. A missing corridor, blocked path or stale data commands a stop. Simulator position, checkpoints and the box layout stay out of the steering and speed rules.
- `world.py` builds the circuit with physical walls, boxes, and a 0.30 m high ramp. The monitor starts timing at **GO** using simulation time. A forward crossing at 275, 550 and 825 m in order followed by the finish line counts as one lap. A wall or box contact ends the attempt immediately and commands a stop. The timeout is 600 simulation seconds. Ramp and road contact are allowed.

## Semi-RL Controller & Training

- `rl_driver.py` runs the Path A2 Semi-RL controller from pure LiDAR: it builds a 42-dim observation (37 front LiDAR rays, corridor center estimate, current steering, current speed, and previous action) without reading world pose, outputs a 2-dim action (lateral aim offset + target speed), and converts it to steering via pure pursuit with lateral-grip and actuator rate clamping.

### Run an RL policy in Gazebo

1. Copy the trained `.npz` file to `src/its_racer/policies/<agent>.npz` (or pass a direct file path to `agent:=...`).
2. Rebuild with `colcon` and source `../its-racer-runtime/install/setup.bash`.
3. Launch with:
   ```bash
   ros2 launch its_racer race.launch.py controller:=rl agent:=<agent> seed:=42 boxes:=5 pace:=1.0
   ```

### Train & Compare RL policies

- **Google Colab (T4 GPU)**: Open `training/colab.ipynb`, set `NAMA_AGENT`, `SEED`, and hyperparameters in Cell 1, then **Runtime → Run all**. Download `hasil_<NAMA_AGENT>.zip`, copy `policy.npz` into `src/its_racer/policies/<NAMA_AGENT>.npz`, and compare locally.
- **Local Python**: Install dependencies (`pip install torch numpy matplotlib gymnasium`), then run:
  ```bash
  python training/train.py --agent <name> --seed 1
  python training/train.py --eval src/its_racer/policies/<name>.npz
  python training/train.py --compare
  ```

### Automated Unit Tests

After building and sourcing the package, run all checks from the workspace root:

```bash
python3 -B -m unittest discover -s tests -v
```

The RL simulator checks in `test_rl.py` also need `torch` and `gymnasium`. Without them they are skipped and the rest still runs.

## Reviewing an attempt

Each launch creates a timestamped folder in **../its-racer-runs/**. The terminal prints its location. Keep the whole folder for investigation.

| File | Contents |
|---|---|
| `settings.json`, `its.sdf` | Chosen settings, coordinates of boxes and generated Gazebo world |
| `result.json` | FINISHED or DID NOT FINISH, elapsed simulation time, reason, last measured state and collision names when applicable |
| `telemetry.csv` | Position, heading, measured speed, commanded speed, steering, driving mode, target offset, detected box distance, scan age and next checkpoint |
| `lidar.csv` | Time, scan angles and individual range readings in metres. Match the scan time to telemetry simulation time minus scan age. |
| `console.log`, `ros/` | Launch output and ROS logs when using the controller window |

Closing Gazebo before a result leaves a partial log. If the panel fails to open after a successful Windows build, check `../its-racer-runtime/panel.log`. For a build failure, keep the error text from the build window.

## Asset credits

The circuit data and road mesh come from the group's ITS project. The camera layout was adapted from the group's V1. The vehicle uses the Gazebo `vehicle_blue` example with Ackermann steering and a Kenney Racing Kit visual. The Apache 2.0 vehicle license and Kenney CC0 notice are included under `src/its_racer/models`.

## Tests and recorded results

See the [test guide](tests/README.md) for automated checks, measured laps and the next comparison. The screenshot shows the first pass in a short Gazebo check on the five-box layout.

![Race Control showing the selected passing gap and live LiDAR](tests/evidence/race-control.png)
