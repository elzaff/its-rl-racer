# V1.5 test guide

## Automated checks

Run these commands in Ubuntu 24.04 from the workspace root. The build uses sibling directories for generated files. If you already built with the [Windows launcher](../README.md), source the same installation and run the last two commands.

```bash
source /opt/ros/jazzy/setup.bash
colcon --log-base ../its-racer-runtime/log build --base-paths src --build-base ../its-racer-runtime/build --install-base ../its-racer-runtime/install
source ../its-racer-runtime/install/setup.bash
python3 -B -m unittest discover -s tests -v
ros2 launch its_racer race.launch.py --show-args
```

The **11 logic and monitor checks** passed on 12 December 2026 with an isolated local build. The six checks in `test_rl.py` are skipped when `torch` or `gymnasium` is not installed. Printing the launch arguments checks that the launch description loads. Neither command drives a lap.

| File | Checks |
|---|---|
| [test_logic.py](test_logic.py) | Eight checks for settings, deterministic box layouts and clearance, fixed physics step and sensors, forward gates, two corner thresholds, both pass directions, stops and speed caps. |
| [test_monitor.py](test_monitor.py) | Three checks using synthetic ROS messages for ordered checkpoints, timeout and stale data, and contact filtering. |
| [test_rl.py](test_rl.py) | Six checks for the RL driver, CPU and GPU simulator parity, reset, evaluation and reward settings. Needs `torch` and `gymnasium`. |

For the eight logic checks alone, Python 3.10 or newer is enough. From the project root in Bash, run `PYTHONPATH=src/its_racer python3 -B -m unittest discover -s tests -p test_logic.py -v`.

## Team laps before the controller update

Both runs used maximum 5 m/s, corner cap 3 m/s, passing cap 2.5 m/s and detection distance 10 m. The original world targeted 1×. The original result files predate the pace field. Wall duration comes from the GO and FINISHED console timestamps and excludes setup.

| Run ID | Seed / boxes | Simulation | Wall time | Evidence |
|---|---|---:|---:|---|
| 20261212-131012-689087 | 67 / 0 | 241.04 s | 417.25 s | [Settings](evidence/seed-67-settings.json) · [Finish](evidence/seed-67-result.json) |
| 20261212-132424-433894 | 42 / 5 | 263.24 s | 445.55 s | [Settings](evidence/seed-42-settings.json) · [Finish](evidence/seed-42-result.json) |

Both finished with three checkpoints and no contact. The five-box run passed left, left, right, left and right. Its boxes were at 60, 89, 364, 918 and 983 m. The original long bend caused repeated speed changes.

## Updated build

Short Gazebo checks covered the bend, passes, recentering, normal ramp contact, deliberately forced wall and box collisions, window controls and the pace selector. The [Race Control screenshot](evidence/race-control.png) comes from an isolated pass. In the bend check there was one entry and one exit. The 2× request kept the 1 ms physics step. An observed pace near 0.75× during a pass illustrates the hardware limit, with full-lap performance still open.

## Continuous verification still due

1. Repeat **42 / 5 / 1×** with the original four settings. Confirm five passes, recovery between the first two boxes, no repeated corner speed switches, the ramp, all checkpoints and FINISHED.
2. Change only the pace target to **2×**. Compare actual pace, scan freshness, sim time and wall time. Check for skipped decisions or collisions. The controller may respond differently if ROS messages arrive late.
3. Use **67 / 5 / 1×** for a different obstacle layout with centered boxes near the ramp. For a focused pass check use **2 / 1** for left or **86 / 1** for right.
4. Record the code revision, settings, result, simulation time and elapsed real time. Retain the timestamped sibling run folder. If a run fails, inspect the last decisions and readings before changing any tuning. Keep generated folders and raw logs outside the repository.

The team should also verify the build on a separate machine and capture the live Gazebo scene for the final submission.
