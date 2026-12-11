"""Cek cepat tanpa ROS/Gazebo:  python -m pytest src/rl_racer/test"""
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_racer import config  # noqa: E402
from rl_racer.race_env import RaceEnv  # noqa: E402
from rl_racer.stunt_pilot import StuntPilot  # noqa: E402
from rl_racer.track import Track  # noqa: E402
from rl_racer.world_builder import build_world  # noqa: E402


def test_env_runs_and_stunt_is_skipped():
    env = RaceEnv()
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    # taruh mobil sebelum zona loop, jalan lurus: harus muncul di jalur kiri setelah loop
    env.x, env.y, env.yaw = env.track.point_at(config.LOOP["s"] - 45)
    env.index, env.speed = env.track.nearest_index(env.x, env.y), 5.0
    for _ in range(20):
        env.step(np.array([0.0, 0.0]))
    forward, lateral = env.track.to_local(config.LOOP["s"], env.x, env.y)
    assert forward > config.LOOP["end"] and abs(lateral - config.LOOP["lane_offset"]) < 0.5


def test_world_is_valid_xml():
    world = ET.fromstring(build_world(obstacle_count=10, seed=1))
    names = [m.get("name") for m in world.iter("model")]
    assert {"track_walls", "vertical_loop", "ramp"} <= set(names)
    assert sum(n.startswith("obstacle") for n in names) == 10
    # dekorasi 3D (kecuali gerbang start yang melintang di atas trek) harus di luar dinding
    track = Track()
    for model in world.iter("model"):
        if model.find(".//mesh/uri") is not None and "kenney" in model.find(".//mesh/uri").text:
            x, y = (float(v) for v in model.find("pose").text.split()[:2])
            gap = np.min(np.linalg.norm(track.xy - (x, y), axis=1)) - track.width.max() / 2
            assert model.get("name") == "start_gate" or gap > 0.5, model.get("name")


def test_pilot_follows_loop_phases():
    """Jalankan posisi ideal sepanjang loop: fase harus approach -> loop -> exit."""
    track, loop = Track(), config.LOOP
    pilot, r = StuntPilot(track), loop["radius"]
    phases = []
    for forward in np.linspace(-30, -0.1, 30):  # mendekat di tanah
        x, y, _ = track.point_at(loop["s"] + forward, -loop["lane_offset"])
        pilot.command("loop", x, y, 0.0, 15.0, 0.1)
        phases.append(pilot.phase)
    for theta in np.linspace(0, 2 * math.pi, 80):  # berputar di dalam loop
        forward, z = r * math.sin(theta), r * (1 - math.cos(theta))
        x, y, _ = track.point_at(loop["s"] + forward)
        pilot.command("loop", x, y, z, 15.0, 0.1)
        phases.append(pilot.phase)
    assert phases[0] == "approach" and "loop" in phases and phases[-1] == "exit"
