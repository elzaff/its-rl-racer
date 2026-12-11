"""Cek cepat tanpa ROS/Gazebo:  python -m pytest src/rl_racer/test"""
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_racer import config  # noqa: E402
from rl_racer.race_env import RaceEnv  # noqa: E402
from rl_racer.stunts import StuntPilot  # noqa: E402
from rl_racer.track import STUNTS, Track  # noqa: E402
from rl_racer.world_builder import build_world  # noqa: E402


def drive_into(env, name, speed):
    """Taruh mobil sebelum stunt `name`, jalan lurus dengan kecepatan tetap. Kembalikan kejadiannya."""
    env.reset(seed=0)
    env.x, env.y, env.yaw = env.track.point_at(STUNTS[name]["s"] - STUNTS[name]["start"] - 5)
    env.index, env.speed = env.track.nearest_index(env.x, env.y), speed
    action = np.array([0.0, speed / config.MAX_SPEED * 2 - 1])
    for _ in range(100):
        _, _, crashed, _, info = env.step(action)
        if info["event"]:
            return info["event"], crashed
    return None, False


def test_stunts_need_the_right_speed():
    env = RaceEnv()
    assert env.reset(seed=0)[0].shape == env.observation_space.shape
    for name in STUNTS:
        event, crashed = drive_into(env, name, 8.0)
        assert crashed and "gagal" in event, (name, event)
        event, crashed = drive_into(env, name, 14.0)
        assert not crashed and "berhasil" in event, (name, event)


def test_world_is_valid_xml():
    world = ET.fromstring(build_world(obstacle_count=10, seed=1))
    names = [m.get("name") for m in world.iter("model")]
    assert {"track_walls", "vertical_loop", "ramp"} <= set(names)
    assert sum(n.startswith("obstacle") for n in names) == 10
    # dekorasi 3D (kecuali gerbang start yang melintang di atas trek) harus di luar dinding
    track = Track()
    for model in world.iter("model"):
        is_car = model.find("link/sensor") is not None
        if not is_car and model.find(".//mesh/uri") is not None and "kenney" in model.find(".//mesh/uri").text:
            x, y = (float(v) for v in model.find("pose").text.split()[:2])
            gap = np.min(np.linalg.norm(track.xy - (x, y), axis=1)) - track.width.max() / 2
            assert model.get("name") == "start_gate" or gap > 0.5, model.get("name")


def test_obstacles_leave_room_to_pass():
    track, rng = Track(), np.random.default_rng(3)
    for x, y, _, size in track.random_obstacles(rng, 40):
        i = track.nearest_index(x, y)
        _, lateral = track.to_local(track.s[i], x, y)
        free_side = track.width[i] / 2 + abs(lateral) - size * 0.66  # 0.66: sudut obstacle yang diputar
        assert free_side > 2.5, (x, y, size)


def test_pilot_follows_loop_phases():
    """Jalankan posisi ideal sepanjang loop: fase harus approach -> loop -> exit."""
    track, loop = Track(), config.LOOP
    pilot, r = StuntPilot(track), loop["radius"]
    phases = []
    for forward in np.linspace(-30, -0.1, 30):  # mendekat di tanah
        x, y, _ = track.point_at(loop["s"] + forward, -loop["lane_offset"])
        pilot.steer("loop", x, y, 0.0, 15.0, 0.1)
        phases.append(pilot.phase)
    for theta in np.linspace(0, 2 * math.pi, 80):  # berputar di dalam loop
        forward, z = r * math.sin(theta), r * (1 - math.cos(theta))
        x, y, _ = track.point_at(loop["s"] + forward)
        pilot.steer("loop", x, y, z, 15.0, 0.1)
        phases.append(pilot.phase)
    assert phases[0] == "approach" and "loop" in phases and phases[-1] == "exit"


def test_ghost_race_cars():
    """4 agent: tiap mobil beda bitmask (saling tembus), beda topic LiDAR, start di dalam trek."""
    world = ET.fromstring(build_world(obstacle_count=0, seed=1, agents=["a", "b", "c", "d"]))
    cars = [m for m in world.iter("model") if m.find("link/sensor") is not None]
    assert [c.get("name") for c in cars] == ["a", "b", "c", "d"]
    masks = [{int(b.text, 16) for b in c.iter("collide_bitmask")} for c in cars]
    assert all(len(m) == 1 for m in masks)
    assert sum(m.pop() for m in masks) == 0b1111  # bit berbeda -> AND antar mobil = 0
    assert len({c.find(".//sensor/topic").text for c in cars}) == 4
    track = Track()
    for c in cars:
        x, y = (float(v) for v in c.find("pose").text.split()[:2])
        i = track.nearest_index(x, y)
        _, lateral = track.to_local(track.s[i], x, y)
        assert abs(lateral) + 0.7 < track.width[i] / 2, c.get("name")


def test_scoreboard_order():
    import pytest
    pytest.importorskip("rclpy")  # hanya jalan di mesin ROS
    from rl_racer.scoreboard_node import standings
    state = {"a": (2, 50.0, 110.0), "b": (3, 48.0, 150.0), "c": (2, 49.0, 100.0), "d": (3, 45.0, 140.0)}
    assert standings(state, ["b"]) == ["b", "d", "c", "a"]


def test_finish_order_uses_sim_time():
    import pytest
    pytest.importorskip("rclpy")
    from rl_racer.scoreboard_node import standings
    state = {"lambat": (3, 50.0, 160.0), "cepat": (3, 45.0, 150.0)}
    assert standings(state, ["lambat", "cepat"]) == ["cepat", "lambat"]  # pesan "lambat" datang duluan


def test_policy_rejects_old_size_and_missing_file(tmp_path):
    import pytest
    from rl_racer.policy import Policy
    with pytest.raises(FileNotFoundError):
        Policy(tmp_path / "tidak_ada.npz")
    old = tmp_path / "old.npz"
    np.savez(old, w0=np.zeros((64, 39)), b0=np.zeros(64), w1=np.zeros((64, 64)), b1=np.zeros(64),
             w2=np.zeros((2, 64)), b2=np.zeros(2))
    with pytest.raises(ValueError, match="39 input"):
        Policy(old)


def test_impossible_obstacle_count_fails_fast():
    import pytest
    with pytest.raises(ValueError, match="Kurangi"):
        Track().random_obstacles(np.random.default_rng(0), 100)
