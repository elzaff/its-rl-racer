"""Bukti simulator GPU (gpu_env.py) = simulator acuan (race_env.py).

Ambil ribuan keadaan mobil dari race_env (termasuk di depan loop & ramp, pelan dan kencang),
salin tiap keadaan ke gpu_env, jalankan SATU langkah dengan aksi yang sama di keduanya,
lalu bandingkan observasi, reward, dan tabrakan.

    python -m pytest src/rl_racer/test/test_gpu_env.py
"""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_racer import config  # noqa: E402
from rl_racer.gpu_env import EVENT_NAMES, ZONE_IDS, GpuRaceEnv  # noqa: E402
from rl_racer.race_env import RaceEnv  # noqa: E402
from rl_racer.track import STUNTS  # noqa: E402


def sample_states(count, seed=0):
    """Keadaan (env sebelum melangkah, aksi) dari mobil yang disetir kasar + acak."""
    env, rng, out = RaceEnv(lidar_noise=0.0), np.random.default_rng(seed), []
    episode = 0
    while len(out) < count:
        env.reset(seed=seed * 1000 + episode)
        episode += 1
        if episode % 2 == 0:  # taruh mobil sebelum loop/ramp dengan kecepatan acak
            name = "loop" if episode % 4 else "ramp"
            env.x, env.y, env.yaw = env.track.point_at(STUNTS[name]["s"] - STUNTS[name]["start"] - 3, -1.7)
            env.index, env.speed = env.track.nearest_index(env.x, env.y), rng.uniform(8, 16)
            speed_cmd = env.speed / config.MAX_SPEED * 2 - 1  # tahan kecepatan itu
        else:
            speed_cmd = rng.uniform(-1, 1)
        for _ in range(80):
            # setir ke garis tengah 8 m di depan + gangguan acak
            tx, ty, _ = env.track.point_at(env.track.s[env.index] + 8)
            heading = math.atan2(ty - env.y, tx - env.x) - env.yaw
            heading = (heading + math.pi) % (2 * math.pi) - math.pi
            action = np.array([np.clip(2 * heading + rng.normal(0, 0.3), -1, 1),
                               np.clip(speed_cmd + rng.normal(0, 0.2), -1, 1)], np.float32)
            out.append((copy.deepcopy(env), action))
            _, _, crashed, truncated, _ = env.step(action)
            if crashed or truncated or len(out) >= count:
                break
    return out


def test_one_step_matches_cpu_reference():
    states = sample_states(3000)
    gpu = GpuRaceEnv(len(states), device="cpu", lidar_noise=0.0, layouts=4)
    for i, (env, _) in enumerate(states):
        gpu.load_from_cpu(i, env)
    actions = torch.tensor(np.stack([a for _, a in states]))
    _, reward, crashed, _, final_obs, info = gpu.step(actions)

    obs_err, bad_crash, bad_reward, bad_event, events = [], 0, 0, 0, []
    for i, (env, action) in enumerate(states):
        obs, r, c, _, cpu_info = env.step(action)
        obs_err.append(np.abs(obs - final_obs[i].numpy()).max())
        bad_crash += c != bool(crashed[i])
        bad_reward += abs(r - float(reward[i])) > 1e-3
        bad_event += cpu_info["event"] != EVENT_NAMES.get(int(info["event"][i]))
        if cpu_info["event"]:
            events.append(cpu_info["event"])
    obs_err = np.array(obs_err)
    print(f"{len(states)} keadaan, kejadian stunt {sorted(set(events))} ({len(events)}x); "
          f"obs error maks {obs_err.max():.2e}, beda tabrakan {bad_crash}, beda reward {bad_reward}")
    assert len(set(events)) == 4, "sampel harus berisi loop & lompatan, berhasil & gagal"
    assert np.mean(obs_err < 1e-3) > 0.999
    assert bad_crash == 0 and bad_reward == 0 and bad_event == 0


def test_reset_and_rollout_runs():
    gpu = GpuRaceEnv(64, device="cpu", layouts=8)
    obs = gpu.reset()
    assert obs.shape == (64, 43) and torch.isfinite(obs).all()
    assert (gpu.stunt_id(gpu.track_s[gpu.index]) == 0).all()
    for _ in range(50):
        obs, reward, crashed, truncated, _, _ = gpu.step(torch.rand(64, 2) * 2 - 1)
    assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
    assert set(ZONE_IDS.values()) == {1, 2}
    assert obs[:, :36].max() <= 1.0 and config.MAX_SPEED > 0
