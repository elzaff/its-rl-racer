"""Otak mobil: ubah bacaan sensor jadi aksi.

File ini dipakai di DUA tempat, supaya input/output policy selalu sama:
  - race_env.py   (training di simulator 2D)
  - driver_node.py (menyetir di Gazebo)

Hasil training disimpan sebagai policy.npz (bobot jaringan saraf) dan dijalankan
pakai numpy saja, jadi ROS tidak perlu install PyTorch.
"""
from pathlib import Path

import numpy as np

from rl_racer import config

POLICY_PATH = Path(__file__).with_name("policy.npz")


def make_observation(ranges, speed, last_action):
    """Input policy: 36 jarak LiDAR + kecepatan + aksi sebelumnya (39 angka, skala 0..1 / -1..1)."""
    ranges = np.clip(np.nan_to_num(ranges, nan=config.LIDAR_MAX_RANGE, posinf=config.LIDAR_MAX_RANGE),
                     0.0, config.LIDAR_MAX_RANGE)
    return np.concatenate([ranges / config.LIDAR_MAX_RANGE,
                           [speed / config.MAX_SPEED],
                           last_action]).astype(np.float32)


def action_to_command(action):
    """Output policy (2 angka -1..1) -> (sudut setir rad, kecepatan m/s)."""
    steer = float(np.clip(action[0], -1, 1)) * config.MAX_STEER
    speed = (float(np.clip(action[1], -1, 1)) + 1) / 2 * config.MAX_SPEED
    return steer, speed


class Policy:
    """Jaringan saraf kecil: 39 -> 64 -> 64 -> 2, aktivasi tanh (sama seperti PPO di training)."""

    def __init__(self, path=POLICY_PATH):
        weights = np.load(path)
        self.layers = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(3)]

    def __call__(self, observation):
        h = observation
        for i, (w, b) in enumerate(self.layers):
            h = w @ h + b
            if i < 2:
                h = np.tanh(h)
        return np.clip(h, -1, 1)
