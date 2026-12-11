"""Simulator 2D sederhana untuk TRAINING reinforcement learning.

Kenapa tidak training langsung di Gazebo? Gazebo lambat (real-time), sedangkan
simulator 2D ini bisa ribuan langkah per detik, jadi bisa jalan di Colab/laptop.
Policy hasilnya lalu dipakai di Gazebo lewat driver_node.py.

Yang disimulasikan:
  - mobil: model sepeda (bicycle model) + batas percepatan + batas grip ban
  - LiDAR: 36 sinar ke dinding trek dan obstacle
  - obstacle: ukuran, posisi, putaran acak tiap episode, kadang berpasangan (slalom)
  - zona stunt: setir otomatis mengikuti jalur (seperti autopilot di Gazebo),
    kecepatan tetap dari policy. Loop gagal kalau terlalu pelan, lompatan ramp gagal
    kalau tidak melewati celah (rumus di stunts.py).
"""
import math

import gymnasium as gym
import numpy as np

from rl_racer import config, stunts
from rl_racer.policy import action_to_command, make_observation
from rl_racer.track import STUNTS, Track

BEAMS = np.array(config.BEAM_ANGLES)


class RaceEnv(gym.Env):
    def __init__(self, obstacle_count=(5, 15), max_steps=1500, lidar_noise=0.03):
        self.track = Track()
        self.walls = self.track.wall_segments()
        self.obstacle_count = obstacle_count
        self.max_steps = max_steps
        self.lidar_noise = lidar_noise
        n_obs = len(BEAMS) + 3 + 4  # LiDAR + kecepatan + aksi sebelumnya + rambu stunt
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (n_obs,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    # ---------------- API Gymnasium ----------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        count = rng.integers(self.obstacle_count[0], self.obstacle_count[1], endpoint=True)
        self.obstacles = self.track.random_obstacles(rng, count)
        self.segments = np.vstack([self.walls] + [box_edges(*o) for o in self.obstacles])

        while True:  # cari posisi awal acak yang tidak terlalu dekat obstacle
            s = rng.uniform(0, self.track.length)
            if self.track.stunt_at(s):
                continue
            x, y, yaw = self.track.point_at(s, rng.uniform(-1.0, 1.0))
            self.x, self.y, self.yaw = x, y, yaw + rng.uniform(-0.2, 0.2)
            if self.lidar().min() > 2.0:
                break
        self.speed = rng.uniform(0.0, 8.0)
        self.index = self.track.nearest_index(self.x, self.y)
        self.zone, self.zone_s = None, 0.0   # zona stunt yang sedang dilewati
        self.last_action = np.zeros(2, np.float32)
        self.steps = 0
        return self.observe(), {}

    def step(self, action):
        action = np.clip(action, -1, 1).astype(np.float32)
        steer, target_speed = action_to_command(action)
        dt = config.CONTROL_DT
        self.speed += np.clip(target_speed - self.speed, -config.MAX_ACCEL * dt, config.MAX_ACCEL * dt)

        # 1) gerakkan mobil: di zona stunt ikut jalur, di luar zona pakai setir policy
        event, failed = None, False
        if self.zone:
            event, failed = self.drive_stunt(dt)
        else:
            self.drive_normal(steer, dt)
        new_index = self.track.nearest_index(self.x, self.y, hint=self.index)
        if not self.zone and self.track.stunt_at(self.track.s[new_index]):
            self.zone, self.zone_s = self.track.stunt_at(self.track.s[new_index]), float(self.track.s[new_index])

        # 2) hitung reward: maju = untung, nabrak/gagal stunt = rugi besar
        progress = self.track.progress(self.index, new_index)
        self.index = new_index
        crashed = failed or (not self.zone and self.crashed())
        reward = 0.1 * progress - 0.05 * abs(action[0] - self.last_action[0])
        if crashed:
            reward -= 10.0

        self.last_action = action
        self.steps += 1
        truncated = self.steps >= self.max_steps
        return self.observe(), float(reward), crashed, truncated, {"progress": progress, "event": event}

    # ---------------- bagian-bagian ----------------
    def observe(self):
        ranges = self.lidar() + self.np_random.normal(0, self.lidar_noise, len(BEAMS))
        stunt = self.track.stunt_features(self.track.s[self.index])
        return make_observation(ranges, self.speed, self.last_action, stunt)

    def drive_normal(self, steer, dt):
        curvature = math.tan(steer) / config.WHEELBASE_REAL
        max_curvature = config.GRIP_ACCEL / max(self.speed, 0.1) ** 2  # ban selip kalau terlalu kencang
        curvature = float(np.clip(curvature, -max_curvature, max_curvature))
        self.yaw += self.speed * curvature * dt
        self.x += self.speed * math.cos(self.yaw) * dt
        self.y += self.speed * math.sin(self.yaw) * dt

    def drive_stunt(self, dt):
        """Maju di jalur stunt. Kembalikan (kejadian, gagal?)."""
        stunt = STUNTS[self.zone]
        before, after = self.zone_s - stunt["s"], self.zone_s - stunt["s"] + self.speed * dt
        event, failed = None, False
        if self.zone == "loop" and before < 0 <= after:  # masuk loop
            if stunts.loop_passes(self.speed):
                self.speed *= config.LOOP["speed_kept"]
                event = "loop berhasil"
            else:
                event, failed = "loop gagal (terlalu pelan)", True
        takeoff = stunts.ramp_geometry()["takeoff"]
        if self.zone == "ramp" and before < takeoff <= after:  # lepas dari ujung ramp
            landing = stunts.ramp_landing(self.speed)
            if landing is None:
                event, failed = "lompat gagal (jatuh di celah)", True
            else:
                event, after = "lompat berhasil", landing

        name = self.zone
        self.zone_s = stunt["s"] + after
        self.x, self.y, self.yaw = self.track.point_at(self.zone_s, stunts.lane_lateral(name, after))
        if after > stunt["end"]:
            self.zone = None  # keluar zona, setir kembali ke policy
        return event, failed

    def nearby_segments(self, radius):
        mid = (self.segments[:, :2] + self.segments[:, 2:]) / 2
        near = np.sum((mid - (self.x, self.y)) ** 2, axis=1) < radius ** 2
        return self.segments[near]

    def lidar(self):
        """Jarak tiap sinar LiDAR ke garis terdekat (rumus potong garis-sinar)."""
        seg = self.nearby_segments(config.LIDAR_MAX_RANGE + 2)
        angles = self.yaw + BEAMS
        d = np.stack([np.cos(angles), np.sin(angles)], axis=1)[:, None, :]   # arah sinar
        p, e = seg[None, :, :2], (seg[:, 2:] - seg[:, :2])[None]             # awal & arah garis
        w = p - (self.x, self.y)
        denom = d[..., 0] * e[..., 1] - d[..., 1] * e[..., 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[..., 0] * e[..., 1] - w[..., 1] * e[..., 0]) / denom     # jarak sepanjang sinar
            u = (w[..., 0] * d[..., 1] - w[..., 1] * d[..., 0]) / denom     # posisi di garis (0..1)
        hit = (t > 0) & (u >= 0) & (u <= 1)
        ranges = np.where(hit, t, np.inf).min(axis=1, initial=np.inf)
        return np.minimum(ranges, config.LIDAR_MAX_RANGE)

    def crashed(self):
        """Tabrakan kalau salah satu lingkaran badan mobil menyentuh garis dinding/obstacle."""
        seg = self.nearby_segments(5.0)
        if len(seg) == 0:
            return False
        p, e = seg[:, :2], seg[:, 2:] - seg[:, :2]
        for offset in config.CAR_CIRCLES:
            c = np.array([self.x + offset * math.cos(self.yaw), self.y + offset * math.sin(self.yaw)])
            u = np.clip(np.sum((c - p) * e, axis=1) / np.sum(e * e, axis=1), 0, 1)
            gap = np.linalg.norm(p + u[:, None] * e - c, axis=1)
            if gap.min() < config.CAR_RADIUS:
                return True
        return False


def box_edges(x, y, yaw, size):
    """4 sisi obstacle (persegi, lebar `size`) sebagai garis [x0, y0, x1, y1]."""
    h = size / 2
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in ((h, h), (-h, h), (-h, -h), (h, -h))]
    return np.array([[*corners[i], *corners[(i + 1) % 4]] for i in range(4)])
