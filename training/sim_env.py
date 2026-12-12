"""Canonical 2D CPU simulator matching ITS Racer V1.5 (for evaluation and GPU parity tests)."""
import math
import sys
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src" / "its_racer") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "its_racer"))

from its_racer.circuit import load_track, place_boxes  # noqa: E402
from its_racer.driving import AIM, WHEELBASE  # noqa: E402
from its_racer.rl_driver import (  # noqa: E402
    BEAM_ANGLES,
    CAR_CIRCLES,
    CAR_RADIUS,
    CONTROL_DT,
    GRIP_ACCEL,
    LIDAR_MAX_RANGE,
    MAX_ACCEL,
    MAX_STEER_RATE,
    OBS_DIM,
    SAFE_GRIP_ACCEL,
    STEER_DELAY_STEPS,
    action_to_controls,
    make_observation,
)
from its_racer.settings import BOX_SLOTS  # noqa: E402

BEAMS = np.array(BEAM_ANGLES, dtype=np.float32)
BOX_SIZE = 1.3


def box_edges(x, y, yaw, size=BOX_SIZE):
    """Four edges of a square obstacle box as [x0, y0, x1, y1]."""
    h = size * 0.5
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in ((h, h), (-h, h), (-h, -h), (h, -h))]
    return np.array([[*corners[i], *corners[(i + 1) % 4]] for i in range(4)], dtype=np.float32)


def build_wall_segments(track_rows):
    """Build closed-loop left & right track wall segments matching world.py."""
    segs = []
    for side in ("left", "right"):
        pts = np.array([(r[f"{side}_x_m"], r[f"{side}_y_m"]) for r in track_rows[::2]], dtype=np.float32)
        pts[-1] = pts[0]
        segs.append(np.hstack([pts[:-1], pts[1:]]))
    return np.vstack(segs)


class V15RaceEnv(gym.Env):
    """2D V1.5 simulator with 20 Hz control, steering rate limit, and 37-ray front LiDAR."""

    def __init__(self, max_steps=6000, lidar_noise=0.03, max_speed=16.0, safe_grip=SAFE_GRIP_ACCEL,
                 adaptive_aim=True, steer_delay=STEER_DELAY_STEPS):
        self.steer_delay = int(steer_delay)
        self.steer_queue = deque([0.0] * self.steer_delay)
        self.raw_track = load_track()
        rows = self.raw_track[:-1]  # last row duplicates start
        self.s = np.array([r["s_m"] for r in rows], dtype=np.float32)
        self.xy = np.array([(r["x_m"], r["y_m"]) for r in rows], dtype=np.float32)
        self.yaw_arr = np.array([r["yaw_rad"] for r in rows], dtype=np.float32)
        self.width_arr = np.array([r["width_m"] for r in rows], dtype=np.float32)
        self.length = float(self.s[-1] + np.linalg.norm(self.xy[0] - self.xy[-1]))
        self.spacing = self.length / len(self.s)
        self.walls = build_wall_segments(self.raw_track)

        self.max_steps = int(max_steps)
        self.lidar_noise = float(lidar_noise)
        self.max_speed = float(max_speed)
        self.safe_grip = float(safe_grip)
        self.adaptive_aim = bool(adaptive_aim)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.steer = 0.0
        self.speed = 0.0
        self.index = 0
        self.steps = 0
        self.last_action = np.zeros(2, dtype=np.float32)
        self.boxes = []
        self.segments = self.walls

    def _index_at(self, s):
        return int(round((s % self.length) / self.spacing)) % len(self.s)

    def _nearest_index(self, x, y, hint=None, window=30):
        if hint is None:
            candidates = np.arange(len(self.s))
        else:
            candidates = np.arange(hint - window, hint + window + 1) % len(self.s)
        d = np.sum((self.xy[candidates] - (x, y)) ** 2, axis=1)
        return int(candidates[np.argmin(d)])

    def _point_at(self, s, lateral=0.0):
        i = self._index_at(s)
        yaw = float(self.yaw_arr[i])
        x, y = float(self.xy[i, 0]), float(self.xy[i, 1])
        return x - lateral * math.sin(yaw), y + lateral * math.cos(yaw), yaw

    def _progress(self, i_old, i_new):
        n = len(self.s)
        step = (i_new - i_old + n // 2) % n - n // 2
        return step * self.spacing

    def corridor_center(self):
        ax = self.x + AIM * math.cos(self.yaw)
        ay = self.y + AIM * math.sin(self.yaw)
        ci = self._nearest_index(ax, ay, hint=self.index, window=30)
        cx, cy = float(self.xy[ci, 0]), float(self.xy[ci, 1])
        return -(cx - self.x) * math.sin(self.yaw) + (cy - self.y) * math.cos(self.yaw)

    def nearby_segments(self, radius):
        mid = (self.segments[:, :2] + self.segments[:, 2:]) * 0.5
        near = np.sum((mid - (self.x, self.y)) ** 2, axis=1) < radius * radius
        return self.segments[near]

    def lidar(self):
        seg = self.nearby_segments(LIDAR_MAX_RANGE + 2.0)
        angles = self.yaw + BEAMS
        d = np.stack([np.cos(angles), np.sin(angles)], axis=1)[:, None, :]
        p, e = seg[None, :, :2], (seg[:, 2:] - seg[:, :2])[None]
        w = p - (self.x, self.y)
        denom = d[..., 0] * e[..., 1] - d[..., 1] * e[..., 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[..., 0] * e[..., 1] - w[..., 1] * e[..., 0]) / denom
            u = (w[..., 0] * d[..., 1] - w[..., 1] * d[..., 0]) / denom
        hit = (np.abs(denom) >= 1e-9) & (t > 0.0) & (u >= 0.0) & (u <= 1.0)
        ranges = np.where(hit, t, LIDAR_MAX_RANGE).min(axis=1, initial=LIDAR_MAX_RANGE)
        return np.clip(ranges, 0.0, LIDAR_MAX_RANGE).astype(np.float32)

    def crashed(self):
        seg = self.nearby_segments(5.0)
        if len(seg) == 0:
            return False
        p, e = seg[:, :2], seg[:, 2:] - seg[:, :2]
        ee = np.sum(e * e, axis=1)
        for offset in CAR_CIRCLES:
            c = np.array([self.x + offset * math.cos(self.yaw), self.y + offset * math.sin(self.yaw)], dtype=np.float32)
            u = np.clip(np.sum((c - p) * e, axis=1) / ee, 0.0, 1.0)
            gap = np.linalg.norm(p + u[:, None] * e - c, axis=1)
            if gap.min() < CAR_RADIUS:
                return True
        return False

    def observe(self, clean_ranges=None):
        ranges = self.lidar() if clean_ranges is None else clean_ranges.copy()
        if self.lidar_noise > 0.0:
            ranges = ranges + self.np_random.normal(0.0, self.lidar_noise, len(BEAMS)).astype(np.float32)
        return make_observation(ranges, self.corridor_center(), self.steer, self.speed,
                                self.last_action, max_speed=self.max_speed)

    def reset(self, seed=None, options=None, boxes=None, start_line=False):
        super().reset(seed=seed)
        box_seed = int(seed) if seed is not None else int(self.np_random.integers(0, 1_000_000))
        box_count = int(self.np_random.integers(0, len(BOX_SLOTS), endpoint=True)) if boxes is None else int(boxes)
        self.boxes = place_boxes(self.raw_track, BOX_SLOTS, box_count, box_seed)
        if self.boxes:
            box_segs = [box_edges(b["x"], b["y"], b["yaw"], BOX_SIZE) for b in self.boxes]
            self.segments = np.vstack([self.walls, *box_segs])
        else:
            self.segments = self.walls

        if start_line:
            self.x = float(self.raw_track[0]["x_m"])
            self.y = float(self.raw_track[0]["y_m"])
            self.yaw = float(self.raw_track[0]["yaw_rad"])
            self.speed = 0.0
        else:
            rng = self.np_random
            while True:
                s = float(rng.uniform(0.0, self.length))
                x, y, yaw = self._point_at(s, float(rng.uniform(-1.0, 1.0)))
                self.x, self.y, self.yaw = x, y, yaw + float(rng.uniform(-0.15, 0.15))
                if self.lidar().min() > 2.0:
                    break
            self.speed = float(rng.uniform(0.0, 8.0))

        self.steer = 0.0
        self.steer_queue = deque([0.0] * self.steer_delay)
        self.index = self._nearest_index(self.x, self.y)
        self.last_action = np.zeros(2, dtype=np.float32)
        self.steps = 0
        return self.observe(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        prev_steer = self.steer
        center = self.corridor_center()
        desired_steer, target_speed, _ = action_to_controls(
            action, center, max_speed=self.max_speed, speed=self.speed, adaptive_aim=self.adaptive_aim,
        )

        dt = CONTROL_DT
        max_ds = MAX_STEER_RATE * dt
        max_dv = MAX_ACCEL * dt
        self.speed += float(np.clip(target_speed - self.speed, -max_dv, max_dv))
        max_steer_grip = math.atan(WHEELBASE * self.safe_grip / max(self.speed, 0.5) ** 2)
        desired_steer = max(-max_steer_grip, min(max_steer_grip, desired_steer))
        self.steer += float(np.clip(desired_steer - self.steer, -max_ds, max_ds))
        self.steer = max(-max_steer_grip, min(max_steer_grip, self.steer))

        # self.steer is the command (what the driver observes); the wheels act on it
        # steer_delay control steps later, as measured in Gazebo.
        self.steer_queue.append(self.steer)
        applied_steer = self.steer_queue.popleft()
        curvature = math.tan(applied_steer) / WHEELBASE
        self.yaw += self.speed * curvature * dt
        self.x += self.speed * math.cos(self.yaw) * dt
        self.y += self.speed * math.sin(self.yaw) * dt

        new_index = self._nearest_index(self.x, self.y, hint=self.index)
        progress = self._progress(self.index, new_index)
        self.index = new_index

        crashed = self.crashed()
        clean_ranges = self.lidar()
        min_lidar = float(clean_ranges.min())
        clearance_pen = 0.08 * max(0.0, 1.15 - min_lidar)
        smooth_pen = (
            2.0 * abs(self.steer - prev_steer)
            + 0.02 * abs(float(action[0] - self.last_action[0]))
            + 0.005 * abs(float(action[1] - self.last_action[1]))
        )
        reward = 0.15 * progress - 0.025 - clearance_pen - smooth_pen - (25.0 if crashed else 0.0)

        self.last_action = action
        self.steps += 1
        truncated = self.steps >= self.max_steps
        obs = self.observe(clean_ranges=clean_ranges)
        return obs, float(reward), crashed, truncated, {"progress": progress, "min_lidar": min_lidar}
