"""Batched PyTorch GPU/CPU simulator mirroring V15RaceEnv for fast PPO training."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = Path(__file__).resolve().parent
if str(ROOT / "src" / "its_racer") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "its_racer"))
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from its_racer.circuit import load_track, place_boxes  # noqa: E402
from its_racer.driving import AIM, MAX_STEERING, WHEELBASE  # noqa: E402
from its_racer.rl_driver import (  # noqa: E402
    BEAM_ANGLES,
    CAR_CIRCLES,
    CAR_RADIUS,
    CONTROL_DT,
    GRIP_ACCEL,
    LIDAR_MAX_RANGE,
    LOOKAHEAD_TIME,
    MAX_ACCEL,
    MAX_OFFSET,
    MAX_STEER_RATE,
    MIN_SPEED,
    OBS_DIM,
    SAFE_GRIP_ACCEL,
    STEER_DELAY_STEPS,
)
from its_racer.settings import BOX_SLOTS  # noqa: E402
from sim_env import BOX_SIZE, box_edges, build_wall_segments  # noqa: E402

DUMMY_SEG = np.array([1e5, 1e5, 1e5 + 1.0, 1e5], dtype=np.float32)


def _build_wall_table(track_xy, walls, radius):
    mid = (walls[:, :2] + walls[:, 2:]) * 0.5
    lists = []
    max_k = 1
    r2 = radius * radius
    for p in track_xy:
        near = walls[np.sum((mid - p) ** 2, axis=1) < r2]
        lists.append(near)
        if len(near) > max_k:
            max_k = len(near)
    table = np.broadcast_to(DUMMY_SEG, (len(track_xy), max_k, 4)).copy()
    for i, near in enumerate(lists):
        if len(near):
            table[i, :len(near)] = near
    return torch.from_numpy(table)


class V15RaceEnvGPU:
    """Batched PyTorch simulator with exact V15RaceEnv kinematics and rewards."""

    def __init__(self, num_envs=128, max_steps=6000, lidar_noise=0.03,
                 device="cuda", seed=0, pool_size=1024,
                 max_speed=16.0, safe_grip=SAFE_GRIP_ACCEL, domain_rand=False, center_noise=0.20,
                 adaptive_aim=True, steer_delay=STEER_DELAY_STEPS):
        self.steer_delay = int(steer_delay)
        self.num_envs = int(num_envs)
        self.max_steps = int(max_steps)
        self.lidar_noise = float(lidar_noise)
        self.max_speed = float(max_speed)
        self.safe_grip = float(safe_grip)
        self.domain_rand = bool(domain_rand)
        self.center_noise = float(center_noise)
        self.adaptive_aim = bool(adaptive_aim)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.torch_gen = torch.Generator(device=self.device)
        self.torch_gen.manual_seed(int(seed))

        self.raw_track = load_track()
        rows = self.raw_track[:-1]
        self.n_pts = len(rows)
        s_np = np.array([r["s_m"] for r in rows], dtype=np.float32)
        xy_np = np.array([(r["x_m"], r["y_m"]) for r in rows], dtype=np.float32)
        yaw_np = np.array([r["yaw_rad"] for r in rows], dtype=np.float32)
        self.width_np = np.array([r["width_m"] for r in rows], dtype=np.float32)
        self.track_length = float(s_np[-1] + np.linalg.norm(xy_np[0] - xy_np[-1]))
        self.spacing = self.track_length / self.n_pts

        self.track_x = torch.tensor(xy_np[:, 0], dtype=torch.float32, device=self.device)
        self.track_y = torch.tensor(xy_np[:, 1], dtype=torch.float32, device=self.device)
        self.track_yaw = torch.tensor(yaw_np, dtype=torch.float32, device=self.device)
        self.beams = torch.tensor(BEAM_ANGLES, dtype=torch.float32, device=self.device)
        self.window_offsets = torch.arange(-30, 31, dtype=torch.long, device=self.device)

        walls = build_wall_segments(self.raw_track)
        self.wall_table = _build_wall_table(xy_np, walls, LIDAR_MAX_RANGE + 8.0).to(self.device)
        self.crash_wall_table = _build_wall_table(xy_np, walls, 11.0).to(self.device)

        self.max_obs_segs = len(BOX_SLOTS) * 4
        self.obs_dim = OBS_DIM
        self.pool_size = int(pool_size)
        self.obs_pool = None
        if self.pool_size > 0:
            self.refresh_obstacles(self.pool_size)

        B = self.num_envs
        self.x = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.y = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.yaw = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.steer = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.speed = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.index = torch.zeros(B, dtype=torch.long, device=self.device)
        self.last_action = torch.zeros((B, 2), dtype=torch.float32, device=self.device)
        self.steps = torch.zeros(B, dtype=torch.long, device=self.device)
        self.env_grip = torch.full((B,), self.safe_grip, dtype=torch.float32, device=self.device)
        self.env_accel = torch.full((B,), MAX_ACCEL, dtype=torch.float32, device=self.device)
        # Steering command history: column d holds the command from d steps ago.
        self.steer_hist = torch.zeros((B, self.steer_delay + 2), dtype=torch.float32, device=self.device)
        self.env_delay = torch.full((B,), self.steer_delay, dtype=torch.long, device=self.device)
        self.obs_seg = torch.tensor(DUMMY_SEG, device=self.device).view(1, 1, 4).expand(B, self.max_obs_segs, 4).clone()

    def _random_boxes(self, count):
        """Domain-randomized boxes: >=25 m apart, away from start/ramp, wider lateral range."""
        placed = []
        attempts = 0
        while len(placed) < count and attempts < 200:
            attempts += 1
            s = float(self.rng.uniform(30.0, self.track_length - 25.0))
            if abs(s - 566.0) <= 25.0:
                continue
            if any(min(abs(s - p), self.track_length - abs(s - p)) < 25.0 for p in placed):
                continue
            placed.append(s)
        boxes = []
        for s in placed:
            idx = int(round((s % self.track_length) / self.spacing)) % self.n_pts
            row = self.raw_track[idx]
            offset = float(self.rng.uniform(-1.2, 1.2))
            yaw = float(row["yaw_rad"])
            boxes.append(dict(
                x=float(row["x_m"]) - offset * math.sin(yaw),
                y=float(row["y_m"]) + offset * math.cos(yaw),
                yaw=yaw,
            ))
        return boxes

    def refresh_obstacles(self, pool_size=None):
        if pool_size is None:
            pool_size = self.pool_size
        pool = np.broadcast_to(DUMMY_SEG, (pool_size, self.max_obs_segs, 4)).copy()
        for i in range(pool_size):
            count = int(self.rng.integers(0, len(BOX_SLOTS), endpoint=True))
            if count == 0:
                continue
            if i % 2 == 0:
                boxes = place_boxes(self.raw_track, BOX_SLOTS, count, int(self.rng.integers(0, 10_000_000)))
            else:
                boxes = self._random_boxes(count)
            if boxes:
                segs = np.vstack([box_edges(b["x"], b["y"], b["yaw"], BOX_SIZE) for b in boxes]).astype(np.float32)
                n = min(len(segs), self.max_obs_segs)
                pool[i, :n] = segs[:n]
        self.obs_pool = torch.from_numpy(pool).to(self.device)

    def _rand(self, shape):
        return torch.rand(shape, device=self.device, generator=self.torch_gen, dtype=torch.float32)

    def _index_at(self, s):
        return torch.round(torch.remainder(s, self.track_length) / self.spacing).long() % self.n_pts

    def _nearest_index(self, x, y, hint=None):
        if hint is None:
            dx = self.track_x[None, :] - x[:, None]
            dy = self.track_y[None, :] - y[:, None]
            return torch.argmin(dx * dx + dy * dy, dim=1)
        candidates = (hint[:, None] + self.window_offsets[None, :]) % self.n_pts
        dx = self.track_x[candidates] - x[:, None]
        dy = self.track_y[candidates] - y[:, None]
        best = torch.argmin(dx * dx + dy * dy, dim=1)
        return candidates[torch.arange(len(x), device=self.device), best]

    def _point_at(self, s, lateral):
        i = self._index_at(s)
        yaw = self.track_yaw[i]
        x = self.track_x[i] - lateral * torch.sin(yaw)
        y = self.track_y[i] + lateral * torch.cos(yaw)
        return x, y, yaw

    def corridor_center(self, env_ids=None):
        if env_ids is None:
            idx, x, y, yaw = self.index, self.x, self.y, self.yaw
        else:
            idx, x, y, yaw = self.index[env_ids], self.x[env_ids], self.y[env_ids], self.yaw[env_ids]
        ax = x + AIM * torch.cos(yaw)
        ay = y + AIM * torch.sin(yaw)
        ci = self._nearest_index(ax, ay, hint=idx)
        cx, cy = self.track_x[ci], self.track_y[ci]
        return -(cx - x) * torch.sin(yaw) + (cy - y) * torch.cos(yaw)

    def _lidar_at(self, idx, x, y, yaw, obs):
        seg = torch.cat([self.wall_table[idx], obs], dim=1)
        angles = yaw[:, None] + self.beams[None, :]
        dx = torch.cos(angles)[:, :, None]
        dy = torch.sin(angles)[:, :, None]

        px = seg[:, None, :, 0]
        py = seg[:, None, :, 1]
        ex = seg[:, None, :, 2] - px
        ey = seg[:, None, :, 3] - py
        wx = px - x[:, None, None]
        wy = py - y[:, None, None]

        denom = dx * ey - dy * ex
        valid = denom.abs() >= 1e-9
        safe_denom = torch.where(valid, denom, torch.ones_like(denom))
        t = (wx * ey - wy * ex) / safe_denom
        u = (wx * dy - wy * dx) / safe_denom
        hit = valid & (t > 0.0) & (u >= 0.0) & (u <= 1.0)
        ranges = torch.where(hit, t, LIDAR_MAX_RANGE).amin(dim=2)
        return torch.clamp(ranges, 0.0, LIDAR_MAX_RANGE)

    def lidar(self, env_ids=None):
        if env_ids is None:
            return self._lidar_at(self.index, self.x, self.y, self.yaw, self.obs_seg)
        return self._lidar_at(self.index[env_ids], self.x[env_ids], self.y[env_ids],
                              self.yaw[env_ids], self.obs_seg[env_ids])

    def crashed(self, env_ids=None):
        if env_ids is None:
            idx, x, y, yaw, obs = self.index, self.x, self.y, self.yaw, self.obs_seg
        else:
            idx, x, y, yaw, obs = (self.index[env_ids], self.x[env_ids], self.y[env_ids],
                                   self.yaw[env_ids], self.obs_seg[env_ids])
        seg = torch.cat([self.crash_wall_table[idx], obs], dim=1)
        px = seg[:, :, 0]
        py = seg[:, :, 1]
        ex = seg[:, :, 2] - px
        ey = seg[:, :, 3] - py
        ee = ex * ex + ey * ey
        cos_y = torch.cos(yaw)
        sin_y = torch.sin(yaw)
        r2 = CAR_RADIUS * CAR_RADIUS
        hit = torch.zeros(len(x), dtype=torch.bool, device=self.device)
        for offset in CAR_CIRCLES:
            cx = x + offset * cos_y
            cy = y + offset * sin_y
            u = torch.clamp(((cx[:, None] - px) * ex + (cy[:, None] - py) * ey) / ee, 0.0, 1.0)
            dx_c = px + u * ex - cx[:, None]
            dy_c = py + u * ey - cy[:, None]
            hit |= (dx_c * dx_c + dy_c * dy_c).amin(dim=1) < r2
        return hit

    def observe(self, env_ids=None, clean_ranges=None):
        if env_ids is None:
            steer, speed, last_act = self.steer, self.speed, self.last_action
        else:
            steer, speed, last_act = self.steer[env_ids], self.speed[env_ids], self.last_action[env_ids]

        ranges = self.lidar(env_ids) if clean_ranges is None else clean_ranges.clone()
        if self.lidar_noise > 0.0:
            noise = torch.randn(ranges.shape, device=self.device, generator=self.torch_gen, dtype=torch.float32)
            ranges = ranges + noise * self.lidar_noise
        ranges = torch.clamp(ranges, 0.0, LIDAR_MAX_RANGE) / LIDAR_MAX_RANGE

        center = self.corridor_center(env_ids)
        if self.domain_rand and self.center_noise > 0.0:
            c_noise = torch.randn(center.shape, device=self.device, generator=self.torch_gen, dtype=torch.float32)
            center = center + c_noise * self.center_noise
        center_norm = torch.clamp(center / 5.0, -1.0, 1.0)[:, None]
        steer_norm = torch.clamp(steer / MAX_STEERING, -1.0, 1.0)[:, None]
        speed_norm = torch.clamp(speed / self.max_speed, 0.0, 1.0)[:, None]
        return torch.cat([ranges, center_norm, steer_norm, speed_norm, last_act], dim=-1)

    def reset(self):
        self.reset_envs(torch.arange(self.num_envs, device=self.device))
        return self.observe()

    def reset_envs(self, env_ids):
        m = len(env_ids)
        if m == 0:
            return
        if self.obs_pool is not None:
            pool_idx = torch.randint(0, len(self.obs_pool), (m,), device=self.device, generator=self.torch_gen)
            self.obs_seg[env_ids] = self.obs_pool[pool_idx]

        obs_sub = self.obs_seg[env_ids]
        accepted = torch.zeros(m, dtype=torch.bool, device=self.device)
        xs = torch.zeros(m, dtype=torch.float32, device=self.device)
        ys = torch.zeros(m, dtype=torch.float32, device=self.device)
        yaws = torch.zeros(m, dtype=torch.float32, device=self.device)
        idxs = torch.zeros(m, dtype=torch.long, device=self.device)

        for _ in range(30):
            rem = (~accepted).nonzero(as_tuple=False).squeeze(-1)
            if len(rem) == 0:
                break
            k = len(rem)
            s = self._rand((k,)) * self.track_length
            lat = self._rand((k,)) * 2.0 - 1.0
            cx, cy, cyaw = self._point_at(s, lat)
            cyaw = cyaw + (self._rand((k,)) * 0.30 - 0.15)
            hint_i = self._index_at(s)
            min_r = self._lidar_at(hint_i, cx, cy, cyaw, obs_sub[rem]).amin(dim=1)
            ok = min_r > 2.0
            if ok.any():
                win = rem[ok]
                xs[win], ys[win], yaws[win] = cx[ok], cy[ok], cyaw[ok]
                idxs[win] = self._nearest_index(cx[ok], cy[ok], hint=hint_i[ok])
                accepted[win] = True

        if not accepted.all():
            rem = (~accepted).nonzero(as_tuple=False).squeeze(-1)
            s = torch.zeros(len(rem), device=self.device)
            cx, cy, cyaw = self._point_at(s, torch.zeros_like(s))
            xs[rem], ys[rem], yaws[rem] = cx, cy, cyaw
            idxs[rem] = self._nearest_index(cx, cy, hint=self._index_at(s))

        self.x[env_ids] = xs
        self.y[env_ids] = ys
        self.yaw[env_ids] = yaws
        self.steer[env_ids] = 0.0
        self.steer_hist[env_ids] = 0.0
        self.speed[env_ids] = self._rand((m,)) * 8.0
        self.index[env_ids] = idxs
        self.last_action[env_ids] = 0.0
        self.steps[env_ids] = 0
        if self.domain_rand:
            self.env_grip[env_ids] = max(2.5, self.safe_grip - 0.5) + self._rand((m,)) * 1.0
            self.env_accel[env_ids] = 2.6 + self._rand((m,)) * 0.6
            # delay in [d-1, d+1] steps so the policy tolerates small timing differences
            lo = max(0, self.steer_delay - 1)
            self.env_delay[env_ids] = torch.randint(lo, self.steer_delay + 2, (m,), device=self.device,
                                                    generator=self.torch_gen)
        else:
            self.env_grip[env_ids] = self.safe_grip
            self.env_accel[env_ids] = MAX_ACCEL
            self.env_delay[env_ids] = self.steer_delay

    def step(self, action):
        action = torch.clamp(action, -1.0, 1.0)
        prev_steer = self.steer
        center = self.corridor_center()
        target = center + action[:, 0] * MAX_OFFSET
        lookahead = torch.clamp(self.speed * LOOKAHEAD_TIME, min=AIM) if self.adaptive_aim else AIM
        curvature_aim = 2.0 * target / (lookahead * lookahead + target * target)
        desired_steer = torch.clamp(torch.atan(WHEELBASE * curvature_aim), -MAX_STEERING, MAX_STEERING)
        target_speed = MIN_SPEED + (action[:, 1] + 1.0) * 0.5 * (self.max_speed - MIN_SPEED)

        dt = CONTROL_DT
        max_ds = MAX_STEER_RATE * dt
        max_dv = self.env_accel * dt
        self.speed = self.speed + torch.clamp(target_speed - self.speed, -max_dv, max_dv)
        max_steer_grip = torch.atan(WHEELBASE * self.env_grip / torch.clamp(self.speed, min=0.5) ** 2)
        desired_steer = torch.clamp(desired_steer, -max_steer_grip, max_steer_grip)
        self.steer = torch.clamp(self.steer + torch.clamp(desired_steer - self.steer, -max_ds, max_ds),
                                 -max_steer_grip, max_steer_grip)

        # self.steer is the command (what the driver observes); the wheels act on it
        # env_delay control steps later, as measured in Gazebo.
        self.steer_hist = torch.roll(self.steer_hist, 1, dims=1)
        self.steer_hist[:, 0] = self.steer
        applied_steer = self.steer_hist[torch.arange(self.num_envs, device=self.device), self.env_delay]
        curvature = torch.tan(applied_steer) / WHEELBASE
        self.yaw = self.yaw + self.speed * curvature * dt
        self.x = self.x + self.speed * torch.cos(self.yaw) * dt
        self.y = self.y + self.speed * torch.sin(self.yaw) * dt

        new_index = self._nearest_index(self.x, self.y, hint=self.index)
        n = self.n_pts
        step_idx = ((new_index - self.index + n // 2) % n) - n // 2
        progress = step_idx.float() * self.spacing
        self.index = new_index

        crashed = self.crashed()
        clean_ranges = self.lidar()
        min_lidar = clean_ranges.amin(dim=1)
        clearance_pen = 0.08 * torch.clamp(1.15 - min_lidar, min=0.0)
        smooth_pen = (
            2.0 * (self.steer - prev_steer).abs()
            + 0.02 * (action[:, 0] - self.last_action[:, 0]).abs()
            + 0.005 * (action[:, 1] - self.last_action[:, 1]).abs()
        )
        reward = 0.15 * progress - 0.025 - clearance_pen - smooth_pen - 25.0 * crashed.float()

        self.last_action = action
        self.steps += 1
        truncated = self.steps >= self.max_steps
        done = crashed | truncated

        terminal_obs = self.observe(clean_ranges=clean_ranges)
        if done.any():
            done_ids = done.nonzero(as_tuple=False).squeeze(-1)
            self.reset_envs(done_ids)
            obs = terminal_obs.clone()
            obs[done_ids] = self.observe(done_ids)
        else:
            obs = terminal_obs

        return obs, reward, crashed, truncated, terminal_obs
