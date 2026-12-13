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
    LIDAR_MAX_RANGE,
    LOOKAHEAD_TIME,
    MAX_ACCEL,
    MAX_OFFSET,
    MAX_STEER_RATE,
    MIN_SPEED,
    OBS_DIM,
    SAFE_GRIP_ACCEL,
)
from its_racer.settings import BOX_SLOTS  # noqa: E402
from sim_env import BOX_SIZE, box_edges, build_wall_segments  # noqa: E402

DUMMY_SEG = np.array([1e5, 1e5, 1e5 + 1.0, 1e5], dtype=np.float32)


def _lidar_kernel(wall_seg, obs_seg, x, y, yaw, beams, max_range):
    seg = torch.cat([wall_seg, obs_seg], dim=1)
    angles = yaw[:, None] + beams[None, :]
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
    ranges = torch.where(hit, t, max_range).amin(dim=2)
    return torch.clamp(ranges, 0.0, max_range)


def _crashed_kernel(wall_seg, obs_seg, x, y, yaw, car_circles, car_radius):
    seg = torch.cat([wall_seg, obs_seg], dim=1)
    px = seg[:, :, 0]
    py = seg[:, :, 1]
    ex = seg[:, :, 2] - px
    ey = seg[:, :, 3] - py
    ee = ex * ex + ey * ey
    cos_y = torch.cos(yaw)
    sin_y = torch.sin(yaw)
    r2 = car_radius * car_radius
    hit = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    for offset in car_circles:
        cx = x + offset * cos_y
        cy = y + offset * sin_y
        u = torch.clamp(((cx[:, None] - px) * ex + (cy[:, None] - py) * ey) / ee, 0.0, 1.0)
        dx_c = px + u * ex - cx[:, None]
        dy_c = py + u * ey - cy[:, None]
        hit = hit | ((dx_c * dx_c + dy_c * dy_c).amin(dim=1) < r2)
    return hit


def _nearest_window(track_x, track_y, window_offsets, n_pts, x, y, hint):
    candidates = (hint[:, None] + window_offsets[None, :]) % n_pts
    dx = track_x[candidates] - x[:, None]
    dy = track_y[candidates] - y[:, None]
    best = torch.argmin(dx * dx + dy * dy, dim=1)
    return candidates[torch.arange(len(x), device=x.device), best]


def _step_core(action, x, y, yaw, steer, speed, index, last_action, steps,
               env_grip, env_accel, obs_seg, track_x, track_y, window_offsets,
               wall_table, crash_wall_table, beams, n_pts, spacing,
               max_speed, max_steps, lidar_noise, center_noise, adaptive_aim, domain_rand,
               progress_weight, clearance_pen, steer_smooth_pen, crash_pen,
               clearance_dist, center_pen, aim_pen):
    action = torch.clamp(action, -1.0, 1.0)
    prev_steer = steer

    ax = x + AIM * torch.cos(yaw)
    ay = y + AIM * torch.sin(yaw)
    ci = _nearest_window(track_x, track_y, window_offsets, n_pts, ax, ay, index)
    center = -(track_x[ci] - x) * torch.sin(yaw) + (track_y[ci] - y) * torch.cos(yaw)

    target = center + action[:, 0] * MAX_OFFSET
    lookahead = torch.clamp(speed * LOOKAHEAD_TIME, min=AIM) if adaptive_aim else AIM
    curvature_aim = 2.0 * target / (lookahead * lookahead + target * target)
    desired_steer = torch.clamp(torch.atan(WHEELBASE * curvature_aim), -MAX_STEERING, MAX_STEERING)
    target_speed = MIN_SPEED + (action[:, 1] + 1.0) * 0.5 * (max_speed - MIN_SPEED)

    dt = CONTROL_DT
    max_ds = MAX_STEER_RATE * dt
    max_dv = env_accel * dt
    speed = speed + torch.clamp(target_speed - speed, -max_dv, max_dv)
    max_steer_grip = torch.atan(WHEELBASE * env_grip / torch.clamp(speed, min=0.5) ** 2)
    desired_steer = torch.clamp(desired_steer, -max_steer_grip, max_steer_grip)
    steer = torch.clamp(steer + torch.clamp(desired_steer - steer, -max_ds, max_ds),
                        -max_steer_grip, max_steer_grip)

    yaw = yaw + speed * (torch.tan(steer) / WHEELBASE) * dt
    x = x + speed * torch.cos(yaw) * dt
    y = y + speed * torch.sin(yaw) * dt

    new_index = _nearest_window(track_x, track_y, window_offsets, n_pts, x, y, index)
    step_idx = ((new_index - index + n_pts // 2) % n_pts) - n_pts // 2
    progress = step_idx.float() * spacing

    crashed = _crashed_kernel(crash_wall_table[new_index], obs_seg, x, y, yaw, CAR_CIRCLES, CAR_RADIUS)
    clean_ranges = _lidar_kernel(wall_table[new_index], obs_seg, x, y, yaw, beams, LIDAR_MAX_RANGE)
    min_lidar = clean_ranges.amin(dim=1)
    ax_n = x + AIM * torch.cos(yaw)
    ay_n = y + AIM * torch.sin(yaw)
    ci_n = _nearest_window(track_x, track_y, window_offsets, n_pts, ax_n, ay_n, new_index)
    obs_center = -(track_x[ci_n] - x) * torch.sin(yaw) + (track_y[ci_n] - y) * torch.cos(yaw)

    clearance_cost = clearance_pen * torch.clamp(clearance_dist - min_lidar, min=0.0)
    center_cost = center_pen * (obs_center / 4.0) ** 2
    aim_cost = aim_pen * (action[:, 0] ** 2)
    smooth_pen = (
        steer_smooth_pen * (steer - prev_steer).abs()
        + 0.02 * (action[:, 0] - last_action[:, 0]).abs()
        + 0.005 * (action[:, 1] - last_action[:, 1]).abs()
    )
    reward = (
        progress_weight * progress - 0.025
        - clearance_cost - center_cost - aim_cost - smooth_pen
        - crash_pen * crashed.float()
    )

    steps = steps + 1
    truncated = steps >= max_steps

    # Format terminal observation
    ranges_n = clean_ranges + torch.randn_like(clean_ranges) * lidar_noise if lidar_noise > 0.0 else clean_ranges
    ranges_n = torch.clamp(ranges_n, 0.0, LIDAR_MAX_RANGE) / LIDAR_MAX_RANGE
    if domain_rand and center_noise > 0.0:
        obs_center = obs_center + torch.randn_like(obs_center) * center_noise
    terminal_obs = torch.cat([
        ranges_n,
        torch.clamp(obs_center / 5.0, -1.0, 1.0)[:, None],
        torch.clamp(steer / MAX_STEERING, -1.0, 1.0)[:, None],
        torch.clamp(speed / max_speed, 0.0, 1.0)[:, None],
        action,
    ], dim=-1)

    return x, y, yaw, steer, speed, new_index, action, steps, progress, reward, crashed, truncated, terminal_obs


def _apply_reset_core(done, x, y, yaw, steer, speed, index, last_action, steps,
                      env_grip, env_accel, obs_seg, terminal_obs,
                      obs_pool, spawn_x, spawn_y, spawn_yaw, spawn_idx, spawn_ranges, spawn_center,
                      max_speed, safe_grip, lidar_noise, center_noise, domain_rand):
    B = len(x)
    P = obs_pool.shape[0]
    S = spawn_x.shape[1]
    p_idx = torch.randint(0, P, (B,), device=x.device)
    s_idx = torch.randint(0, S, (B,), device=x.device)
    u_spd = torch.rand_like(speed)
    new_speed = torch.where(u_spd < 0.15, torch.zeros_like(speed), u_spd * 8.0) if domain_rand else (u_spd * 8.0)
    zeros1 = torch.zeros_like(steer)
    zeros2 = torch.zeros_like(last_action)

    obs_seg = torch.where(done[:, None, None], obs_pool[p_idx], obs_seg)
    x = torch.where(done, spawn_x[p_idx, s_idx], x)
    y = torch.where(done, spawn_y[p_idx, s_idx], y)
    yaw = torch.where(done, spawn_yaw[p_idx, s_idx], yaw)
    index = torch.where(done, spawn_idx[p_idx, s_idx], index)
    steer = torch.where(done, zeros1, steer)
    speed = torch.where(done, new_speed, speed)
    last_action = torch.where(done[:, None], zeros2, last_action)
    steps = torch.where(done, torch.zeros_like(steps), steps)
    if domain_rand:
        new_grip = max(2.5, safe_grip - 0.5) + torch.rand_like(env_grip) * 1.0
        new_accel = 2.6 + torch.rand_like(env_accel) * 0.6
        env_grip = torch.where(done, new_grip, env_grip)
        env_accel = torch.where(done, new_accel, env_accel)

    r_rng = spawn_ranges[p_idx, s_idx]
    if lidar_noise > 0.0:
        r_rng = r_rng + torch.randn_like(r_rng) * lidar_noise
    r_rng = torch.clamp(r_rng, 0.0, LIDAR_MAX_RANGE) / LIDAR_MAX_RANGE
    r_ctr = spawn_center[p_idx, s_idx]
    if domain_rand and center_noise > 0.0:
        r_ctr = r_ctr + torch.randn_like(r_ctr) * center_noise
    reset_obs = torch.cat([
        r_rng,
        torch.clamp(r_ctr / 5.0, -1.0, 1.0)[:, None],
        zeros1[:, None],
        torch.clamp(new_speed / max_speed, 0.0, 1.0)[:, None],
        zeros2,
    ], dim=-1)
    obs = torch.where(done[:, None], reset_obs, terminal_obs)
    return x, y, yaw, steer, speed, index, last_action, steps, env_grip, env_accel, obs_seg, obs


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

    def __init__(self, num_envs=512, max_steps=6000, lidar_noise=0.03,
                 device="cuda", seed=0, pool_size=512,
                 max_speed=16.0, safe_grip=SAFE_GRIP_ACCEL, domain_rand=False, center_noise=0.20,
                 adaptive_aim=True, auto_reset=True, use_compile=True,
                 min_boxes=0, progress_weight=0.15, clearance_pen=0.08,
                 steer_smooth_pen=2.0, crash_pen=25.0,
                 clearance_dist=1.15, center_pen=0.0, box_spread=1.2, aim_pen=0.0):
        self.num_envs = int(num_envs)
        self.max_steps = int(max_steps)
        self.lidar_noise = float(lidar_noise)
        self.max_speed = float(max_speed)
        self.safe_grip = float(safe_grip)
        self.domain_rand = bool(domain_rand)
        self.center_noise = float(center_noise)
        self.adaptive_aim = bool(adaptive_aim)
        self.auto_reset = bool(auto_reset)
        self.min_boxes = max(0, min(int(min_boxes), len(BOX_SLOTS)))
        self.progress_weight = float(progress_weight)
        self.clearance_pen = float(clearance_pen)
        self.steer_smooth_pen = float(steer_smooth_pen)
        self.crash_pen = float(crash_pen)
        self.clearance_dist = float(clearance_dist)
        self.center_pen = float(center_pen)
        self.box_spread = max(0.0, min(float(box_spread), 2.8))
        self.aim_pen = float(aim_pen)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.torch_gen = torch.Generator(device=self.device)
        self.torch_gen.manual_seed(int(seed))

        self._step_fn = _step_core
        self._reset_fn = _apply_reset_core
        if self.device.type == "cuda" and use_compile:
            try:
                self._step_fn = torch.compile(_step_core, mode="default")
                self._reset_fn = torch.compile(_apply_reset_core, mode="default")
            except Exception:
                pass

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
        self.spawns_per_layout = 8
        self.obs_pool = None
        self.spawn_x = self.spawn_y = self.spawn_yaw = self.spawn_idx = None
        self.spawn_ranges = self.spawn_center = None
        if self.pool_size > 0:
            self.refresh_obstacles(self.pool_size, self.spawns_per_layout)

        B = self.num_envs
        self.x = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.y = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.yaw = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.steer = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.speed = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.index = torch.zeros(B, dtype=torch.long, device=self.device)
        self.last_action = torch.zeros((B, 2), dtype=torch.float32, device=self.device)
        self.steps = torch.zeros(B, dtype=torch.long, device=self.device)
        self.last_progress = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.env_grip = torch.full((B,), self.safe_grip, dtype=torch.float32, device=self.device)
        self.env_accel = torch.full((B,), MAX_ACCEL, dtype=torch.float32, device=self.device)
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
            offset = float(self.rng.uniform(-self.box_spread, self.box_spread))
            yaw = float(row["yaw_rad"])
            boxes.append(dict(
                x=float(row["x_m"]) - offset * math.sin(yaw),
                y=float(row["y_m"]) + offset * math.cos(yaw),
                yaw=yaw,
            ))
        return boxes

    def refresh_obstacles(self, pool_size=None, spawns_per_layout=None):
        if pool_size is None:
            pool_size = self.pool_size
        if spawns_per_layout is None:
            spawns_per_layout = self.spawns_per_layout
        self.spawns_per_layout = int(spawns_per_layout)

        pool = np.broadcast_to(DUMMY_SEG, (pool_size, self.max_obs_segs, 4)).copy()
        for i in range(pool_size):
            count = int(self.rng.integers(self.min_boxes, len(BOX_SLOTS), endpoint=True))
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

        P, S = pool_size, self.spawns_per_layout
        m = P * S
        obs_sub = self.obs_pool[:, None].expand(P, S, self.max_obs_segs, 4).reshape(m, self.max_obs_segs, 4)
        accepted = torch.zeros(m, dtype=torch.bool, device=self.device)
        xs = torch.zeros(m, dtype=torch.float32, device=self.device)
        ys = torch.zeros(m, dtype=torch.float32, device=self.device)
        yaws = torch.zeros(m, dtype=torch.float32, device=self.device)
        idxs = torch.zeros(m, dtype=torch.long, device=self.device)

        with torch.no_grad():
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

            spawn_ranges = self._lidar_at(idxs, xs, ys, yaws, obs_sub)
            spawn_center = self._corridor_center_at(idxs, xs, ys, yaws)

        self.spawn_x = xs.view(P, S)
        self.spawn_y = ys.view(P, S)
        self.spawn_yaw = yaws.view(P, S)
        self.spawn_idx = idxs.view(P, S)
        self.spawn_ranges = spawn_ranges.view(P, S, len(BEAM_ANGLES))
        self.spawn_center = spawn_center.view(P, S)

    def _rand(self, shape):
        return torch.rand(shape, device=self.device, generator=self.torch_gen, dtype=torch.float32)

    def _index_at(self, s):
        return torch.round(torch.remainder(s, self.track_length) / self.spacing).long() % self.n_pts

    def _nearest_index(self, x, y, hint=None):
        if hint is None:
            dx = self.track_x[None, :] - x[:, None]
            dy = self.track_y[None, :] - y[:, None]
            return torch.argmin(dx * dx + dy * dy, dim=1)
        return _nearest_window(self.track_x, self.track_y, self.window_offsets, self.n_pts, x, y, hint)

    def _point_at(self, s, lateral):
        i = self._index_at(s)
        yaw = self.track_yaw[i]
        x = self.track_x[i] - lateral * torch.sin(yaw)
        y = self.track_y[i] + lateral * torch.cos(yaw)
        return x, y, yaw

    def _corridor_center_at(self, idx, x, y, yaw):
        ax = x + AIM * torch.cos(yaw)
        ay = y + AIM * torch.sin(yaw)
        ci = self._nearest_index(ax, ay, hint=idx)
        cx, cy = self.track_x[ci], self.track_y[ci]
        return -(cx - x) * torch.sin(yaw) + (cy - y) * torch.cos(yaw)

    def corridor_center(self, env_ids=None):
        if env_ids is None:
            return self._corridor_center_at(self.index, self.x, self.y, self.yaw)
        return self._corridor_center_at(self.index[env_ids], self.x[env_ids], self.y[env_ids], self.yaw[env_ids])

    def _lidar_at(self, idx, x, y, yaw, obs):
        return _lidar_kernel(self.wall_table[idx], obs, x, y, yaw, self.beams, LIDAR_MAX_RANGE)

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
        return _crashed_kernel(self.crash_wall_table[idx], obs, x, y, yaw, CAR_CIRCLES, CAR_RADIUS)

    def _format_obs(self, ranges, center, steer, speed, last_act):
        if self.lidar_noise > 0.0:
            ranges = ranges + torch.randn(ranges.shape, device=self.device, generator=self.torch_gen, dtype=torch.float32) * self.lidar_noise
        ranges = torch.clamp(ranges, 0.0, LIDAR_MAX_RANGE) / LIDAR_MAX_RANGE
        if self.domain_rand and self.center_noise > 0.0:
            center = center + torch.randn(center.shape, device=self.device, generator=self.torch_gen, dtype=torch.float32) * self.center_noise
        center_norm = torch.clamp(center / 5.0, -1.0, 1.0)[:, None]
        steer_norm = torch.clamp(steer / MAX_STEERING, -1.0, 1.0)[:, None]
        speed_norm = torch.clamp(speed / self.max_speed, 0.0, 1.0)[:, None]
        return torch.cat([ranges, center_norm, steer_norm, speed_norm, last_act], dim=-1)

    def observe(self, env_ids=None, clean_ranges=None):
        if env_ids is None:
            steer, speed, last_act = self.steer, self.speed, self.last_action
        else:
            steer, speed, last_act = self.steer[env_ids], self.speed[env_ids], self.last_action[env_ids]
        ranges = self.lidar(env_ids) if clean_ranges is None else clean_ranges.clone()
        center = self.corridor_center(env_ids)
        return self._format_obs(ranges, center, steer, speed, last_act)

    def reset(self):
        if self.obs_pool is not None:
            B = self.num_envs
            p_idx = torch.randint(0, len(self.obs_pool), (B,), device=self.device, generator=self.torch_gen)
            s_idx = torch.randint(0, self.spawns_per_layout, (B,), device=self.device, generator=self.torch_gen)
            self.obs_seg = self.obs_pool[p_idx]
            self.x = self.spawn_x[p_idx, s_idx].clone()
            self.y = self.spawn_y[p_idx, s_idx].clone()
            self.yaw = self.spawn_yaw[p_idx, s_idx].clone()
            self.index = self.spawn_idx[p_idx, s_idx].clone()
            self.steer.zero_()
            u_spd = self._rand((B,))
            self.speed = torch.where(u_spd < 0.15, torch.zeros_like(u_spd), u_spd * 8.0) if self.domain_rand else (u_spd * 8.0)
            self.last_action.zero_()
            self.steps.zero_()
            if self.domain_rand:
                self.env_grip = max(2.5, self.safe_grip - 0.5) + self._rand((B,)) * 1.0
                self.env_accel = 2.6 + self._rand((B,)) * 0.6
            else:
                self.env_grip.fill_(self.safe_grip)
                self.env_accel.fill_(MAX_ACCEL)
            return self._format_obs(
                self.spawn_ranges[p_idx, s_idx], self.spawn_center[p_idx, s_idx],
                self.steer, self.speed, self.last_action,
            )
        self.reset_envs(torch.arange(self.num_envs, device=self.device))
        return self.observe()

    def reset_envs(self, env_ids):
        m = len(env_ids)
        if m == 0:
            return
        if self.obs_pool is not None:
            p_idx = torch.randint(0, len(self.obs_pool), (m,), device=self.device, generator=self.torch_gen)
            s_idx = torch.randint(0, self.spawns_per_layout, (m,), device=self.device, generator=self.torch_gen)
            self.obs_seg[env_ids] = self.obs_pool[p_idx]
            self.x[env_ids] = self.spawn_x[p_idx, s_idx]
            self.y[env_ids] = self.spawn_y[p_idx, s_idx]
            self.yaw[env_ids] = self.spawn_yaw[p_idx, s_idx]
            self.index[env_ids] = self.spawn_idx[p_idx, s_idx]
        else:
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
            self.index[env_ids] = idxs

        self.steer[env_ids] = 0.0
        u_spd = self._rand((m,))
        self.speed[env_ids] = torch.where(u_spd < 0.15, torch.zeros_like(u_spd), u_spd * 8.0) if self.domain_rand else (u_spd * 8.0)
        self.last_action[env_ids] = 0.0
        self.steps[env_ids] = 0
        if self.domain_rand:
            self.env_grip[env_ids] = max(2.5, self.safe_grip - 0.5) + self._rand((m,)) * 1.0
            self.env_accel[env_ids] = 2.6 + self._rand((m,)) * 0.6
        else:
            self.env_grip[env_ids] = self.safe_grip
            self.env_accel[env_ids] = MAX_ACCEL

    def step(self, action):
        (self.x, self.y, self.yaw, self.steer, self.speed, self.index,
         self.last_action, self.steps, progress, reward, crashed, truncated, terminal_obs) = self._step_fn(
            action, self.x, self.y, self.yaw, self.steer, self.speed, self.index,
            self.last_action, self.steps, self.env_grip, self.env_accel, self.obs_seg,
            self.track_x, self.track_y, self.window_offsets, self.wall_table, self.crash_wall_table,
            self.beams, self.n_pts, self.spacing, self.max_speed, self.max_steps,
            self.lidar_noise, self.center_noise, self.adaptive_aim, self.domain_rand,
            self.progress_weight, self.clearance_pen, self.steer_smooth_pen, self.crash_pen,
            self.clearance_dist, self.center_pen, self.aim_pen,
        )
        self.last_progress = progress

        if not self.auto_reset:
            return terminal_obs, reward, crashed, truncated, terminal_obs

        done = crashed | truncated
        if self.obs_pool is not None:
            (self.x, self.y, self.yaw, self.steer, self.speed, self.index,
             self.last_action, self.steps, self.env_grip, self.env_accel,
             self.obs_seg, obs) = self._reset_fn(
                done, self.x, self.y, self.yaw, self.steer, self.speed, self.index,
                self.last_action, self.steps, self.env_grip, self.env_accel, self.obs_seg,
                terminal_obs, self.obs_pool, self.spawn_x, self.spawn_y, self.spawn_yaw,
                self.spawn_idx, self.spawn_ranges, self.spawn_center,
                self.max_speed, self.safe_grip, self.lidar_noise, self.center_noise, self.domain_rand,
            )
        else:
            if done.any():
                done_ids = done.nonzero(as_tuple=False).squeeze(-1)
                self.reset_envs(done_ids)
                obs = terminal_obs.clone()
                obs[done_ids] = self.observe(done_ids)
            else:
                obs = terminal_obs

        return obs, reward, crashed, truncated, terminal_obs
