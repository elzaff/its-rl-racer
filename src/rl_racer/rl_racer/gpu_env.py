"""Simulator 2D versi GPU: ribuan mobil disimulasikan SEKALIGUS dengan PyTorch.

Isinya sama dengan race_env.py (fisika mobil, LiDAR, obstacle, stunt, reward).
Bedanya: tiap besaran (posisi, kecepatan, ...) disimpan sebagai tensor berisi N mobil,
jadi satu perintah menghitung semua mobil serentak di GPU.

race_env.py tetap jadi ACUAN:
  - test_gpu_env.py membuktikan satu langkah di sini = satu langkah di race_env.py
  - policy hasil training GPU tetap diuji di race_env.py (train_gpu.py)

Dua penyederhanaan yang disengaja (hasilnya tetap sama, dicek di tes):
  - LiDAR & tabrakan hanya mengecek dinding di sekitar mobil (±WALL_WINDOW titik trek),
    race_env.py mengecek semua dinding dalam radius 18 m.
  - susunan obstacle diambil acak dari "bank" susunan yang dibuat di awal memakai
    Track.random_obstacles (aturan yang sama persis dengan race_env.py).

Semua tensor berukuran (N,) kecuali disebut lain. N = jumlah mobil.
"""
import math

import numpy as np
import torch

from rl_racer import config, stunts
from rl_racer.race_env import box_edges
from rl_racer.track import STUNTS, Track

ZONE_IDS = {"loop": 1, "ramp": 2}   # 0 = tidak di zona stunt
EVENT_NAMES = {1: "loop berhasil", 2: "loop gagal (terlalu pelan)",
               3: "lompat berhasil", 4: "lompat gagal (jatuh di celah)"}
MAX_OBSTACLES = 15                  # = batas atas obstacle_count
WALL_WINDOW = 40                    # LiDAR melihat dinding ±40 titik (±40 m) sepanjang trek
CRASH_WINDOW = 8                    # tabrakan dicek ke dinding ±8 titik
FAR = 1e6                           # obstacle "kosong" ditaruh sangat jauh


class GpuRaceEnv:
    def __init__(self, n_envs, device="cuda", obstacle_count=(5, 15), max_steps=1500,
                 lidar_noise=0.03, layouts=2000, seed=0):
        self.n, self.device = n_envs, torch.device(device)
        self.max_steps, self.lidar_noise = max_steps, lidar_noise
        self.gen = torch.Generator(device=self.device).manual_seed(seed)

        # ---- data trek (sama dengan race_env.py) ----
        self.track = Track()
        self.length, self.spacing, self.n_points = self.track.length, self.track.spacing, len(self.track.s)
        self.track_s, self.track_xy, self.track_yaw = map(self.tensor, (self.track.s, self.track.xy, self.track.yaw))
        walls = self.track.wall_segments()            # [dinding kiri (n), dinding kanan (n)]
        self.left_walls, self.right_walls = self.tensor(walls[:self.n_points]), self.tensor(walls[self.n_points:])
        self.beams = self.tensor(config.BEAM_ANGLES)
        self.ramp = stunts.ramp_geometry()
        self.layouts = self.make_layouts(layouts, obstacle_count, seed)  # (L, 60, 4)

        # ---- keadaan tiap mobil ----
        zeros = lambda dtype=torch.float32: torch.zeros(n_envs, dtype=dtype, device=self.device)  # noqa: E731
        self.x, self.y, self.yaw, self.speed, self.zone_s = (zeros() for _ in range(5))
        self.index, self.zone, self.steps = (zeros(torch.long) for _ in range(3))
        self.last_action = torch.zeros(n_envs, 2, device=self.device)
        self.obstacles = self.layouts[torch.zeros(n_envs, dtype=torch.long, device=self.device)]

    def tensor(self, values):
        return torch.as_tensor(np.asarray(values), dtype=torch.float32, device=self.device)

    def rand(self, k):
        return torch.rand(k, generator=self.gen, device=self.device)

    def make_layouts(self, count, obstacle_count, seed):
        """Bank susunan obstacle: tiap susunan = sisi-sisi obstacle, dipadatkan jadi 60 garis."""
        rng = np.random.default_rng(seed)
        bank = np.full((count, MAX_OBSTACLES * 4, 4), FAR)
        bank[..., 2:] += 1.0  # garis "kosong" tetap punya panjang (hindari bagi nol)
        for k in range(count):
            n = rng.integers(obstacle_count[0], obstacle_count[1], endpoint=True)
            edges = [box_edges(*o) for o in self.track.random_obstacles(rng, n)]
            if edges:
                edges = np.vstack(edges)
                bank[k, :len(edges)] = edges
        return self.tensor(bank)

    # ================= API: reset / step =================
    def reset(self):
        self.reset_envs(torch.ones(self.n, dtype=torch.bool, device=self.device))
        return self.observe()

    def step(self, action):
        """action (N, 2) -> obs, reward, crashed, truncated, final_obs, info.

        Mobil yang selesai (nabrak / waktu habis) langsung di-reset; `final_obs` adalah
        observasi terakhirnya sebelum reset (dipakai PPO saat waktu habis).
        """
        a = action.clamp(-1, 1)
        steer, target_speed = a[:, 0] * config.MAX_STEER, (a[:, 1] + 1) / 2 * config.MAX_SPEED
        dt = config.CONTROL_DT
        self.speed = self.speed + (target_speed - self.speed).clamp(-config.MAX_ACCEL * dt, config.MAX_ACCEL * dt)

        # 1) gerakkan mobil: di zona stunt ikut jalur, di luar zona pakai setir policy
        in_zone = self.zone > 0
        failed, event = self.drive_stunt(in_zone, dt)
        self.drive_normal(~in_zone, steer, dt)
        new_index = self.nearest_index(self.x, self.y, self.index)
        s_new = self.track_s[new_index]
        enter = (self.zone == 0) & (self.stunt_id(s_new) > 0)
        self.zone = torch.where(enter, self.stunt_id(s_new), self.zone)
        self.zone_s = torch.where(enter, s_new, self.zone_s)

        # 2) reward: maju = untung, nabrak/gagal stunt = rugi besar
        progress = self.progress(self.index, new_index)
        self.index = new_index
        crashed = failed | ((self.zone == 0) & self.crashed())
        reward = 0.1 * progress - 0.05 * (a[:, 0] - self.last_action[:, 0]).abs() - 10.0 * crashed.float()

        self.last_action = a
        self.steps += 1
        truncated = self.steps >= self.max_steps
        obs = self.observe()

        # 3) mobil yang selesai langsung mulai episode baru
        done = crashed | truncated
        final_obs = obs.clone()
        if done.any():
            self.reset_envs(done)
            ids = done.nonzero().squeeze(1)
            obs[ids] = self.observe(ids)
        return obs, reward, crashed, truncated, final_obs, {"progress": progress, "event": event}

    # ================= posisi di trek (versi tensor dari track.py) =================
    def index_at(self, s):
        return torch.round(torch.remainder(s, self.length) / self.spacing).long() % self.n_points

    def point_at(self, s, lateral):
        i = self.index_at(s)
        yaw = self.track_yaw[i]
        return (self.track_xy[i, 0] - lateral * torch.sin(yaw),
                self.track_xy[i, 1] + lateral * torch.cos(yaw), yaw)

    def nearest_index(self, x, y, hint=None, window=30):
        if hint is None:
            candidates = torch.arange(self.n_points, device=self.device).expand(len(x), -1)
        else:
            offsets = torch.arange(-window, window + 1, device=self.device)
            candidates = torch.remainder(hint[:, None] + offsets, self.n_points)
        d = ((self.track_xy[candidates] - torch.stack([x, y], 1)[:, None]) ** 2).sum(-1)
        return candidates.gather(1, d.argmin(1, keepdim=True)).squeeze(1)

    def progress(self, i_old, i_new):
        n = self.n_points
        return (torch.remainder(i_new - i_old + n // 2, n) - n // 2).float() * self.spacing

    def stunt_id(self, s):
        s = torch.remainder(s, self.length)
        zone = torch.zeros_like(s, dtype=torch.long)
        for name, st in STUNTS.items():
            zone[(s >= st["s"] - st["start"]) & (s <= st["s"] + st["end"])] = ZONE_IDS[name]
        return zone

    def stunt_features(self, s):
        """Sama dengan Track.stunt_features: [jarak, loop?, ramp?, di zona?]."""
        s = torch.remainder(s, self.length)
        zone = self.stunt_id(s)
        loop_s, ramp_s = config.LOOP["s"], config.RAMP["s"]
        d_loop, d_ramp = torch.remainder(loop_s - s, self.length), torch.remainder(ramp_s - s, self.length)
        is_loop = torch.where(zone > 0, zone == ZONE_IDS["loop"], d_loop <= d_ramp)
        dist = torch.where(zone > 0, torch.where(zone == ZONE_IDS["loop"], loop_s - s, ramp_s - s),
                           torch.minimum(d_loop, d_ramp))
        return torch.stack([(dist / config.STUNT_VIEW).clamp(-1, 1), is_loop.float(),
                            (~is_loop).float(), (zone > 0).float()], 1)

    # ================= gerak mobil =================
    def drive_normal(self, mask, steer, dt):
        curvature = torch.tan(steer) / config.WHEELBASE_REAL
        max_curvature = config.GRIP_ACCEL / self.speed.clamp(min=0.1) ** 2  # ban selip kalau terlalu kencang
        curvature = torch.maximum(torch.minimum(curvature, max_curvature), -max_curvature)
        yaw = self.yaw + self.speed * curvature * dt
        self.yaw = torch.where(mask, yaw, self.yaw)
        self.x = torch.where(mask, self.x + self.speed * torch.cos(yaw) * dt, self.x)
        self.y = torch.where(mask, self.y + self.speed * torch.sin(yaw) * dt, self.y)

    def drive_stunt(self, mask, dt):
        """Maju di jalur stunt (hanya mobil di `mask`). Kembalikan (gagal?, kode kejadian)."""
        loop, ramp = config.LOOP, config.RAMP
        is_loop, is_ramp = mask & (self.zone == ZONE_IDS["loop"]), mask & (self.zone == ZONE_IDS["ramp"])
        center = torch.where(is_loop, loop["s"], ramp["s"])
        before = self.zone_s - center
        after = before + self.speed * dt
        event = torch.zeros(self.n, dtype=torch.long, device=self.device)

        # masuk loop: berhasil kalau cukup kencang
        enter_loop = is_loop & (before < 0) & (after >= 0)
        loop_ok = self.speed >= loop["min_speed"]
        self.speed = torch.where(enter_loop & loop_ok, self.speed * loop["speed_kept"], self.speed)
        event[enter_loop] = torch.where(loop_ok[enter_loop], 1, 2)

        # lepas dari ujung ramp: rumus parabola, sama dengan stunts.ramp_landing
        takeoff, angle = self.ramp["takeoff"], self.ramp["angle"]
        jump = is_ramp & (before < takeoff) & (after >= takeoff)
        v_top_sq = self.speed ** 2 - 2 * config.GRAVITY * self.ramp["height"]
        flight = v_top_sq * math.sin(2 * angle) / config.GRAVITY
        jump_ok = (v_top_sq > 0) & (flight >= ramp["gap"] + ramp["margin"])
        after = torch.where(jump & jump_ok, takeoff + flight, after)
        event[jump] = torch.where(jump_ok[jump], 3, 4)
        failed = (enter_loop & ~loop_ok) | (jump & ~jump_ok)

        # posisi di jalur stunt (stunts.lane_lateral)
        offset = loop["lane_offset"]
        lateral = torch.where(is_loop, torch.where(after < 0, -offset, offset), torch.zeros_like(after))
        zone_s = center + after
        x, y, yaw = self.point_at(zone_s, lateral)
        self.zone_s = torch.where(mask, zone_s, self.zone_s)
        self.x, self.y, self.yaw = (torch.where(mask, new, old) for new, old in ((x, self.x), (y, self.y), (yaw, self.yaw)))
        end = torch.where(is_loop, loop["end"], ramp["end"])
        self.zone = torch.where(mask & (after > end), 0, self.zone)  # keluar zona
        return failed, event

    # ================= sensor =================
    def segments_near(self, index, window, obstacles):
        """Garis dinding di sekitar tiap mobil + garis obstacle-nya: (N, S, 4)."""
        offsets = torch.arange(-window, window + 1, device=self.device)
        i = torch.remainder(index[:, None] + offsets, self.n_points)
        return torch.cat([self.left_walls[i], self.right_walls[i], obstacles], 1)

    def lidar(self, x, y, yaw, segments):
        """Rumus potong sinar-garis yang sama dengan race_env.lidar, untuk semua mobil sekaligus."""
        angles = yaw[:, None] + self.beams                                    # (N, 36)
        dx, dy = torch.cos(angles)[..., None], torch.sin(angles)[..., None]    # (N, 36, 1)
        ex = (segments[..., 2] - segments[..., 0])[:, None]                    # (N, 1, S)
        ey = (segments[..., 3] - segments[..., 1])[:, None]
        wx, wy = (segments[..., 0] - x[:, None])[:, None], (segments[..., 1] - y[:, None])[:, None]
        denom = dx * ey - dy * ex
        t = (wx * ey - wy * ex) / denom                                        # jarak sepanjang sinar
        u = (wx * dy - wy * dx) / denom                                        # posisi di garis (0..1)
        hit = (t > 0) & (u >= 0) & (u <= 1)
        ranges = torch.where(hit, t, torch.full_like(t, math.inf)).amin(-1)
        return ranges.clamp(max=config.LIDAR_MAX_RANGE)

    def crashed(self):
        segments = self.segments_near(self.index, CRASH_WINDOW, self.obstacles)
        p, e = segments[..., :2], segments[..., 2:] - segments[..., :2]       # (N, S, 2)
        hit = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        for offset in config.CAR_CIRCLES:
            c = torch.stack([self.x + offset * torch.cos(self.yaw), self.y + offset * torch.sin(self.yaw)], 1)[:, None]
            u = (((c - p) * e).sum(-1) / (e * e).sum(-1)).clamp(0, 1)
            gap = (p + u[..., None] * e - c).norm(dim=-1)
            hit |= gap.amin(1) < config.CAR_RADIUS
        return hit

    def observe(self, ids=None):
        """Sama dengan policy.make_observation: 36 LiDAR + kecepatan + aksi sebelumnya + 4 rambu stunt."""
        if ids is None:
            ids = torch.arange(self.n, device=self.device)
        segments = self.segments_near(self.index[ids], WALL_WINDOW, self.obstacles[ids])
        ranges = self.lidar(self.x[ids], self.y[ids], self.yaw[ids], segments)
        ranges = ranges + self.lidar_noise * torch.randn(ranges.shape, generator=self.gen, device=self.device)
        stunt = self.stunt_features(self.track_s[self.index[ids]])
        ranges = torch.where(stunt[:, 3:4] > 0, config.LIDAR_MAX_RANGE, ranges).clamp(0, config.LIDAR_MAX_RANGE)
        return torch.cat([ranges / config.LIDAR_MAX_RANGE, (self.speed[ids] / config.MAX_SPEED)[:, None],
                          self.last_action[ids], stunt], 1)

    # ================= reset =================
    def reset_envs(self, mask):
        """Episode baru untuk mobil di `mask`: susunan obstacle acak + posisi awal acak yang aman."""
        ids = mask.nonzero().squeeze(1)
        self.obstacles[ids] = self.layouts[torch.randint(len(self.layouts), (len(ids),),
                                                         generator=self.gen, device=self.device)]
        todo = ids
        while len(todo):  # cari posisi awal acak yang tidak terlalu dekat obstacle (sama dengan race_env)
            k = len(todo)
            s = self.rand(k) * self.length
            x, y, yaw = self.point_at(s, self.rand(k) * 2 - 1)
            yaw = yaw + self.rand(k) * 0.4 - 0.2
            index = self.nearest_index(x, y)
            clear = self.lidar(x, y, yaw, self.segments_near(index, WALL_WINDOW, self.obstacles[todo])).amin(1) > 2.0
            good = clear & (self.stunt_id(s) == 0)
            done = todo[good]
            self.x[done], self.y[done], self.yaw[done], self.index[done] = x[good], y[good], yaw[good], index[good]
            todo = todo[~good]
        self.speed[ids] = self.rand(len(ids)) * 8.0
        self.zone[ids], self.zone_s[ids], self.steps[ids] = 0, 0.0, 0
        self.last_action[ids] = 0.0

    # ================= untuk tes: salin keadaan dari race_env.RaceEnv =================
    def load_from_cpu(self, i, env):
        self.x[i], self.y[i], self.yaw[i], self.speed[i] = env.x, env.y, env.yaw, env.speed
        self.index[i], self.steps[i] = env.index, env.steps
        self.zone[i], self.zone_s[i] = ZONE_IDS.get(env.zone, 0), env.zone_s
        self.last_action[i] = torch.as_tensor(env.last_action, device=self.device)
        obstacles = torch.full((MAX_OBSTACLES * 4, 4), FAR, device=self.device)
        obstacles[:, 2:] += 1.0
        edges = env.segments[len(env.walls):]
        obstacles[:len(edges)] = self.tensor(edges)
        self.obstacles[i] = obstacles
