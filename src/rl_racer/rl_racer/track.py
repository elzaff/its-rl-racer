"""Data Sirkuit ITS: garis tengah, tepi kiri/kanan, zona stunt, dan obstacle acak.

Dipakai oleh simulator 2D (training) dan pembuat world Gazebo, jadi keduanya
selalu memakai trek yang sama persis.
"""
import csv
import math
from pathlib import Path

import numpy as np

from rl_racer import config

CSV_PATH = Path(__file__).with_name("waypoints_1m.csv")
STUNTS = {"loop": config.LOOP, "ramp": config.RAMP}
MAX_PLACEMENT_TRIES = 20_000  # supaya permintaan obstacle yang mustahil tidak macet selamanya


class Track:
    def __init__(self, scale=config.TRACK_SCALE):
        with open(CSV_PATH) as f:
            rows = list(csv.DictReader(f))[:-1]  # baris terakhir = duplikat titik awal

        def col(name):
            return np.array([float(r[name]) for r in rows])

        self.s = col("s_m") * scale
        self.xy = np.stack([col("x_m"), col("y_m")], axis=1) * scale
        self.yaw = col("yaw_rad")
        self.width = col("width_m") * scale
        self.left = np.stack([col("left_x_m"), col("left_y_m")], axis=1) * scale
        self.right = np.stack([col("right_x_m"), col("right_y_m")], axis=1) * scale
        self.length = float(self.s[-1] + np.linalg.norm(self.xy[0] - self.xy[-1]))
        self.spacing = self.length / len(self.s)

    # ---------- posisi di trek ----------
    def index_at(self, s):
        return int(round((s % self.length) / self.spacing)) % len(self.s)

    def nearest_index(self, x, y, hint=None, window=30):
        """Titik garis tengah terdekat. Pakai `hint` (indeks sebelumnya) supaya cepat."""
        if hint is None:
            candidates = np.arange(len(self.s))
        else:
            candidates = np.arange(hint - window, hint + window + 1) % len(self.s)
        d = np.sum((self.xy[candidates] - (x, y)) ** 2, axis=1)
        return int(candidates[np.argmin(d)])

    def progress(self, i_old, i_new):
        """Jarak maju (m) dari indeks lama ke indeks baru, aman saat lewat garis start."""
        n = len(self.s)
        step = (i_new - i_old + n // 2) % n - n // 2
        return step * self.spacing

    def point_at(self, s, lateral=0.0):
        """Titik di trek: `lateral` positif = ke kiri dari arah jalan."""
        i = self.index_at(s)
        yaw = self.yaw[i]
        x, y = self.xy[i]
        return x - lateral * math.sin(yaw), y + lateral * math.cos(yaw), yaw

    def to_local(self, s, x, y):
        """Ubah posisi dunia ke (maju, kiri) relatif terhadap titik trek di `s`."""
        ox, oy, yaw = self.point_at(s)
        dx, dy = x - ox, y - oy
        return (dx * math.cos(yaw) + dy * math.sin(yaw),
                -dx * math.sin(yaw) + dy * math.cos(yaw))

    # ---------- dinding ----------
    def wall_segments(self, step=1):
        """Dinding kiri & kanan sebagai daftar garis [x0, y0, x1, y1]."""
        segments = []
        for edge in (self.left, self.right):
            pts = edge[::step]
            segments.append(np.hstack([pts, np.roll(pts, -1, axis=0)]))
        return np.vstack(segments)

    # ---------- zona stunt ----------
    def stunt_at(self, s):
        """Nama stunt ('loop'/'ramp') kalau posisi `s` ada di zonanya, selain itu None."""
        s = s % self.length
        for name, stunt in STUNTS.items():
            if stunt["s"] - stunt["start"] <= s <= stunt["s"] + stunt["end"]:
                return name
        return None

    def stunt_features(self, s):
        """"Rambu stunt" untuk policy: [jarak ke stunt, apakah loop, apakah ramp, sedang di zona].

        Jarak dibagi STUNT_VIEW lalu dibatasi -1..1 (negatif = sudah lewat titik stunt).
        """
        s = s % self.length
        zone = self.stunt_at(s)
        if zone:
            name, dist = zone, STUNTS[zone]["s"] - s
        else:
            name, dist = min(((n, (st["s"] - s) % self.length) for n, st in STUNTS.items()),
                             key=lambda item: item[1])
        return [float(np.clip(dist / config.STUNT_VIEW, -1, 1)),
                float(name == "loop"), float(name == "ramp"), float(zone is not None)]

    # ---------- obstacle ----------
    def random_obstacles(self, rng, count):
        """Obstacle acak: ukuran, posisi, putaran, dan kadang berpasangan (slalom).

        Aturan supaya selalu bisa dilewati: tiap obstacle menempel ke satu sisi, jadi
        sisi lainnya tetap lega. Tidak ada obstacle dekat garis start dan zona stunt.
        Hasil: daftar (x, y, yaw, ukuran).
        """
        def blocked(s):
            near_start = s % self.length < 30 or s % self.length > self.length - 20
            return near_start or any(self.stunt_at(s + d) for d in (-15, 0, 15))

        def gap(a, b):  # jarak sepanjang trek, aman saat lewat garis start
            d = abs(a - b) % self.length
            return min(d, self.length - d)

        placed = []  # (s, lateral, ukuran)
        for _ in range(MAX_PLACEMENT_TRIES):
            if len(placed) >= count:
                break
            s = rng.uniform(0, self.length)
            side = rng.choice([-1, 1])
            group = [(s, side)]
            if rng.random() < config.SLALOM_CHANCE:  # obstacle kedua di sisi seberang
                group.append((s + rng.uniform(8, 12), -side))
            if any(blocked(g) for g, _ in group) or any(gap(g, p[0]) < 20 for g, _ in group for p in placed):
                continue
            for s_i, side_i in group:
                size = rng.uniform(*config.OBSTACLE_SIZE)
                half = self.width[self.index_at(s_i)] / 2
                placed.append((s_i, side_i * rng.uniform(size / 2 + 0.3, half - size / 2 - 0.2), size))
        if len(placed) < count:
            raise ValueError(f"Tidak bisa menaruh {count} obstacle dengan aturan jarak 20 m "
                             f"(baru {len(placed)} yang muat). Kurangi jumlah obstacle.")

        obstacles = []
        for s, lateral, size in placed[:count]:
            x, y, yaw = self.point_at(s, lateral)
            obstacles.append((x, y, yaw + rng.uniform(-0.4, 0.4), size))
        return obstacles
