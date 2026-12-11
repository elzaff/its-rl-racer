"""Semua tentang stunt (vertical loop & ramp lompat celah) di satu tempat:

1. GEOMETRI  : ukuran ramp/dek, posisi jalur loop  -> dipakai world_builder.py
2. FISIKA    : kapan stunt berhasil / gagal         -> dipakai race_env.py (training)
3. AUTOPILOT : setir otomatis di zona stunt         -> dipakai driver_node.py (Gazebo)

Pembagian tugas di zona stunt: autopilot memegang SETIR, policy RL memegang GAS/REM.
Jadi RL yang harus belajar "seberapa kencang" supaya loop/lompatan berhasil.

Vertical loop dilihat dari samping (maju = sepanjang trek, z = tinggi):
  mobil masuk di jalur kanan, berputar 360 derajat, lalu keluar di jalur kiri.
  Sudut putaran `theta`: 0 = bawah (masuk), pi = puncak, 2*pi = bawah lagi (keluar).
"""
import math

from rl_racer import config
from rl_racer.track import STUNTS

LOOP, RAMP, G = config.LOOP, config.RAMP, config.GRAVITY


# =============================== 1. GEOMETRI ===============================
def smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def loop_lateral(theta):
    """Posisi samping jalur di dalam loop: pindah kanan -> kiri hanya di setengah atas."""
    offset = LOOP["lane_offset"]
    return -offset + 2 * offset * smoothstep((theta - math.pi / 2) / math.pi)


def lane_lateral(name, forward):
    """Jalur yang diikuti di zona stunt, `forward` = jarak dari titik stunt (m)."""
    if name == "loop":
        return -LOOP["lane_offset"] if forward < 0 else LOOP["lane_offset"]
    return 0.0


def ramp_geometry():
    """Ukuran ramp lompat celah, jarak dihitung dari kaki ramp naik.

    [ramp naik] --celah-- [dek pendaratan] [ramp turun]
    """
    angle = math.radians(RAMP["angle_deg"])
    height = RAMP["length"] * math.sin(angle)
    takeoff = RAMP["length"] * math.cos(angle)     # ujung atas ramp naik
    deck_start = takeoff + RAMP["gap"]
    deck_end = deck_start + RAMP["deck"]
    return dict(angle=angle, height=height, takeoff=takeoff, deck_start=deck_start,
                deck_end=deck_end, end=deck_end + height / math.tan(angle))


# =============================== 2. FISIKA ===============================
def loop_passes(speed):
    """Loop berhasil kalau kecepatan masuk cukup, kalau tidak mobil jatuh di puncak."""
    return speed >= LOOP["min_speed"]


def ramp_landing(speed):
    """Lompat dari ramp: kembalikan jarak mendarat (dari kaki ramp), atau None kalau gagal.

    Rumus gerak parabola: kecepatan di ujung ramp v_top^2 = v^2 - 2*g*h,
    jarak terbang = v_top^2 * sin(2*sudut) / g. Gagal kalau tidak melewati celah.
    """
    geo = ramp_geometry()
    v_top_sq = speed ** 2 - 2 * G * geo["height"]
    if v_top_sq <= 0:
        return None  # tidak kuat naik ramp
    flight = v_top_sq * math.sin(2 * geo["angle"]) / G
    if flight < RAMP["gap"] + RAMP["margin"]:  # margin supaya roda belakang juga lewat celah
        return None
    return geo["takeoff"] + flight


def ramp_min_speed():
    """Kecepatan minimum di kaki ramp supaya lompatan berhasil (untuk info/README)."""
    geo = ramp_geometry()
    return math.sqrt((RAMP["gap"] + RAMP["margin"]) * G / math.sin(2 * geo["angle"]) + 2 * G * geo["height"])


# =============================== 3. AUTOPILOT ===============================
STEER_LIMIT = 0.2   # autopilot menyetir halus saja, karena kecepatannya tinggi
KP = 0.15           # seberapa kuat mengejar jalur target
KD = 1.0            # peredam supaya tidak zig-zag


class StuntPilot:
    """Autopilot SETIR di zona stunt (gas/rem tetap dari RL)."""

    def __init__(self, track):
        self.track = track
        self.reset()

    def reset(self):
        self.phase = None         # loop: 'approach' -> 'loop' -> 'exit'
        self.theta = 0.0
        self.last_raw_theta = 0.0
        self.last_error = None

    def steer(self, name, x, y, z, speed, dt):
        """Sudut setir supaya mobil tetap di jalur stunt `name`."""
        forward, lateral = self.track.to_local(STUNTS[name]["s"], x, y)
        target = self.loop_target(forward, z) if name == "loop" else lane_lateral(name, forward)

        # kontrol PD sederhana ke jalur target (positif = setir ke kiri)
        error = target - lateral
        error_rate = 0.0 if self.last_error is None else (error - self.last_error) / dt
        self.last_error = error
        steer = KP * error + KD * error_rate / max(speed, 2.0)
        return max(-STEER_LIMIT, min(STEER_LIMIT, steer))

    def loop_target(self, forward, z):
        if self.phase is None:
            self.phase = "approach"
        if self.phase == "approach" and forward >= 0.0:
            self.phase = "loop"
            self.theta = self.last_raw_theta = 0.0
        if self.phase == "loop":
            raw = math.atan2(forward, LOOP["radius"] - z)  # sudut posisi mobil terhadap pusat loop
            self.theta += (raw - self.last_raw_theta + math.pi) % (2 * math.pi) - math.pi
            self.last_raw_theta = raw
            if self.theta > 2 * math.pi - 0.3 and z < 0.3:
                self.phase = "exit"
            else:
                return loop_lateral(self.theta)
        return lane_lateral("loop", -1.0 if self.phase == "approach" else 1.0)
