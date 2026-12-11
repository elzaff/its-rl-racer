"""Autopilot untuk zona stunt (vertical loop & ramp), seperti "turbo pad" di Trackmania.

Di zona ini mobil dikemudikan pakai posisi dari simulator (pose), bukan LiDAR:
  - kecepatan dipaksa tinggi (boost) supaya kuat melewati loop / melompat dari ramp
  - setir menjaga mobil tetap di jalur yang benar

Vertical loop dilihat dari samping (sumbu: maju = sepanjang trek, z = tinggi):
  mobil masuk di jalur kanan, berputar 360 derajat, lalu keluar di jalur kiri.
  Sudut putaran `theta`: 0 = bawah (masuk), pi = puncak, 2*pi = bawah lagi (keluar).
"""
import math

from rl_racer import config
from rl_racer.track import STUNTS

STEER_LIMIT = 0.2   # autopilot menyetir halus saja, karena kecepatannya tinggi
KP = 0.15           # seberapa kuat mengejar jalur target
KD = 1.0            # peredam supaya tidak zig-zag


def smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


class StuntPilot:
    def __init__(self, track):
        self.track = track
        self.reset()

    def reset(self):
        self.phase = None         # 'approach' -> 'loop' -> 'exit'
        self.theta = 0.0
        self.last_raw_theta = 0.0
        self.last_error = None

    def command(self, name, x, y, z, speed, dt):
        """Kembalikan (sudut setir, kecepatan) untuk stunt `name` di posisi (x, y, z)."""
        stunt = STUNTS[name]
        forward, lateral = self.track.to_local(stunt["s"], x, y)
        if name == "loop":
            target_lateral, target_speed = self.loop_target(forward, z)
        else:
            target_lateral, target_speed = 0.0, stunt["speed"]

        # kontrol PD sederhana ke jalur target (positif = setir ke kiri)
        error = target_lateral - lateral
        error_rate = 0.0 if self.last_error is None else (error - self.last_error) / dt
        self.last_error = error
        steer = KP * error + KD * error_rate / max(speed, 2.0)
        return max(-STEER_LIMIT, min(STEER_LIMIT, steer)), target_speed

    def loop_target(self, forward, z):
        loop = config.LOOP
        radius, offset = loop["radius"], loop["lane_offset"]
        if self.phase is None:
            self.phase = "approach"
        if self.phase == "approach" and forward >= 0.0:
            self.phase = "loop"
            self.theta = self.last_raw_theta = 0.0

        if self.phase == "approach":
            return -offset, loop["boost_speed"]
        if self.phase == "loop":
            raw = math.atan2(forward, radius - z)  # sudut posisi mobil terhadap pusat loop
            self.theta += (raw - self.last_raw_theta + math.pi) % (2 * math.pi) - math.pi
            self.last_raw_theta = raw
            if self.theta > 2 * math.pi - 0.3 and z < 0.3:
                self.phase = "exit"
            else:
                return loop_lateral(self.theta), loop["boost_speed"]
        return offset, loop["exit_speed"]


def loop_lateral(theta):
    """Posisi samping jalur loop: pindah dari kanan ke kiri hanya di setengah atas loop.

    Dipakai juga oleh world_builder.py untuk membangun loop-nya, jadi jalur
    autopilot dan bentuk loop selalu cocok.
    """
    offset = config.LOOP["lane_offset"]
    return -offset + 2 * offset * smoothstep((theta - math.pi / 2) / math.pi)
