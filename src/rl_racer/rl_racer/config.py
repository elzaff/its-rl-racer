"""Semua angka penting proyek ada di sini, supaya gampang dicari dan diubah.

Satuan: meter, detik, radian.
"""
import math

# ---------------- Mobil (harus sama dengan models/race_car/model.sdf) ----------------
WHEELBASE_REAL = 1.51        # jarak roda depan-belakang yang sebenarnya di model
WHEELBASE_PLUGIN = 1.0       # nilai <wheel_base> di plugin AckermannSteering
MAX_STEER = 0.5              # batas sudut setir (rad), sama dengan <steering_limit>
MAX_ACCEL = 3.0              # percepatan maksimum (m/s^2), sama dengan plugin
MAX_SPEED = 10.0             # kecepatan maksimum yang boleh dipilih policy RL (m/s)
GRIP_ACCEL = 4.0             # batas percepatan samping sebelum ban selip (gesekan ban mu=0.5)
CAR_RADIUS = 0.75            # mobil dianggap 2 lingkaran dengan jari-jari ini
CAR_CIRCLES = (-0.65, 0.35)  # posisi pusat 2 lingkaran itu (maju/mundur dari pusat mobil)

# ---------------- LiDAR ----------------
LIDAR_SAMPLES = 720          # jumlah sinar LiDAR di Gazebo (360 derajat)
LIDAR_MAX_RANGE = 16.0
LIDAR_STEP = 20              # policy hanya membaca 1 dari tiap 20 sinar -> 36 sinar
BEAM_ANGLES = [-math.pi + i * 2 * math.pi / (LIDAR_SAMPLES - 1)
               for i in range(0, LIDAR_SAMPLES, LIDAR_STEP)]

# ---------------- Kontrol ----------------
CONTROL_DT = 0.1             # policy mengambil keputusan 10x per detik

# ---------------- Trek ----------------
TRACK_SCALE = 1.0            # 1.0 = ukuran asli Sirkuit ITS (lap 1096 m)
WALL_HEIGHT = 1.1
WALL_THICKNESS = 0.2
OBSTACLE_SIZE = 1.2          # obstacle berupa kubus 1.2 m
SPAWN_S = 0.0                # mobil mulai di garis start (jarak sepanjang trek)

# ---------------- Stunt (vertical loop & ramp) ----------------
# Di zona stunt, setir diambil alih autopilot berbasis pose (seperti "turbo pad"
# di Trackmania). Alasannya: LiDAR 2D di dalam loop/ramp melihat lantai sebagai tembok.
# s      = posisi stunt sepanjang trek (m), dipilih di straight D dan F
# start  = zona mulai sekian meter sebelum s, end = zona selesai sekian meter sesudah s
LOOP = dict(s=360.0, start=40.0, end=20.0,
            radius=3.0,           # jari-jari loop
            lane_width=3.0,       # lebar jalur di dalam loop
            lane_offset=1.7,      # masuk di jalur kanan (-1.7), keluar di jalur kiri (+1.7)
            boost_speed=15.0,     # kecepatan masuk loop, minimal sqrt(5*g*R) = 12.1 m/s
            exit_speed=8.0)       # kecepatan setelah keluar loop
RAMP = dict(s=560.0, start=25.0, end=25.0,
            length=6.0, angle_deg=12.0, width=8.0,
            speed=9.0)
