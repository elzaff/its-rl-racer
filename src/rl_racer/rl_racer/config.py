"""Semua angka penting proyek ada di sini, supaya gampang dicari dan diubah.

Satuan: meter, detik, radian.
"""
import math

# ---------------- Mobil (harus sama dengan models/race_car/model.sdf) ----------------
WHEELBASE_REAL = 1.51        # jarak roda depan-belakang yang sebenarnya di model
WHEELBASE_PLUGIN = 1.0       # nilai <wheel_base> di plugin AckermannSteering
MAX_STEER = 0.5              # batas sudut setir (rad), sama dengan <steering_limit>
MAX_ACCEL = 3.0              # percepatan maksimum (m/s^2), sama dengan plugin
MAX_SPEED = 16.0             # kecepatan maksimum yang boleh dipilih policy RL (m/s)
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
OBSTACLE_SIZE = (0.8, 1.6)   # lebar obstacle diacak di rentang ini (m)
OBSTACLE_HEIGHT = 1.2        # harus lebih tinggi dari LiDAR (~0.8 m) supaya terlihat
SLALOM_CHANCE = 0.3          # peluang obstacle muncul berpasangan kiri-kanan (slalom)
SPAWN_S = 0.0                # mobil mulai di garis start (jarak sepanjang trek)
GRAVITY = 9.81

# ---------------- Stunt (vertical loop & ramp) ----------------
# Di zona stunt, SETIR dipegang autopilot berbasis pose, GAS/REM tetap dipegang RL.
# Alasannya: LiDAR 2D di dalam loop/ramp melihat lantai sebagai tembok, jadi di zona
# ini LiDAR "ditutup" dan policy memakai info stunt (jarak + jenis) untuk atur kecepatan.
# s      = posisi stunt sepanjang trek (m), dipilih di straight D dan F
# start  = zona mulai sekian meter sebelum s, end = zona selesai sekian meter sesudah s
STUNT_VIEW = 60.0            # policy mulai "melihat rambu" stunt dari jarak ini (m)
LOOP = dict(s=360.0, start=40.0, end=20.0,
            radius=3.0,           # jari-jari loop
            lane_width=3.0,       # lebar jalur di dalam loop
            lane_offset=1.7,      # masuk di jalur kanan (-1.7), keluar di jalur kiri (+1.7)
            min_speed=12.5,       # kecepatan masuk minimal; teori sqrt(5*g*R) = 12.1 m/s.
                                  # KALIBRASI di Gazebo, lalu training ulang.
            speed_kept=0.95)      # sisa kecepatan setelah keluar loop (gesekan)
# Ramp lompat celah: [ramp naik] -- celah -- [dek pendaratan] [ramp turun]
# Terlalu pelan = menabrak sisi depan dek. Terlalu kencang = susah belok setelahnya.
RAMP = dict(s=560.0, start=25.0, end=30.0,
            length=5.0, angle_deg=20.0, width=8.0,
            gap=5.0,              # lebar celah yang harus dilompati (m)
            deck=10.0,            # panjang dek pendaratan (m)
            margin=1.0)           # lompatan harus melewati celah + margin ini (m), supaya roda
                                  # belakang juga lewat. KALIBRASI di Gazebo, lalu training ulang.
