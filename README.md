# ITS RL Racer

Mobil balap otonom ala Trackmania di **Sirkuit ITS**. Mobil disetir oleh **reinforcement learning (PPO)** dari data LiDAR, menghindari obstacle acak, dan melewati **vertical loop 360°** serta **ramp lompat**.

ROS 2 Jazzy · Gazebo Harmonic · Python 3 · Stable-Baselines3

## Cara kerja

```
              TRAINING (laptop / Colab)                         DEMO (Gazebo)
  race_env.py  simulator 2D cepat               driver_node.py
     │  mobil + LiDAR 36 sinar + obstacle acak        │  /scan ──► policy.npz ──► /cmd_vel
     ▼                                                │  /race/pose ─► di zona stunt: stunt_pilot.py
  train.py  PPO  ──► policy.npz ─────────────────────►│
```

- **Policy RL**: input berupa 36 jarak LiDAR, kecepatan, dan aksi sebelumnya. Output berupa sudut setir dan kecepatan. Reward dihitung dari jarak maju di trek, dengan penalti kalau nabrak dan kalau setirnya patah-patah.
- **Kenapa training di simulator 2D?** Gazebo berjalan real-time, sedangkan simulator 2D bisa sekitar 2000 langkah per detik. Jadi training cukup 30–60 menit, bahkan di Colab.
- **Zona stunt (loop & ramp)** bekerja seperti *turbo pad* di Trackmania. Di zona ini mobil dikemudikan autopilot dari pose simulator, dengan kecepatan dipaksa tinggi. Alasannya, LiDAR 2D di dalam loop melihat lantai loop sebagai tembok. Di simulator 2D, mobil langsung dipindah ke ujung zona, jadi policy belajar menyetir lagi tepat dari titik autopilot berhenti.

## Struktur

| File | Isi |
|---|---|
| `src/rl_racer/rl_racer/config.py` | **Semua angka penting**: ukuran mobil, LiDAR, posisi loop/ramp, kecepatan boost |
| `src/rl_racer/rl_racer/track.py` | Data Sirkuit ITS (garis tengah, tepi, zona stunt, obstacle acak) |
| `src/rl_racer/rl_racer/race_env.py` | Simulator 2D untuk training (Gymnasium) |
| `src/rl_racer/rl_racer/policy.py` | Input/output policy dan jaringan saraf versi numpy |
| `src/rl_racer/rl_racer/stunt_pilot.py` | Autopilot vertical loop & ramp |
| `src/rl_racer/rl_racer/driver_node.py` | Node ROS 2: memilih RL atau autopilot, lalu publish `/cmd_vel` |
| `src/rl_racer/rl_racer/world_builder.py` | Membuat world Gazebo: dinding, loop, ramp, obstacle |
| `src/rl_racer/launch/race.launch.py` | Bring-up dengan satu perintah |
| `training/train.py` | Training PPO + export `policy.npz` |
| `training/colab.ipynb` | Training di Google Colab |
| `tools/preview_arena.py` | Gambar arena tanpa Gazebo, hasilnya `docs/arena_preview.png` |
| `tools/import_kenney.py` | Konversi model Kenney Racing Kit ke Gazebo (Y-up ke Z-up, skala, titik asal) |
| `src/rl_racer/models/kenney/` | Mesh 3D: mobil, tribun, gerbang start, bendera, tenda, menara banner, pohon |

![Arena](docs/arena_preview.png)

## 1. Training

**Di laptop**

```bash
pip install "stable-baselines3>=2.3" "gymnasium>=1.0" pytest
python -m pytest -q src/rl_racer/test         # cek cepat
python training/train.py --steps 2000000      # hasil: src/rl_racer/rl_racer/policy.npz
python training/train.py --eval               # uji policy di simulator 2D
```

**Di Google Colab**: buka `training/colab.ipynb`, upload `its-rl-racer.zip`, lalu jalankan semua sel. Hasil `policy.npz` ditaruh di `src/rl_racer/rl_racer/`.

## 2. Jalankan di Gazebo (Ubuntu 24.04 / WSL2)

```bash
sudo apt install ros-jazzy-ros-gz        # Gazebo Harmonic + bridge, sekali saja
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch rl_racer race.launch.py obstacles:=10 seed:=42
```

Argumen launch: `obstacles` (jumlah obstacle), `seed` (posisi obstacle), `gui:=false` (tanpa jendela).

## Aset 3D

Mesh dari [Kenney Racing Kit](https://kenney.nl/assets/racing-kit) (CC0, bebas dipakai, kredit tidak wajib). Aturan pemakaiannya:

- **Hanya tampilan yang diganti, collision tetap balok.** Fisika mobil (roda, chassis) tidak berubah. Mesh mobil cuma "kulit".
- **LiDAR Gazebo membaca bentuk visual.** Karena itu obstacle tetap kubus 1,2 m, sama dengan simulator 2D tempat training. Kalau bentuknya diganti, ubah juga `race_env.py` lalu training ulang.
- **Dekorasi selalu di luar dinding.** LiDAR ada di ketinggian sekitar 0,8 m, sedangkan dinding 1,1 m, jadi policy RL tidak pernah melihat dekorasi. Tes `test_world_is_valid_xml` mengecek aturan ini.
- **Tinggi mesh mobil harus di bawah LiDAR** (sekarang 0,67 m). Kalau lebih tinggi, LiDAR tertutup badan mobil sendiri.

Menambah model lain dari kit yang sama (unduh `racing-kit.zip` dari halaman Kenney):

```bash
python tools/import_kenney.py racing-kit.zip pitsGarage:6 lightPostLarge:6   # nama:skala
```

Lalu taruh di `decorations()` dalam `world_builder.py`.

## Tuning

Semua di `config.py`. Yang paling mungkin perlu disetel setelah dicoba di Gazebo:

- `LOOP["boost_speed"]`: kalau mobil jatuh di puncak loop, naikkan. Minimal √(5·g·R) ≈ 12,1 m/s untuk R = 3 m.
- `RAMP["speed"]`: jauh-dekatnya lompatan.
- `GRIP_ACCEL`: batas grip ban di simulator 2D. Kalau di Gazebo mobil sering selip di tikungan, turunkan lalu training ulang.

## Status

- [x] Simulator 2D, training PPO, export policy
- [x] World builder (dinding, loop, ramp, obstacle), launch, node driver; `colcon build` lolos
- [x] Aset 3D Kenney (mobil, tribun, gerbang start, dekorasi)
- [ ] Uji di Gazebo: dinamika loop & ramp, kalibrasi kecepatan boost, tampilan mesh

Fisika mobil diadaptasi dari contoh `vehicle_blue` Gazebo Sim (Apache-2.0, lisensi ada di `models/race_car`). Mesh 3D dari Kenney (CC0). Data trek dari rekonstruksi Sirkuit ITS v1.
