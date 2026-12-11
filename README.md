# ITS RL Racer

Mobil balap otonom ala Trackmania di **Sirkuit ITS**. Mobil disetir oleh **reinforcement learning (PPO)** dari data LiDAR, menghindari obstacle procedural, mengatur kecepatan di tikungan, dan sendiri menentukan kecepatan untuk melewati **vertical loop 360°** serta **ramp lompat celah**.

ROS 2 Jazzy · Gazebo Harmonic · Python 3 · Stable-Baselines3

## Cara kerja

```
              TRAINING (laptop / Colab)                         DEMO (Gazebo)
  race_env.py  simulator 2D cepat               driver_node.py
     │  mobil + LiDAR 36 sinar + obstacle acak        │  /scan + rambu stunt ──► policy.npz ──► /cmd_vel
     │  + fisika loop & lompatan (stunts.py)          │  /race/pose ─► setir di zona stunt: stunts.py
     ▼                                                │
  train.py  PPO  ──► policy.npz ─────────────────────►│
```

- **Policy RL**: input berupa 36 jarak LiDAR, kecepatan, aksi sebelumnya, dan 4 angka "rambu stunt" (jarak ke stunt berikutnya, jenisnya loop atau ramp, dan apakah sedang di zona stunt). Output berupa sudut setir dan kecepatan. Reward dihitung dari jarak maju di trek, dengan penalti kalau nabrak, gagal stunt, atau setirnya patah-patah.
- **Yang dipelajari sendiri oleh RL** (tidak diprogram):
  - menghindari obstacle procedural: tiap episode ukuran (0,8–1,6 m), posisi, dan putarannya diacak, 30% muncul berpasangan (slalom)
  - mengerem sebelum tikungan tajam, karena kalau terlalu kencang ban selip dan mobil nabrak
  - kecepatan masuk **loop** (minimal sekitar 12,5 m/s, kalau kurang mobil jatuh di puncak) dan **lompatan** (minimal sekitar 11,2 m/s, kalau kurang mobil jatuh ke celah)
- **Kenapa training di simulator 2D?** Gazebo berjalan real-time, sedangkan simulator 2D bisa sekitar 2000 langkah per detik. Jadi training cukup 30–60 menit, bahkan di Colab.
- **Zona stunt (loop & ramp)**: di sini **setir** dipegang autopilot (pakai pose simulator), sedangkan **gas** tetap dipegang RL. LiDAR "ditutup" di zona ini, karena lantai loop dan ramp terbaca seperti tembok. Policy mengatur kecepatan dari rambu stunt. Selama mobil berputar di dalam loop, gas ditahan di kecepatan saat masuk.

## Struktur

| File | Isi |
|---|---|
| `src/rl_racer/rl_racer/config.py` | **Semua angka penting**: ukuran mobil, LiDAR, posisi dan ukuran loop/ramp, batas kecepatan stunt |
| `src/rl_racer/rl_racer/track.py` | Data Sirkuit ITS (garis tengah, tepi, zona stunt, obstacle acak) |
| `src/rl_racer/rl_racer/race_env.py` | Simulator 2D untuk training (Gymnasium) |
| `src/rl_racer/rl_racer/policy.py` | Input/output policy dan jaringan saraf versi numpy |
| `src/rl_racer/rl_racer/stunts.py` | Semua tentang stunt: geometri, rumus berhasil/gagal, autopilot setir |
| `src/rl_racer/rl_racer/driver_node.py` | Node ROS 2 (satu per agent): policy RL + setir autopilot di zona stunt, lalu publish `cmd_vel` |
| `src/rl_racer/rl_racer/scoreboard_node.py` | Papan skor balapan: klasemen lap dan urutan finis |
| `src/rl_racer/policies/` | Policy tiap agent untuk balapan (`<nama>.npz`) |
| `src/rl_racer/rl_racer/world_builder.py` | Membuat world Gazebo: dinding, loop, ramp, obstacle |
| `src/rl_racer/launch/race.launch.py` | Bring-up dengan satu perintah |
| `training/train.py` | Training PPO otomatis sampai target, uji per ronde, simpan semua output |
| `src/rl_racer/rl_racer/gpu_env.py` | Simulator 2D versi GPU (PyTorch): isi sama dengan `race_env.py`, ribuan mobil sekaligus |
| `training/train_gpu.py` | Training PPO di GPU (PPO ditulis sendiri), uji tiap ronde di simulator CPU |
| `training/colab.ipynb` | Training di Google Colab |
| `tools/preview_arena.py` | Gambar arena tanpa Gazebo, hasilnya `docs/arena_preview.png` |
| `tools/import_kenney.py` | Konversi model Kenney Racing Kit ke Gazebo (Y-up ke Z-up, skala, titik asal) |
| `src/rl_racer/models/kenney/` | Mesh 3D: mobil, tribun, gerbang start, bendera, tenda, menara banner, pohon |

![Arena](docs/arena_preview.png)

## 1. Training

**Di Google Colab (disarankan)**: buka `training/colab.ipynb`, isi `NAMA_AGENT` dan `SEED` (tiap orang beda), lalu **Runtime → Run all**.
- Training diuji tiap ronde di 20 episode. Sebuah episode **lengkap** kalau mobil menyelesaikan minimal 1 lap tanpa nabrak, berhasil melewati loop *dan* lompatan, dan tidak pernah gagal stunt. Training berhenti sendiri kalau 20/20 lengkap. Policy terbaik dipilih dari jumlah episode lengkap, lalu diuji lagi di 20 seed lain (uji akhir) yang tidak dipakai untuk memilih.
- Semua hasil disimpan di Google Drive `MyDrive/its-rl-racer/<NAMA_AGENT>/`, dengan checkpoint berkala. Kalau Colab putus, cukup **Run all** lagi: training lanjut dari checkpoint terakhir. Melanjutkan hanya diizinkan kalau `SEED` dan `config.py` sama (dicek lewat `run_info.json`); kalau beda, pakai `NAMA_AGENT` baru.
- Perintah yang gagal (tes/training) menghentikan notebook, jadi hasil lama tidak ikut terkirim. Versi library dikunci, dan versi kode (`VERSION.txt` di zip) dicetak di awal.
- Sel terakhir mendownload `hasil_<NAMA_AGENT>.zip`, berisi `policy.npz` (agent terbaik), model PPO, grafik `learning_curve.png`, dan laporan uji.

**Di Kaggle (lebih cepat, bisa ditinggal)**: pakai `training/kaggle.ipynb`. Kaggle memberi 4 core CPU (2× Colab gratis), dan notebook jalan di background sampai 12 jam lewat *Save & Run All*, jadi browser boleh ditutup. Langkah lengkapnya ada di sel pertama notebook. Syaratnya: akun terverifikasi nomor HP, zip di-upload sebagai Dataset, dan Internet dinyalakan.

**Training GPU (paling cepat)**: kalau notebook dijalankan dengan GPU (Kaggle: GPU T4/P100, Colab: T4/A100), notebook otomatis memakai `training/train_gpu.py`. Simulator `gpu_env.py` menjalankan ribuan mobil sekaligus dengan PyTorch, sekitar 80 ribu langkah per detik di RTX 3050 laptop, sedangkan `race_env.py` di CPU sekitar 1 ribu. Isinya sama dengan simulator CPU, dan `test_gpu_env.py` membuktikannya: 3000 keadaan termasuk loop/lompatan berhasil dan gagal, dengan observasi, reward, tabrakan, dan kejadian stunt yang sama. Policy hasil training GPU tetap diuji di simulator CPU setiap ronde.

```bash
python training/train_gpu.py --seed 1     # output: training/output_gpu/
```

**Di laptop** (Linux lebih cepat; di Windows simulator jalan di satu proses)

```bash
pip install "stable-baselines3>=2.3" "gymnasium>=1.0" pytest
python -m pytest -q src/rl_racer/test             # cek cepat
python training/train.py --seed 1                 # output: training/output/
python training/train.py --eval                   # uji policy.npz di package
```

Policy terbaik otomatis disalin ke `src/rl_racer/rl_racer/policy.npz`. Repo sengaja **tidak** berisi policy (policy lama tidak cocok dengan 43 input sekarang dan sudah dihapus); kalau file belum ada atau ukurannya tidak cocok, driver berhenti dengan pesan yang jelas.

Zip untuk teman dibuat dengan `python tools/make_zip.py` (hasil: `../its-rl-racer.zip`, berisi `VERSION.txt`).

## 2. Jalankan di Gazebo (Ubuntu 24.04 / WSL2)

```bash
sudo apt install ros-jazzy-ros-gz        # Gazebo Harmonic + bridge, sekali saja
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch rl_racer race.launch.py obstacles:=10 seed:=42
```

Argumen launch: `agents` (nama agent, dipisah koma), `laps` (jumlah lap, 0 = tanpa batas), `start_delay` (detik simulasi saat semua mobil mulai serentak, default 5), `obstacles` (jumlah obstacle), `seed` (posisi obstacle), `gui:=false` (tanpa jendela), `test_speed` (mode kalibrasi, lihat di bawah).

Driver berhenti otomatis kalau data LiDAR **atau** pose tidak datang lebih dari 0,5 detik.

### Kalibrasi stunt (lakukan SEBELUM training panjang)

Simulator 2D hanya memakai rumus sederhana untuk loop dan lompatan. Ukur batas sebenarnya di Gazebo:

```bash
ros2 launch rl_racer race.launch.py obstacles:=0 test_speed:=12
ros2 launch rl_racer race.launch.py obstacles:=0 test_speed:=13   # ulangi dengan beberapa kecepatan
```

Mobil ikut garis tengah tanpa policy, ngebut ke kecepatan `test_speed` sebelum loop dan ramp, lalu log menulis misalnya `[KALIBRASI] loop: kecepatan 12.9 m/s -> BERHASIL`. Kecepatan terendah yang berhasil:
- untuk loop -> isi `LOOP["min_speed"]` (tambah sedikit cadangan, misal +0,5 m/s)
- untuk ramp -> sesuaikan `RAMP["margin"]` sampai `stunts.ramp_min_speed()` sama dengan hasil Gazebo

Setelah angka berubah, buat zip baru dan training ulang (`NAMA_AGENT` baru).

## 3. Balapan antar agent (mode ghost)

Tiap anggota kelompok melatih agent sendiri di Colab dengan `SEED` berbeda, lalu agent-agent itu dibalapkan di Gazebo.

1. Ambil `policy.npz` dari `hasil_<nama>.zip` masing-masing, ganti namanya jadi `src/rl_racer/policies/<nama>.npz`.
2. Build dan jalankan (maksimal 4 agent):

```bash
colcon build --symlink-install && source install/setup.bash
ros2 launch rl_racer race.launch.py agents:=umar,budi,sari,dika laps:=3
```

- Tiap agent dapat mobil dengan warna sendiri (hijau, merah, oranye, putih). Semua mobil start sejajar.
- Mobil **saling tembus**, seperti ghost di Trackmania. Tiap mobil punya `collide_bitmask` berbeda, jadi tetap menabrak dinding dan obstacle tapi tidak menabrak mobil lain. LiDAR (0,81 m) juga tidak melihat mobil lain (tinggi 0,67 m). Karena itu agent hasil training sendirian tetap berlaku tanpa training ulang.
- Node `scoreboard` mencetak klasemen di terminal tiap ada lap selesai, termasuk urutan finis.
- Topic per agent: `/<nama>/scan`, `/<nama>/race/pose`, `/<nama>/cmd_vel`. Lap selesai diumumkan di `/race/laps`.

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

- `LOOP["min_speed"]`: kecepatan masuk loop minimal yang **dianggap berhasil di simulator 2D**. Teorinya √(5·g·R) ≈ 12,1 m/s untuk R = 3 m. Ukur angka sebenarnya di Gazebo, misalnya dengan memaksa kecepatan masuk tertentu lalu melihat apakah mobil jatuh. Masukkan hasilnya ke sini, lalu training ulang.
- `RAMP["gap"]`, `RAMP["angle_deg"]`, `RAMP["margin"]`: lebar celah, sudut ramp, dan cadangan jarak mendarat. Rumus lompatan ada di `stunts.ramp_landing`. Kecepatan minimumnya bisa dicek dengan `stunts.ramp_min_speed()`.
- `GRIP_ACCEL`: batas grip ban di simulator 2D. Kalau di Gazebo mobil sering selip di tikungan, turunkan lalu training ulang.
- `OBSTACLE_SIZE`, `SLALOM_CHANCE`: tingkat kesulitan obstacle.

**Penting:** setiap kali angka fisika (min_speed, gap, grip) atau isi observasi berubah, policy harus di-training ulang.

## Status

- [x] Simulator 2D, training PPO, export policy
- [x] World builder (dinding, loop, ramp, obstacle), launch, node driver; `colcon build` lolos
- [x] Aset 3D Kenney (mobil 4 warna, tribun, gerbang start, dekorasi)
- [x] RL mengatur kecepatan di loop & lompatan, obstacle procedural, training otomatis sampai target
- [x] Balapan ghost 1-4 agent + papan skor (launch diuji tanpa Gazebo)
- [ ] Training penuh di Colab (tiap anggota satu agent)
- [x] Perbaikan dari review pra-training (evaluasi lap/stunt, simpan aman, checkpoint, seed, notebook gagal-berhenti, sensor basi, start serentak, mode kalibrasi)
- [ ] Uji di Gazebo: dinamika loop & ramp, kalibrasi `LOOP["min_speed"]` & `RAMP["margin"]`, bitmask ghost, tampilan mesh

Fisika mobil diadaptasi dari contoh `vehicle_blue` Gazebo Sim (Apache-2.0, lisensi ada di `models/race_car`). Mesh 3D dari Kenney (CC0). Data trek dari rekonstruksi Sirkuit ITS v1.
