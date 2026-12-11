"""Training PPO di simulator 2D (CPU) sampai hasilnya (hampir) sempurna, lalu simpan semua output.
File ini juga berisi fungsi uji & simpan yang dipakai train_gpu.py.

Contoh:
    python training/train.py --seed 1               # output di training/output/
    python training/train.py --eval                 # cuma uji policy.npz yang ada di package

Cara kerjanya: training per RONDE (default 1 juta langkah, checkpoint tiap 200 ribu langkah).
Setelah tiap ronde policy diuji di 20 episode dengan obstacle acak (seed tetap, adil antar ronde).
Sebuah episode uji LENGKAP kalau mobil menyelesaikan >= 1 lap tanpa nabrak, berhasil melewati
loop DAN lompatan, dan tidak pernah gagal stunt. Policy terbaik = episode lengkap terbanyak.
Berhenti kalau 20/20 episode lengkap, batas langkah habis, atau batas waktu (--hours) tercapai.
Di akhir, policy terbaik diuji lagi di 20 seed LAIN (uji akhir), yang tidak dipakai untuk memilih.

Dijalankan ulang dengan --out yang sama = training LANJUT, asal seed & config sama
(dicek lewat run_info.json). Beda setelan -> pakai folder/NAMA_AGENT baru atau --fresh.

Isi folder output:
    policy.npz          policy TERBAIK -> taruh di src/rl_racer/rl_racer/policy.npz
    best_model.zip      model PPO terbaik
    ppo_model.zip       model PPO terakhir (dipakai untuk melanjutkan)
    eval_history.json   hasil uji tiap ronde
    eval_report.txt     ringkasan policy terbaik + uji akhir
    final_eval.json     uji akhir di seed terpisah
    learning_curve.png  grafik perkembangan training
    config_used.py      salinan config.py saat training dimulai
    run_info.json       seed, config, versi Python/library, versi kode
"""
import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "src" / "rl_racer" / "rl_racer" / "config.py"
sys.path.insert(0, str(ROOT / "src" / "rl_racer"))  # supaya `import rl_racer` jalan tanpa ROS

from rl_racer.policy import POLICY_PATH, Policy  # noqa: E402
from rl_racer.race_env import RaceEnv  # noqa: E402

EVAL_EPISODES = 20
EVAL_SEED = 10_000   # seed uji tiap ronde (untuk memilih policy terbaik)
FINAL_SEED = 50_000  # seed uji akhir, terpisah dari seed pemilihan
SEED_SPACING = 1000  # simulator ke-i memakai seed*1000+i -> seed 1, 2, 3, 4 tidak saling tumpang tindih


# ============================ uji policy ============================
def run_episode(policy, env, seed):
    """Satu episode uji. Kembalikan apa saja yang terjadi."""
    obs, _ = env.reset(seed=seed)
    result = dict(crashed=False, distance=0.0, loop_ok=0, loop_fail=0, jump_ok=0, jump_fail=0)
    speeds, done = [], False
    while not done:
        obs, _, crashed, truncated, info = env.step(policy(obs))
        result["distance"] += info["progress"]
        speeds.append(env.speed)
        event = info["event"]
        if event:
            kind = "loop" if event.startswith("loop") else "jump"
            result[f"{kind}_{'ok' if 'berhasil' in event else 'fail'}"] += 1
        done = crashed or truncated
    result["crashed"] = bool(crashed)
    result["laps"] = int(result["distance"] // env.track.length)
    result["mean_speed"] = float(np.mean(speeds))
    return result


def summarize(results):
    """Ringkas hasil banyak episode jadi satu laporan."""
    def complete(r):  # >= 1 lap, tanpa nabrak, loop & lompatan dilewati, tidak pernah gagal stunt
        return (not r["crashed"] and r["laps"] >= 1 and r["loop_ok"] > 0 and r["jump_ok"] > 0
                and r["loop_fail"] == 0 and r["jump_fail"] == 0)

    total = {k: sum(r[k] for r in results) for k in ("loop_ok", "loop_fail", "jump_ok", "jump_fail", "laps")}
    report = dict(
        episodes=len(results),
        complete=sum(complete(r) for r in results),
        crashes=sum(r["crashed"] for r in results),
        stalled=sum(not r["crashed"] and r["distance"] < 100 for r in results),  # diam/merayap sampai waktu habis
        mean_distance_m=float(np.mean([r["distance"] for r in results])),
        mean_speed=float(np.mean([r["mean_speed"] for r in results])),
        **total,
    )
    report["stunt_ok"] = total["loop_ok"] + total["jump_ok"]
    report["stunt_fail"] = total["loop_fail"] + total["jump_fail"]
    report["perfect"] = report["complete"] == len(results)
    return report


def evaluate(path, episodes=EVAL_EPISODES, first_seed=EVAL_SEED, verbose=False):
    """Uji policy di simulator ACUAN (race_env.py, CPU)."""
    policy, env = Policy(path), RaceEnv()
    results = []
    for ep in range(episodes):
        results.append(run_episode(policy, env, first_seed + ep))
        if verbose:
            r = results[-1]
            print(f"  episode {ep:2d}: {r['distance']:7.1f} m, {r['laps']} lap, "
                  f"{'NABRAK' if r['crashed'] else 'selamat'}")
    return summarize(results)


def score(report):
    """Untuk memilih policy terbaik: episode lengkap terbanyak, lalu sedikit nabrak, lalu jarak."""
    return (report.get("complete", 0), -report["crashes"], -report.get("stunt_fail", 0), report["mean_distance_m"])


def describe(report):
    return (f"{report.get('complete', 0)}/{report['episodes']} lengkap, nabrak {report['crashes']}, "
            f"macet {report.get('stalled', 0)}, loop {report.get('loop_ok', 0)} ok/{report.get('loop_fail', 0)} gagal, "
            f"lompat {report.get('jump_ok', 0)} ok/{report.get('jump_fail', 0)} gagal, "
            f"rata-rata {report['mean_distance_m']:.0f} m @ {report['mean_speed']:.1f} m/s")


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [h["timesteps"] / 1e6 for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(steps, [h.get("complete", 0) for h in history], "o-", label="lengkap")
    axes[0].plot(steps, [h["crashes"] for h in history], "o-", label="nabrak")
    axes[0].set(title=f"Episode uji (dari {EVAL_EPISODES})", xlabel="juta langkah")
    axes[0].legend()
    axes[1].plot(steps, [h["stunt_ok"] for h in history], "o-", label="berhasil")
    axes[1].plot(steps, [h["stunt_fail"] for h in history], "o-", label="gagal")
    axes[1].set(title="Stunt (loop + lompatan)", xlabel="juta langkah")
    axes[1].legend()
    axes[2].plot(steps, [h["mean_distance_m"] for h in history], "o-")
    axes[2].set(title="Rata-rata jarak per episode (m)", xlabel="juta langkah")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ============================ simpan & lanjutkan ============================
def write_atomic(path, text):
    """Tulis ke file sementara lalu ganti sekaligus: file tidak pernah setengah jadi."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def code_version():
    version_file = ROOT / "VERSION.txt"  # ditulis tools/make_zip.py ke dalam zip
    if version_file.exists():
        return version_file.read_text().strip()
    try:
        return subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "tidak diketahui"


def run_info(trainer, seed):
    versions = {"python": platform.python_version()}
    for package in ("numpy", "torch", "stable-baselines3", "gymnasium"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return dict(trainer=trainer, seed=seed, config=CONFIG_PATH.read_text().replace("\r\n", "\n"),
                versions=versions, code=code_version())


def prepare_output(out, trainer, seed, checkpoint_name, fresh):
    """Siapkan folder output. Kalau melanjutkan, pastikan setelannya sama. Kembalikan (history, best)."""
    out.mkdir(parents=True, exist_ok=True)
    info, info_path = run_info(trainer, seed), out / "run_info.json"
    if fresh or not (out / checkpoint_name).exists():  # mulai baru
        write_atomic(info_path, json.dumps(info, indent=1))
        shutil.copy(CONFIG_PATH, out / "config_used.py")
        for old in ("eval_history.json", "policy.npz"):  # sisa run lama tidak boleh ikut dibandingkan
            (out / old).unlink(missing_ok=True)
        return [], None

    old = json.loads(info_path.read_text()) if info_path.exists() else None
    if old is None:
        raise SystemExit(f"{out} berisi model tanpa run_info.json (versi lama). "
                         "Pakai NAMA_AGENT / folder output baru, atau --fresh.")
    for key, label in (("trainer", "jenis trainer (CPU/GPU)"), ("seed", "SEED"), ("config", "config.py")):
        if old[key] != info[key]:
            raise SystemExit(f"{out} berisi training dengan {label} berbeda dari sekarang. "
                             "Pakai NAMA_AGENT / folder output baru, atau --fresh untuk menimpa.")
    if (old["versions"], old["code"]) != (info["versions"], info["code"]):
        print(f"PERINGATAN: versi library/kode berbeda dari awal run.\n  dulu: {old['versions']} {old['code']}\n"
              f"  kini: {info['versions']} {info['code']}")
    history_path = out / "eval_history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    # policy.npz hilang (misal terputus saat menyimpan) -> ronde berikutnya otomatis jadi "terbaik" lagi
    best = max(history, key=score) if history and (out / "policy.npz").exists() else None
    return history, best


def record_round(out, history, report, best, save_best_model):
    """Simpan hasil satu ronde. Urutan sengaja: policy & model terbaik dulu, riwayat PALING AKHIR.
    Jadi kalau terputus di tengah, riwayat tidak pernah menunjuk policy yang belum tersimpan."""
    is_best = best is None or score(report) > score(best)
    if is_best:
        shutil.copy(out / "policy_latest.npz", out / "policy.tmp.npz")
        os.replace(out / "policy.tmp.npz", out / "policy.npz")
        save_best_model(out)
        write_atomic(out / "eval_report.txt",
                     f"Policy terbaik pada {report['timesteps']:,} langkah\n{describe(report)}\n")
        shutil.copy(out / "policy.npz", POLICY_PATH)
    history.append(report)
    write_atomic(out / "eval_history.json", json.dumps(history, indent=1))
    plot_history(history, out / "learning_curve.png")
    return (report if is_best else best), is_best


def final_evaluation(out):
    """Uji akhir policy terbaik di seed yang TIDAK dipakai untuk memilihnya."""
    report = evaluate(out / "policy.npz", first_seed=FINAL_SEED)
    write_atomic(out / "final_eval.json", json.dumps(report, indent=1))
    text = (out / "eval_report.txt").read_text() if (out / "eval_report.txt").exists() else ""
    write_atomic(out / "eval_report.txt", text + f"Uji akhir (seed terpisah): {describe(report)}\n")
    print(f"Uji akhir (seed terpisah): {describe(report)}")


# ============================ training CPU (Stable-Baselines3) ============================
def export_policy(model, path):
    """Ambil bobot jaringan aktor PPO dan simpan sebagai numpy (.npz)."""
    actor = model.policy
    layers = [actor.mlp_extractor.policy_net[0], actor.mlp_extractor.policy_net[2], actor.action_net]
    weights = {}
    for i, layer in enumerate(layers):
        weights[f"w{i}"] = layer.weight.detach().cpu().numpy()
        weights[f"b{i}"] = layer.bias.detach().cpu().numpy()
    np.savez(path, **weights)


def save_sb3(model, path):
    tmp = path.with_name(path.stem + ".tmp.zip")
    model.save(tmp)
    os.replace(tmp, path)


def main():
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "training" / "output"), help="folder output")
    parser.add_argument("--max-steps", type=int, default=20_000_000, help="batas total langkah training")
    parser.add_argument("--round", type=int, default=1_000_000, help="langkah per ronde sebelum diuji")
    parser.add_argument("--save-every", type=int, default=200_000, help="simpan checkpoint tiap N langkah")
    parser.add_argument("--envs", type=int, default=4, help="jumlah simulator paralel (~jumlah core CPU)")
    parser.add_argument("--hours", type=float, default=0, help="berhenti setelah N jam (0 = tanpa batas)")
    parser.add_argument("--seed", type=int, default=0, help="seed acak; beda orang = beda seed = beda agent")
    parser.add_argument("--fresh", action="store_true", help="mulai dari nol, abaikan model lama")
    parser.add_argument("--eval", action="store_true", help="hanya uji policy.npz di package")
    args = parser.parse_args()

    if args.eval:
        print(describe(evaluate(POLICY_PATH, verbose=True)))
        return

    out = Path(args.out)
    history, best = prepare_output(out, "cpu", args.seed, "ppo_model.zip", args.fresh)
    # Linux/Colab: tiap simulator di proses sendiri (cepat). Windows: satu proses (hemat memori).
    vec_cls = SubprocVecEnv if os.name != "nt" and args.envs > 1 else DummyVecEnv
    env = make_vec_env(RaceEnv, n_envs=args.envs, vec_env_cls=vec_cls, seed=args.seed * SEED_SPACING)
    if not args.fresh and (out / "ppo_model.zip").exists():
        model = PPO.load(out / "ppo_model.zip", env=env, device="cpu")
        print(f"Melanjutkan training dari {model.num_timesteps:,} langkah")
    else:
        model = PPO("MlpPolicy", env, device="cpu", verbose=0, seed=args.seed,
                    policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh),
                    n_steps=1024, batch_size=256, learning_rate=3e-4, gamma=0.99)

    t0 = time.time()
    while model.num_timesteps < args.max_steps:
        start = time.time()
        # PPO selalu mengumpulkan rollout utuh (1024 x envs langkah), jadi bisa lewat sedikit dari target
        round_end = min(model.num_timesteps + args.round, args.max_steps)
        while model.num_timesteps < round_end:
            model.learn(min(args.save_every, round_end - model.num_timesteps), reset_num_timesteps=False)
            save_sb3(model, out / "ppo_model.zip")  # checkpoint: kalau putus, paling hilang save_every langkah
        export_policy(model, out / "policy_latest.npz")

        report = evaluate(out / "policy_latest.npz")
        report["timesteps"] = int(model.num_timesteps)
        best, is_best = record_round(out, history, report, best,
                                     lambda folder: save_sb3(model, folder / "best_model.zip"))
        print(f"[{model.num_timesteps / 1e6:5.1f} juta langkah, {time.time() - start:4.0f} s] "
              f"{describe(report)}{'  <- TERBAIK, disimpan' if is_best else ''}", flush=True)

        if report["perfect"]:
            print("TARGET TERCAPAI: 20/20 episode lengkap (lap selesai, loop & lompatan berhasil, tanpa nabrak).")
            break
        if args.hours and time.time() - t0 > args.hours * 3600:
            print(f"Batas waktu {args.hours} jam tercapai, berhenti (jalankan lagi untuk melanjutkan).")
            break
    if best and (out / "policy.npz").exists():
        print(f"Selesai. Policy terbaik (uji pemilihan): {describe(best)}")
        final_evaluation(out)
    print(f"Semua output ada di: {out}")


if __name__ == "__main__":
    main()
