"""Training PPO di simulator 2D sampai hasilnya (hampir) sempurna, lalu simpan semua output.

Contoh:
    python training/train.py                      # training otomatis, output di training/output/
    python training/train.py --out /content/drive/MyDrive/its-rl-racer/budi --seed 2   # (Colab + Drive)
    python training/train.py --eval               # cuma uji policy.npz yang sudah ada

Cara kerjanya: training per RONDE (default 1 juta langkah). Setelah tiap ronde policy
diuji di 20 episode dengan obstacle acak (seed tetap, jadi adil dibandingkan antar ronde).
Policy terbaik disimpan. Berhenti kalau TARGET tercapai atau batas langkah habis:
    TARGET = 20/20 episode tanpa nabrak, semua loop & lompatan berhasil.
Kalau dijalankan ulang dengan --out yang sama, training LANJUT dari yang terakhir
(aman kalau Colab putus).

Isi folder output:
    policy.npz          policy TERBAIK -> taruh di src/rl_racer/rl_racer/policy.npz
    best_model.zip      model PPO terbaik (bisa dilanjutkan training-nya)
    ppo_model.zip       model PPO terakhir (dipakai untuk melanjutkan)
    eval_history.json   hasil uji tiap ronde
    eval_report.txt     ringkasan hasil uji policy terbaik
    learning_curve.png  grafik perkembangan training
    config_used.py      salinan config.py saat training (untuk cek kecocokan)
"""
import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl_racer"))  # supaya `import rl_racer` jalan tanpa ROS

from rl_racer.policy import POLICY_PATH, Policy  # noqa: E402
from rl_racer.race_env import RaceEnv  # noqa: E402

EVAL_EPISODES = 20
EVAL_SEED = 10_000  # seed tetap: semua ronde diuji di 20 susunan obstacle yang sama


def export_policy(model, path):
    """Ambil bobot jaringan aktor PPO dan simpan sebagai numpy (.npz)."""
    actor = model.policy
    layers = [actor.mlp_extractor.policy_net[0], actor.mlp_extractor.policy_net[2], actor.action_net]
    weights = {}
    for i, layer in enumerate(layers):
        weights[f"w{i}"] = layer.weight.detach().cpu().numpy()
        weights[f"b{i}"] = layer.bias.detach().cpu().numpy()
    np.savez(path, **weights)


def evaluate(path, episodes=EVAL_EPISODES, verbose=False):
    """Uji policy di simulator 2D. Kembalikan ringkasan angka."""
    policy, env = Policy(path), RaceEnv()
    crashes, distances, speeds, events = 0, [], [], Counter()
    for ep in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED + ep)
        distance, done = 0.0, False
        while not done:
            obs, _, crashed, truncated, info = env.step(policy(obs))
            distance += info["progress"]
            speeds.append(env.speed)
            if info["event"]:
                events[info["event"]] += 1
            done = crashed or truncated
        crashes += crashed
        distances.append(distance)
        if verbose:
            print(f"  episode {ep:2d}: {distance:7.1f} m, {'NABRAK' if crashed else 'selamat'}")
    stunt_ok = sum(n for e, n in events.items() if "berhasil" in e)
    stunt_fail = sum(n for e, n in events.items() if "gagal" in e)
    return dict(episodes=episodes, crashes=int(crashes), stunt_ok=stunt_ok, stunt_fail=stunt_fail,
                mean_distance_m=float(np.mean(distances)), mean_speed=float(np.mean(speeds)),
                events=dict(events), perfect=bool(crashes == 0 and stunt_fail == 0 and stunt_ok > 0))


def score(report):
    """Angka untuk memilih policy terbaik: utamakan tidak nabrak (gagal stunt = nabrak), lalu jarak."""
    return (-report["crashes"], report["mean_distance_m"])


def describe(report):
    return (f"{report['episodes'] - report['crashes']}/{report['episodes']} selamat, "
            f"stunt {report['stunt_ok']} berhasil / {report['stunt_fail']} gagal, "
            f"rata-rata {report['mean_distance_m']:.0f} m @ {report['mean_speed']:.1f} m/s")


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [h["timesteps"] / 1e6 for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(steps, [h["episodes"] - h["crashes"] for h in history], "o-")
    axes[0].set(title=f"Episode selamat (dari {EVAL_EPISODES})", xlabel="juta langkah")
    axes[1].plot(steps, [h["stunt_ok"] for h in history], "o-", label="berhasil")
    axes[1].plot(steps, [h["stunt_fail"] for h in history], "o-", label="gagal")
    axes[1].set(title="Stunt (loop + lompatan)", xlabel="juta langkah")
    axes[1].legend()
    axes[2].plot(steps, [h["mean_distance_m"] for h in history], "o-")
    axes[2].set(title="Rata-rata jarak per episode (m)", xlabel="juta langkah")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "training" / "output"), help="folder output")
    parser.add_argument("--max-steps", type=int, default=20_000_000, help="batas total langkah training")
    parser.add_argument("--round", type=int, default=1_000_000, help="langkah per ronde sebelum diuji")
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
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "src" / "rl_racer" / "rl_racer" / "config.py", out / "config_used.py")
    history_path, model_path = out / "eval_history.json", out / "ppo_model.zip"
    history = [] if args.fresh or not history_path.exists() else json.loads(history_path.read_text())

    # Linux/Colab: tiap simulator di proses sendiri (cepat). Windows: satu proses (hemat memori).
    vec_cls = SubprocVecEnv if os.name != "nt" and args.envs > 1 else DummyVecEnv
    env = make_vec_env(RaceEnv, n_envs=args.envs, vec_env_cls=vec_cls, seed=args.seed)
    if model_path.exists() and not args.fresh:
        model = PPO.load(model_path, env=env, device="cpu")
        print(f"Melanjutkan training dari {model.num_timesteps:,} langkah")
    else:
        model = PPO("MlpPolicy", env, device="cpu", verbose=0, seed=args.seed,
                    policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh),
                    n_steps=1024, batch_size=256, learning_rate=3e-4, gamma=0.99)

    best = max(history, key=score) if history else None
    t0 = time.time()
    while model.num_timesteps < args.max_steps:
        start = time.time()
        model.learn(args.round, reset_num_timesteps=False)
        model.save(model_path)
        export_policy(model, out / "policy_latest.npz")

        report = evaluate(out / "policy_latest.npz")
        report["timesteps"] = int(model.num_timesteps)
        history.append(report)
        history_path.write_text(json.dumps(history, indent=1))
        plot_history(history, out / "learning_curve.png")

        tag = ""
        if best is None or score(report) > score(best):
            best, tag = report, "  <- TERBAIK, disimpan"
            shutil.copy(out / "policy_latest.npz", out / "policy.npz")
            shutil.copy(out / "policy_latest.npz", POLICY_PATH)
            model.save(out / "best_model.zip")
            (out / "eval_report.txt").write_text(
                f"Policy terbaik pada {report['timesteps']:,} langkah\n{describe(report)}\n"
                f"Kejadian stunt: {report['events']}\n")
        print(f"[{model.num_timesteps / 1e6:5.1f} juta langkah, {time.time() - start:4.0f} s] "
              f"{describe(report)}{tag}", flush=True)

        if report["perfect"]:
            print("TARGET TERCAPAI: semua episode selamat dan semua stunt berhasil.")
            break
        if args.hours and time.time() - t0 > args.hours * 3600:
            print(f"Batas waktu {args.hours} jam tercapai, berhenti (jalankan lagi untuk melanjutkan).")
            break
    print(f"Selesai. Policy terbaik: {describe(best)}")
    print(f"Semua output ada di: {out}")


if __name__ == "__main__":
    main()
