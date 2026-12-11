"""Training PPO di simulator GPU (gpu_env.py): ribuan mobil sekaligus, jauh lebih cepat dari train.py.

Contoh:
    python training/train_gpu.py --seed 1                       # output di training/output_gpu/
    python training/train_gpu.py --out /kaggle/working/hasil_budi --seed 2 --hours 11

Cara kerjanya sama dengan train.py: training per RONDE, setelah tiap ronde policy diuji
20 episode di simulator ACUAN CPU (race_env.py, bukan simulator GPU), policy terbaik disimpan,
berhenti kalau 20/20 episode lengkap. Dijalankan ulang = lanjut (seed & config harus sama).

Output sama dengan train.py (policy.npz, eval_history.json, learning_curve.png, run_info.json, ...),
ditambah ppo_gpu.pt (checkpoint untuk melanjutkan, disimpan tiap 2 juta langkah) dan best_model.pt.

PPO di sini ditulis sendiri (~100 baris) karena Stable-Baselines3 tidak dirancang untuk
simulator yang hidup di GPU. Jaringan dan hasilnya sama bentuknya dengan train.py.
"""
import argparse
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train import (ROOT, SEED_SPACING, describe, evaluate, final_evaluation,  # fungsi uji & simpan
                   prepare_output, record_round)

sys.path.insert(0, str(ROOT / "src" / "rl_racer"))
from rl_racer.gpu_env import EVENT_NAMES, GpuRaceEnv  # noqa: E402

# setelan PPO (mirip Stable-Baselines3 di train.py, disesuaikan untuk ribuan mobil)
HORIZON = 32          # langkah per mobil sebelum belajar (kecil = lebih sering belajar)
EPOCHS = 5            # berapa kali data yang sama dipakai belajar
MINIBATCHES = 4
GAMMA, LAMBDA = 0.99, 0.95
CLIP = 0.2
LEARNING_RATE = 3e-4
VALUE_COEF, MAX_GRAD_NORM = 0.5, 0.5


class ActorCritic(nn.Module):
    """Aktor 43 -> 64 -> 64 -> 2 (tanh) = bentuk yang sama dengan policy.npz; kritik menilai keadaan."""

    def __init__(self, n_obs=43, n_act=2):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(n_obs, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, n_act))
        self.critic = nn.Sequential(nn.Linear(n_obs, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.zeros(n_act))  # seberapa acak eksplorasinya
        for net, last_gain in ((self.actor, 0.01), (self.critic, 1.0)):  # inisialisasi seperti SB3
            for i, layer in enumerate(net[::2]):
                nn.init.orthogonal_(layer.weight, last_gain if i == 2 else 2 ** 0.5)
                nn.init.zeros_(layer.bias)

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


def export_policy(model, path):
    """Simpan bobot aktor sebagai policy.npz (format yang dibaca policy.Policy)."""
    layers = [model.actor[0], model.actor[2], model.actor[4]]
    np.savez(path, **{k: v for i, layer in enumerate(layers) for k, v in
                      ((f"w{i}", layer.weight.detach().cpu().numpy()), (f"b{i}", layer.bias.detach().cpu().numpy()))})


def collect(env, model, obs, stats):
    """Jalankan semua mobil HORIZON langkah, simpan pengalaman + hitung advantage (GAE)."""
    buf = {k: [] for k in ("obs", "actions", "logp", "values", "rewards", "dones")}
    for _ in range(HORIZON):
        with torch.no_grad():
            dist = model.dist(obs)
            action = dist.sample()
            buf["logp"].append(dist.log_prob(action).sum(-1))
            buf["values"].append(model.value(obs))
        next_obs, reward, crashed, truncated, final_obs, info = env.step(action)
        timeout = truncated & ~crashed  # waktu habis bukan salah mobil: tambahkan nilai keadaan terakhirnya
        if timeout.any():
            with torch.no_grad():
                reward = reward + GAMMA * model.value(final_obs) * timeout
        buf["obs"].append(obs)
        buf["actions"].append(action)
        buf["rewards"].append(reward)
        buf["dones"].append((crashed | truncated).float())
        stats["crashes"] += int(crashed.sum())
        stats["episodes"] += int((crashed | truncated).sum())
        for code in info["event"][info["event"] > 0].tolist():
            stats["events"][EVENT_NAMES[code]] += 1
        obs = next_obs
    data = {k: torch.stack(v) for k, v in buf.items()}

    with torch.no_grad():
        next_value = model.value(obs)
    advantages = torch.zeros_like(data["rewards"])
    gae = torch.zeros_like(next_value)
    for t in reversed(range(HORIZON)):
        not_done = 1.0 - data["dones"][t]
        delta = data["rewards"][t] + GAMMA * next_value * not_done - data["values"][t]
        gae = delta + GAMMA * LAMBDA * not_done * gae
        advantages[t] = gae
        next_value = data["values"][t]
    data["advantages"], data["returns"] = advantages, advantages + data["values"]
    return obs, {k: v.flatten(0, 1) for k, v in data.items()}


def learn(model, optimizer, data):
    n = len(data["obs"])
    for _ in range(EPOCHS):
        for idx in torch.randperm(n, device=data["obs"].device).chunk(MINIBATCHES):
            dist = model.dist(data["obs"][idx])
            ratio = (dist.log_prob(data["actions"][idx]).sum(-1) - data["logp"][idx]).exp()
            adv = data["advantages"][idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv).mean()
            value_loss = (model.value(data["obs"][idx]) - data["returns"][idx]).pow(2).mean()
            optimizer.zero_grad()
            (policy_loss + VALUE_COEF * value_loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()


def save_checkpoint(model, optimizer, steps, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "steps": steps}, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "training" / "output_gpu"), help="folder output")
    parser.add_argument("--max-steps", type=int, default=2_000_000_000, help="batas total langkah")
    parser.add_argument("--round", type=int, default=20_000_000, help="langkah per ronde sebelum diuji")
    parser.add_argument("--save-every", type=int, default=2_000_000, help="simpan checkpoint tiap N langkah")
    parser.add_argument("--envs", type=int, default=0, help="jumlah mobil sekaligus (0 = otomatis)")
    parser.add_argument("--hours", type=float, default=0, help="berhenti setelah N jam (0 = tanpa batas)")
    parser.add_argument("--seed", type=int, default=0, help="seed acak; beda orang = beda seed = beda agent")
    parser.add_argument("--fresh", action="store_true", help="mulai dari nol, abaikan checkpoint lama")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_envs = args.envs or (4096 if device == "cuda" else 256)
    torch.manual_seed(args.seed)
    print(f"Perangkat: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'tanpa GPU'}), "
          f"{n_envs} mobil sekaligus")

    out = Path(args.out)
    checkpoint_path = out / "ppo_gpu.pt"
    history, best = prepare_output(out, "gpu", args.seed, checkpoint_path.name, args.fresh)
    model = ActorCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, eps=1e-5)
    steps = 0
    if not args.fresh and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        steps = checkpoint["steps"]
        print(f"Melanjutkan training dari {steps:,} langkah")

    # seed simulator: dijarakkan per orang, dan berubah tiap kali dilanjutkan (skenario baru)
    env = GpuRaceEnv(n_envs, device=device, seed=args.seed * SEED_SPACING + len(history))
    obs = env.reset()
    t0 = time.time()
    while steps < args.max_steps:
        start = time.time()
        # satu putaran belajar = HORIZON x n_envs langkah, jadi target bisa terlewati sedikit
        round_end = min(steps + args.round, args.max_steps)
        next_save = steps + args.save_every
        stats = {"crashes": 0, "episodes": 0, "events": Counter()}
        while steps < round_end:
            obs, data = collect(env, model, obs, stats)
            learn(model, optimizer, data)
            steps += HORIZON * n_envs
            if steps >= next_save:  # checkpoint: kalau putus, paling hilang save_every langkah
                save_checkpoint(model, optimizer, steps, checkpoint_path)
                next_save = steps + args.save_every
        save_checkpoint(model, optimizer, steps, checkpoint_path)
        export_policy(model, out / "policy_latest.npz")
        train_time = time.time() - start

        report = evaluate(out / "policy_latest.npz")  # diuji di simulator acuan CPU
        report["timesteps"] = steps
        best, is_best = record_round(out, history, report, best,
                                     lambda folder: shutil.copy(checkpoint_path, folder / "best_model.pt"))
        crash_rate = stats["crashes"] / max(stats["episodes"], 1)
        print(f"[{steps / 1e6:6.0f} juta langkah, {args.round / train_time / 1e3:5.0f} rb langkah/s, "
              f"nabrak {crash_rate:4.0%} episode training] uji: {describe(report)}"
              f"{'  <- TERBAIK, disimpan' if is_best else ''}", flush=True)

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
