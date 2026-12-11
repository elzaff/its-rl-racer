"""Training PPO di simulator 2D, lalu simpan policy.npz untuk dipakai di Gazebo.

Contoh:
    python training/train.py --steps 2000000          # training baru
    python training/train.py --steps 1000000 --resume # lanjutkan training sebelumnya
    python training/train.py --eval                   # cuma uji policy yang sudah ada

Bisa dijalankan di laptop maupun Google Colab (lihat training/colab.ipynb).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl_racer"))  # supaya `import rl_racer` jalan tanpa ROS

from rl_racer.policy import POLICY_PATH, Policy  # noqa: E402
from rl_racer.race_env import RaceEnv  # noqa: E402

RUN_DIR = ROOT / "training" / "runs"
MODEL_PATH = RUN_DIR / "ppo_model.zip"


def export_policy(model, path=POLICY_PATH):
    """Ambil bobot jaringan aktor PPO dan simpan sebagai numpy (.npz)."""
    actor = model.policy
    layers = [actor.mlp_extractor.policy_net[0], actor.mlp_extractor.policy_net[2], actor.action_net]
    weights = {}
    for i, layer in enumerate(layers):
        weights[f"w{i}"] = layer.weight.detach().cpu().numpy()
        weights[f"b{i}"] = layer.bias.detach().cpu().numpy()
    np.savez(path, **weights)
    print(f"Policy disimpan ke {path}")


def evaluate(episodes=5):
    """Jalankan policy.npz di simulator 2D dan laporkan jarak tempuh + tabrakan."""
    policy, env = Policy(), RaceEnv()
    for ep in range(episodes):
        obs, _ = env.reset(seed=1000 + ep)
        distance, done = 0.0, False
        while not done:
            obs, _, crashed, truncated, info = env.step(policy(obs))
            distance += info["progress"]
            done = crashed or truncated
        result = "NABRAK" if crashed else "selamat"
        print(f"episode {ep}: {distance:7.1f} m ({distance / env.track.length:.2f} lap), {result}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2_000_000, help="total langkah training")
    parser.add_argument("--envs", type=int, default=8, help="jumlah simulator paralel")
    parser.add_argument("--resume", action="store_true", help="lanjutkan dari runs/ppo_model.zip")
    parser.add_argument("--eval", action="store_true", help="hanya evaluasi policy.npz")
    args = parser.parse_args()

    if args.eval:
        evaluate()
        return

    env = make_vec_env(RaceEnv, n_envs=args.envs)
    if args.resume:
        model = PPO.load(MODEL_PATH, env=env, device="cpu")
    else:
        model = PPO(
            "MlpPolicy", env, device="cpu", verbose=1,
            policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh),
            n_steps=1024, batch_size=256, learning_rate=3e-4, gamma=0.99,
        )
    # simpan checkpoint berkala, jaga-jaga kalau sesi Colab putus
    checkpoint = CheckpointCallback(save_freq=max(100_000 // args.envs, 1), save_path=str(RUN_DIR),
                                    name_prefix="checkpoint")
    try:
        model.learn(args.steps, callback=checkpoint, reset_num_timesteps=not args.resume)
    finally:  # tetap simpan walau training dihentikan (Ctrl+C / stop di Colab)
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        model.save(MODEL_PATH)
        export_policy(model)
    evaluate()


if __name__ == "__main__":
    main()
