"""GPU PPO trainer & multi-agent benchmark for ITS Racer Path A2 (Semi-RL).

Examples:
    python training/train.py --agent umar --seed 1
    python training/train.py --eval src/its_racer/policies/umar.npz
    python training/train.py --compare
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "its_racer"))
sys.path.insert(0, str(TRAIN_DIR))

from gpu_env import DUMMY_SEG, V15RaceEnvGPU  # noqa: E402
from its_racer.circuit import place_boxes  # noqa: E402
from its_racer.rl_driver import CONTROL_DT, OBS_DIM, SAFE_GRIP_ACCEL, Policy  # noqa: E402
from its_racer.settings import BOX_SLOTS  # noqa: E402
from sim_env import BOX_SIZE, V15RaceEnv, box_edges  # noqa: E402

POLICIES_DIR = ROOT / "src" / "its_racer" / "policies"

# 10 full-lap benchmark layouts: (seed, boxes)
BENCHMARK_CASES = [
    (2, 0), (2, 1), (86, 1), (42, 5), (67, 5),
    (10, 8), (20, 9), (30, 10), (40, 11), (50, 11),
]
LAP_TIMEOUT_STEPS = 6000  # 300 sim seconds at 20 Hz
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def layer_init(layer, std=math.sqrt(2.0), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """PPO Actor-Critic: 42 -> hidden (tanh) -> hidden (tanh) -> 2, matching rl_driver.Policy."""

    def __init__(self, obs_dim=OBS_DIM, act_dim=2, hidden=256):
        super().__init__()
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), std=0.01),
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def get_value(self, obs):
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(self, obs, action=None):
        mean = self.actor(obs)
        self._last_mean = mean
        log_std = self.log_std
        std = log_std.exp()
        if action is None:
            action = mean + std * torch.randn_like(mean)
        z = (action - mean) / std
        log_prob = (-0.5 * z * z - log_std - HALF_LOG_2PI).sum(-1)
        entropy = (0.5 + HALF_LOG_2PI + log_std).sum()
        return action, log_prob, entropy, self.critic(obs).squeeze(-1)


def export_policy(agent, path, max_speed=16.0, safe_grip=SAFE_GRIP_ACCEL, adaptive_aim=True):
    layers = [agent.actor[0], agent.actor[2], agent.actor[4]]
    weights = {
        "max_speed": np.float32(max_speed),
        "safe_grip": np.float32(safe_grip),
        "adaptive_aim": np.float32(1.0 if adaptive_aim else 0.0),
    }
    for i, layer in enumerate(layers):
        weights[f"w{i}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        weights[f"b{i}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    np.savez(path, **weights)


def evaluate_cpu(policy_path, verbose=False):
    """Canonical single-env CPU evaluation on all 10 full-lap benchmark layouts."""
    policy = Policy(policy_path)
    env = V15RaceEnv(max_steps=LAP_TIMEOUT_STEPS, lidar_noise=0.0,
                     max_speed=policy.max_speed, safe_grip=policy.safe_grip,
                     adaptive_aim=policy.adaptive_aim)

    finished_times = []
    distances = []
    speeds = []
    total_time = 0.0
    seed42_5box_s = None
    details = []

    for seed, boxes in BENCHMARK_CASES:
        obs, _ = env.reset(seed=seed, boxes=boxes, start_line=True)
        dist = 0.0
        steps = 0
        crashed = False
        finished = False
        while steps < LAP_TIMEOUT_STEPS:
            obs, _, crashed, truncated, info = env.step(policy(obs))
            dist += info["progress"]
            speeds.append(env.speed)
            steps += 1
            if crashed:
                break
            if dist >= env.length - 2.0:
                finished = True
                break
            if truncated:
                break

        lap_s = steps * CONTROL_DT if finished else None
        if finished:
            finished_times.append(lap_s)
            total_time += lap_s
            if (seed, boxes) == (42, 5):
                seed42_5box_s = lap_s
        else:
            total_time += LAP_TIMEOUT_STEPS * CONTROL_DT

        distances.append(dist)
        status = f"FINISHED {lap_s:6.2f}s" if finished else ("CRASH" if crashed else "TIMEOUT")
        details.append(dict(seed=seed, boxes=boxes, finished=finished, lap_s=lap_s, dist_m=dist, status=status))
        if verbose:
            print(f"  seed={seed:2d} boxes={boxes:2d} -> {status:16s} ({dist:6.1f} m)")

    mean_lap = float(np.mean(finished_times)) if finished_times else None
    return dict(
        episodes=len(BENCHMARK_CASES),
        finished=len(finished_times),
        mean_lap_time_s=mean_lap,
        total_time_s=float(total_time),
        seed42_5box_s=seed42_5box_s,
        mean_distance_m=float(np.mean(distances)),
        mean_speed_mps=float(np.mean(speeds)) if speeds else 0.0,
        max_speed=policy.max_speed,
        safe_grip=policy.safe_grip,
        details=details,
    )


def evaluate(policy_path, verbose=False, device="auto"):
    """Fast batched PyTorch evaluation on all 10 full-lap benchmark layouts."""
    policy = Policy(policy_path)
    eval_dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    n = len(BENCHMARK_CASES)
    env = V15RaceEnvGPU(
        num_envs=n, max_steps=LAP_TIMEOUT_STEPS, lidar_noise=0.0,
        device=eval_dev, pool_size=0, max_speed=policy.max_speed, safe_grip=policy.safe_grip,
        domain_rand=False, adaptive_aim=policy.adaptive_aim, auto_reset=False, use_compile=False,
    )

    env.obs_seg[:] = torch.tensor(DUMMY_SEG, device=eval_dev)
    for i, (seed, boxes) in enumerate(BENCHMARK_CASES):
        b_list = place_boxes(env.raw_track, BOX_SLOTS, boxes, seed)
        if b_list:
            segs = np.vstack([box_edges(b["x"], b["y"], b["yaw"], BOX_SIZE) for b in b_list]).astype(np.float32)
            env.obs_seg[i, :len(segs)] = torch.from_numpy(segs).to(eval_dev)

    env.x.fill_(float(env.raw_track[0]["x_m"]))
    env.y.fill_(float(env.raw_track[0]["y_m"]))
    env.yaw.fill_(float(env.raw_track[0]["yaw_rad"]))
    env.steer.zero_()
    env.speed.zero_()
    env.last_action.zero_()
    env.steps.zero_()
    env.index = env._nearest_index(env.x, env.y)
    obs = env.observe()

    layers = [(torch.tensor(w, device=eval_dev), torch.tensor(b, device=eval_dev)) for w, b in policy.layers]
    alive = torch.ones(n, dtype=torch.bool, device=eval_dev)
    finished = torch.zeros(n, dtype=torch.bool, device=eval_dev)
    crashed_flag = torch.zeros(n, dtype=torch.bool, device=eval_dev)
    dist = torch.zeros(n, dtype=torch.float32, device=eval_dev)
    lap_steps = torch.zeros(n, dtype=torch.long, device=eval_dev)
    speed_sum = torch.zeros((), dtype=torch.float32, device=eval_dev)
    speed_count = torch.zeros((), dtype=torch.long, device=eval_dev)

    with torch.no_grad():
        for step in range(1, LAP_TIMEOUT_STEPS + 1):
            h = obs
            for li, (w, b) in enumerate(layers):
                h = h @ w.T + b
                if li < 2:
                    h = torch.tanh(h)
            act = torch.clamp(h, -1.0, 1.0)
            obs, _, cr, _, _ = env.step(act)

            dist = torch.where(alive, dist + env.last_progress, dist)
            speed_sum = speed_sum + torch.where(alive, env.speed, 0.0).sum()
            speed_count = speed_count + alive.sum()

            hit_crash = alive & cr
            hit_finish = alive & (~cr) & (dist >= env.track_length - 2.0)
            crashed_flag = crashed_flag | hit_crash
            finished = finished | hit_finish
            lap_steps = torch.where(hit_finish, step, lap_steps)
            alive = alive & (~hit_crash) & (~hit_finish)
            if step % 50 == 0 and not alive.any():
                break

    fin_np = finished.cpu().numpy()
    cr_np = crashed_flag.cpu().numpy()
    dist_np = dist.cpu().numpy()
    steps_np = lap_steps.cpu().numpy()
    sp_cnt = int(speed_count.item())
    mean_speed = float(speed_sum.item() / sp_cnt) if sp_cnt > 0 else 0.0

    finished_times = []
    total_time = 0.0
    seed42_5box_s = None
    details = []
    for i, (seed, boxes) in enumerate(BENCHMARK_CASES):
        fin = bool(fin_np[i])
        lap_s = float(steps_np[i] * CONTROL_DT) if fin else None
        if fin:
            finished_times.append(lap_s)
            total_time += lap_s
            if (seed, boxes) == (42, 5):
                seed42_5box_s = lap_s
        else:
            total_time += LAP_TIMEOUT_STEPS * CONTROL_DT
        status = f"FINISHED {lap_s:6.2f}s" if fin else ("CRASH" if cr_np[i] else "TIMEOUT")
        details.append(dict(seed=seed, boxes=boxes, finished=fin, lap_s=lap_s, dist_m=float(dist_np[i]), status=status))
        if verbose:
            print(f"  seed={seed:2d} boxes={boxes:2d} -> {status:16s} ({dist_np[i]:6.1f} m)")

    mean_lap = float(np.mean(finished_times)) if finished_times else None
    return dict(
        episodes=n,
        finished=len(finished_times),
        mean_lap_time_s=mean_lap,
        total_time_s=float(total_time),
        seed42_5box_s=seed42_5box_s,
        mean_distance_m=float(np.mean(dist_np)),
        mean_speed_mps=mean_speed,
        max_speed=policy.max_speed,
        safe_grip=policy.safe_grip,
        details=details,
    )


def score(report):
    return (report["finished"], -report["total_time_s"], report["mean_distance_m"])


def describe(report):
    lap_str = f"{report['mean_lap_time_s']:.1f}s" if report["mean_lap_time_s"] is not None else "n/a"
    s42 = f", 42/5={report['seed42_5box_s']:.1f}s" if report["seed42_5box_s"] is not None else ""
    ms = f" max={report['max_speed']:.0f}" if "max_speed" in report else ""
    return (f"{report['finished']}/{report['episodes']} laps, mean_lap={lap_str}{s42}, "
            f"avg_dist={report['mean_distance_m']:.0f}m @ {report['mean_speed_mps']:.1f} m/s{ms}")


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [h["timesteps"] / 1e6 for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(steps, [h["finished"] for h in history], "o-")
    axes[0].set(title=f"Laps Finished (out of {len(BENCHMARK_CASES)})", xlabel="M steps", ylim=(-0.5, len(BENCHMARK_CASES) + 0.5))
    axes[1].plot(steps, [h["mean_lap_time_s"] if h["mean_lap_time_s"] is not None else np.nan for h in history], "o-")
    axes[1].set(title="Mean Lap Time (s, lower=faster)", xlabel="M steps")
    axes[2].plot(steps, [h["mean_distance_m"] for h in history], "o-")
    axes[2].set(title="Mean Distance (m)", xlabel="M steps")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def compare_policies(paths=None):
    """Evaluate all agent policies and print a ranked leaderboard."""
    if not paths:
        paths = sorted(POLICIES_DIR.glob("*.npz"))
    if not paths:
        print(f"No .npz policies found in {POLICIES_DIR}")
        return
    results = []
    for p in paths:
        p = Path(p)
        rep = evaluate(p, verbose=False)
        results.append((p, rep))
    results.sort(key=lambda item: score(item[1]), reverse=True)
    print("\n=== AGENT LEADERBOARD (10-lap V1.5 Benchmark) ===")
    for rank, (p, rep) in enumerate(results, 1):
        print(f"{rank:2d}. {p.stem:16s} | {describe(rep)}")


def train_round(env, agent, optimizer, next_obs, round_steps, n_steps,
                gamma=0.99, gae_lambda=0.95, clip_coef=0.2, ent_coef=0.001,
                vf_coef=0.5, sat_coef=0.1, update_epochs=4, max_grad_norm=0.5,
                base_lr=None, cur_timesteps=0, max_steps=0):
    device = env.device
    num_envs = env.num_envs
    batch_size = num_envs * n_steps
    minibatch_size = min(2048, max(256, batch_size // 8))
    num_updates = max(1, math.ceil(round_steps / batch_size))

    b_obs = torch.zeros((n_steps, num_envs, env.obs_dim), device=device)
    b_act = torch.zeros((n_steps, num_envs, 2), device=device)
    b_logp = torch.zeros((n_steps, num_envs), device=device)
    b_rew = torch.zeros((n_steps, num_envs), device=device)
    b_done = torch.zeros((n_steps, num_envs), device=device)
    b_val = torch.zeros((n_steps, num_envs), device=device)

    steps_done = 0
    for _ in range(num_updates):
        if base_lr is not None and max_steps > 0:
            progress = min(1.0, (cur_timesteps + steps_done) / max(max_steps, 1))
            lr_now = base_lr * (1.0 - 0.92 * progress)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
        with torch.no_grad():
            for t in range(n_steps):
                b_obs[t] = next_obs
                action, logp, _, value = agent.get_action_and_value(next_obs)
                b_act[t] = action
                b_logp[t] = logp
                b_val[t] = value

                next_obs, reward, crashed, truncated, terminal_obs = env.step(action)
                trunc_only = truncated & (~crashed)
                reward = torch.where(trunc_only, reward + gamma * agent.get_value(terminal_obs), reward)
                b_rew[t] = reward
                b_done[t] = (crashed | truncated).float()

            next_value = agent.get_value(next_obs)
            advantages = torch.zeros_like(b_rew)
            last_gae = 0.0
            for t in reversed(range(n_steps)):
                non_terminal = 1.0 - b_done[t]
                next_val = next_value if t == n_steps - 1 else b_val[t + 1]
                delta = b_rew[t] + gamma * next_val * non_terminal - b_val[t]
                last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
                advantages[t] = last_gae
            returns = advantages + b_val

        f_obs = b_obs.reshape(-1, env.obs_dim)
        f_act = b_act.reshape(-1, 2)
        f_logp = b_logp.reshape(-1)
        f_adv = advantages.reshape(-1)
        f_ret = returns.reshape(-1)

        inds = torch.arange(batch_size, device=device)
        for _ in range(update_epochs):
            perm = inds[torch.randperm(batch_size, device=device)]
            for start in range(0, batch_size, minibatch_size):
                mb = perm[start:start + minibatch_size]
                _, new_logp, entropy, new_val = agent.get_action_and_value(f_obs[mb], f_act[mb])
                ratio = (new_logp - f_logp[mb]).exp()

                mb_adv = f_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss = 0.5 * ((new_val - f_ret[mb]) ** 2).mean()
                sat_loss = torch.relu(agent._last_mean.abs() - 0.90).pow(2).mean()
                loss = pg_loss - ent_coef * entropy.mean() + vf_coef * v_loss + sat_coef * sat_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                optimizer.step()

        steps_done += batch_size
    return next_obs, steps_done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="agent1", help="agent name (installs to src/its_racer/policies/<agent>.npz)")
    parser.add_argument("--out", default="", help="output folder (default: training/output/<agent>)")
    parser.add_argument("--max-steps", type=int, default=20_000_000)
    parser.add_argument("--round", type=int, default=1_000_000)
    parser.add_argument("--envs", type=int, default=0, help="parallel envs (0 = auto: 512 GPU / 32 CPU)")
    parser.add_argument("--n-steps", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=256, help="hidden layer width for actor/critic MLP")
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--ent-coef", type=float, default=0.001, help="PPO entropy bonus for exploration")
    parser.add_argument("--sat-coef", type=float, default=0.1, help="PPO actor saturation penalty for |mean| > 0.90")
    parser.add_argument("--gamma", type=float, default=0.99, help="discount factor / lookahead horizon")
    parser.add_argument("--max-speed", type=float, default=16.0, help="max commanded speed (m/s)")
    parser.add_argument("--grip", type=float, default=SAFE_GRIP_ACCEL, help="lateral grip limit (m/s^2)")
    parser.add_argument("--progress-weight", type=float, default=0.15, help="reward per meter of forward progress")
    parser.add_argument("--steer-smooth", type=float, default=2.0, help="penalty on steering delta |dsteer|")
    parser.add_argument("--clearance-pen", type=float, default=0.08, help="penalty when closer than clearance-dist to wall/box")
    parser.add_argument("--clearance-dist", type=float, default=1.15, help="LiDAR distance (m) below which clearance penalty starts")
    parser.add_argument("--center-pen", type=float, default=0.0, help="penalty on (corridor_center/4)^2 to discourage wall-hugging")
    parser.add_argument("--aim-pen", type=float, default=0.03, help="penalty on aim action squared (a0^2) to prevent bang-bang steering")
    parser.add_argument("--crash-pen", type=float, default=25.0, help="crash penalty")
    parser.add_argument("--min-boxes", type=int, default=0, help="minimum obstacle boxes per training layout (0-11)")
    parser.add_argument("--box-spread", type=float, default=1.2, help="max lateral offset (m) of randomized training boxes (0-2.8)")
    parser.add_argument("--lidar-noise", type=float, default=0.05, help="LiDAR noise std (m) during training")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--no-compile", action="store_true", help="disable torch.compile on CUDA")
    parser.add_argument("--eval", metavar="POLICY_PATH", default="", help="evaluate a single .npz policy")
    parser.add_argument("--compare", action="store_true", help="rank all .npz policies in src/its_racer/policies/")
    parser.add_argument("--no-install", action="store_true", help="do not copy best policy to src/its_racer/policies/")
    args = parser.parse_args()

    if args.compare:
        compare_policies()
        return
    if args.eval:
        print(f"Evaluating {args.eval}:")
        rep = evaluate(args.eval, verbose=True)
        print("Summary:", describe(rep))
        return

    device_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_str)
    num_envs = args.envs if args.envs > 0 else (512 if device.type == "cuda" else 32)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out = Path(args.out) if args.out else (ROOT / "training" / "output" / args.agent)
    out.mkdir(parents=True, exist_ok=True)
    history_path, ckpt_path = out / "eval_history.json", out / "ppo_model.pt"
    history = [] if args.fresh or not history_path.exists() else json.loads(history_path.read_text())

    env = V15RaceEnvGPU(num_envs=num_envs, device=device_str, seed=args.seed,
                        max_speed=args.max_speed, safe_grip=args.grip,
                        domain_rand=True, lidar_noise=args.lidar_noise, adaptive_aim=True,
                        use_compile=not args.no_compile,
                        min_boxes=args.min_boxes, progress_weight=args.progress_weight,
                        clearance_pen=args.clearance_pen, steer_smooth_pen=args.steer_smooth,
                        crash_pen=args.crash_pen, clearance_dist=args.clearance_dist,
                        center_pen=args.center_pen, box_spread=args.box_spread,
                        aim_pen=args.aim_pen)

    ckpt = None
    hidden = args.hidden
    timesteps = 0
    if ckpt_path.exists() and not args.fresh:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        hidden = int(ckpt.get("hidden") or ckpt["model"]["actor.0.weight"].shape[0])
        timesteps = int(ckpt["timesteps"])

    agent = ActorCritic(obs_dim=env.obs_dim, act_dim=2, hidden=hidden).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    config = {
        "hidden": hidden,
        "max_speed": args.max_speed,
        "safe_grip": args.grip,
        "lr": args.lr,
        "ent_coef": args.ent_coef,
        "sat_coef": args.sat_coef,
        "gamma": args.gamma,
        "progress_weight": args.progress_weight,
        "steer_smooth": args.steer_smooth,
        "clearance_pen": args.clearance_pen,
        "clearance_dist": args.clearance_dist,
        "center_pen": args.center_pen,
        "aim_pen": args.aim_pen,
        "crash_pen": args.crash_pen,
        "min_boxes": args.min_boxes,
        "box_spread": args.box_spread,
        "lidar_noise": args.lidar_noise,
    }
    cfg_str = (
        f"hidden={hidden} max_speed={args.max_speed} grip={args.grip} lr={args.lr:.1e} "
        f"ent={args.ent_coef} sat={args.sat_coef} gamma={args.gamma} prog={args.progress_weight} "
        f"smooth={args.steer_smooth} clear={args.clearance_pen} cdist={args.clearance_dist} "
        f"cpen={args.center_pen} aim={args.aim_pen} crash={args.crash_pen} min_boxes={args.min_boxes} "
        f"bspread={args.box_spread} noise={args.lidar_noise}"
    )

    if ckpt is not None:
        agent.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        print(f"Resuming '{args.agent}' from {timesteps:,} steps on {device_str} ({num_envs} envs)")
    else:
        print(f"Starting '{args.agent}' (seed={args.seed}) on {device_str} "
              f"({num_envs} envs, n_steps={args.n_steps}, epochs={args.epochs})")
    print(f"Config: {cfg_str}")

    next_obs = env.reset()
    best = max(history, key=score) if history else None

    while timesteps < args.max_steps:
        start = time.time()
        env.refresh_obstacles()
        next_obs, steps_done = train_round(env, agent, optimizer, next_obs, args.round, args.n_steps,
                                           gamma=args.gamma, ent_coef=args.ent_coef,
                                           sat_coef=args.sat_coef,
                                           update_epochs=args.epochs, base_lr=args.lr,
                                           cur_timesteps=timesteps, max_steps=args.max_steps)
        timesteps += steps_done

        torch.save({"model": agent.state_dict(), "optimizer": optimizer.state_dict(),
                    "timesteps": timesteps, "seed": args.seed, "agent": args.agent,
                    "hidden": hidden, "max_speed": args.max_speed, "safe_grip": args.grip,
                    "config": config}, ckpt_path)
        export_policy(agent, out / "policy_latest.npz", args.max_speed, args.grip, adaptive_aim=True)

        train_dt = max(time.time() - start, 1e-6)
        report = evaluate(out / "policy_latest.npz", device=device_str)
        report["timesteps"] = timesteps
        history.append(report)
        history_path.write_text(json.dumps(history, indent=1))
        plot_history(history, out / "learning_curve.png")

        tag = ""
        if best is None or score(report) > score(best):
            best, tag = report, "  <- BEST, saved"
            shutil.copy(out / "policy_latest.npz", out / "policy.npz")
            if not args.no_install:
                POLICIES_DIR.mkdir(parents=True, exist_ok=True)
                shutil.copy(out / "policy_latest.npz", POLICIES_DIR / f"{args.agent}.npz")
            torch.save({"model": agent.state_dict(), "optimizer": optimizer.state_dict(),
                        "timesteps": timesteps, "seed": args.seed, "agent": args.agent,
                        "hidden": hidden, "config": config}, out / "best_model.pt")
            lines = [
                f"Agent: {args.agent} (seed={args.seed}) @ {timesteps:,} steps",
                f"Config: {cfg_str}",
                describe(report),
                "",
            ]
            lines += [f"  seed={d['seed']:2d} boxes={d['boxes']:2d} -> {d['status']:16s} ({d['dist_m']:6.1f} m)"
                      for d in report["details"]]
            (out / "eval_report.txt").write_text("\n".join(lines) + "\n")

        sps = steps_done / train_dt
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"[{timesteps / 1e6:5.2f}M steps, {train_dt:4.1f}s ({sps:,.0f} steps/s), lr={lr_now:.1e}] "
              f"{describe(report)}{tag}", flush=True)

    print(f"Done '{args.agent}'. Best: {describe(best)}")
    print(f"Outputs: {out}")


if __name__ == "__main__":
    main()
