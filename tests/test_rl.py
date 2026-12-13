"""Unit tests for Path A2 Semi-RL driver and CPU/GPU simulator parity."""
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import gymnasium  # noqa: F401  (used by sim_env)
    import torch
except ImportError as error:
    raise unittest.SkipTest(f"RL checks need torch and gymnasium: {error}")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "its_racer"))
sys.path.insert(0, str(ROOT / "training"))

from gpu_env import DUMMY_SEG, V15RaceEnvGPU  # noqa: E402
from its_racer.driving import WHEELBASE  # noqa: E402
from its_racer.rl_driver import (  # noqa: E402
    LIDAR_MAX_RANGE,
    OBS_DIM,
    RLDecision,
    RLDriver,
    SAFE_GRIP_ACCEL,
    action_to_controls,
    make_observation,
)
from sim_env import BOX_SIZE, V15RaceEnv, box_edges  # noqa: E402


def make_scan(offset=0.0, box=None, hide_right=False):
    scan = SimpleNamespace(range_min=0.08, range_max=16.0, angle_min=-math.pi,
                           angle_increment=2.0 * math.pi / 719.0, ranges=[])
    for i in range(720):
        angle = scan.angle_min + i * scan.angle_increment
        x, y = math.cos(angle), math.sin(angle)
        if hide_right and y < 0:
            scan.ranges.append(math.inf)
            continue
        wall = offset + (4.0 if y > 0 else -4.0)
        dist = wall / y if y else math.inf
        if x > 0 and box is not None and abs(7.0 * y / x - box) < 0.65:
            dist = min(dist, 7.0 / x)
        scan.ranges.append(dist if dist <= 16.0 else math.inf)
    return scan


class RLDriverTests(unittest.TestCase):
    def test_rl_driver_observations_and_pure_pursuit(self):
        obs = make_observation(np.full(37, 25.0), 10.0, 1.0, 30.0, np.array([2.0, -2.0]))
        self.assertEqual(obs.shape, (OBS_DIM,))
        self.assertTrue(np.all(obs[:37] == 1.0))
        self.assertEqual(obs[37], 1.0)
        self.assertEqual(obs[38], 1.0)
        self.assertEqual(obs[39], 1.0)
        self.assertTrue(np.allclose(obs[40:], [1.0, -1.0]))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dummy.npz"
            np.savez(path,
                     w0=np.zeros((64, OBS_DIM), np.float32), b0=np.zeros(64, np.float32),
                     w1=np.zeros((64, 64), np.float32), b1=np.zeros(64, np.float32),
                     w2=np.zeros((2, 64), np.float32), b2=np.array([0.0, 0.0], np.float32))
            driver = RLDriver(path)
            self.assertEqual(driver.policy.max_speed, 14.0)
            self.assertEqual(driver.policy.safe_grip, SAFE_GRIP_ACCEL)
            self.assertFalse(driver.policy.adaptive_aim)
            dec1 = driver.decide(make_scan(offset=1.0, box=-0.55))
            self.assertIsInstance(dec1, RLDecision)
            self.assertEqual(dec1.mode, "rl")
            self.assertGreater(dec1.steering, 0.0)
            self.assertLessEqual(dec1.steering, 0.05)
            self.assertAlmostEqual(dec1.speed, 0.15, places=2)
            self.assertIsNotNone(dec1.obstacle)

            for _ in range(60):
                dec_fast = driver.decide(make_scan(offset=1.0, box=-0.55))
            self.assertAlmostEqual(driver.est_speed, 7.75, places=2)
            lat_accel = (dec_fast.speed ** 2) * math.tan(abs(dec_fast.steering)) / WHEELBASE
            self.assertLessEqual(lat_accel, SAFE_GRIP_ACCEL + 1e-3)

            # One-wall occlusion fallback still produces a valid decision
            dec2 = driver.decide(make_scan(offset=0.5, hide_right=True))
            self.assertIsInstance(dec2, RLDecision)
            self.assertTrue(math.isfinite(dec2.steering))
            self.assertLess(abs(dec2.center), 1.0)

            # Policy with explicit max_speed / safe_grip / adaptive_aim metadata
            path16 = Path(tmp) / "p16.npz"
            np.savez(path16,
                     max_speed=np.float32(16.0), safe_grip=np.float32(3.2), adaptive_aim=np.float32(1.0),
                     w0=np.zeros((64, OBS_DIM), np.float32), b0=np.zeros(64, np.float32),
                     w1=np.zeros((64, 64), np.float32), b1=np.zeros(64, np.float32),
                     w2=np.zeros((2, 64), np.float32), b2=np.array([0.0, 0.0], np.float32))
            d16 = RLDriver(path16)
            self.assertAlmostEqual(d16.policy.max_speed, 16.0, places=4)
            self.assertAlmostEqual(d16.policy.safe_grip, 3.2, places=4)
            self.assertTrue(d16.policy.adaptive_aim)

            st_fixed, _, _ = action_to_controls([0.5, 1.0], 0.0, speed=15.0, adaptive_aim=False)
            st_adapt, _, _ = action_to_controls([0.5, 1.0], 0.0, speed=15.0, adaptive_aim=True)
            self.assertLess(abs(st_adapt), abs(st_fixed))


class GPUEnvParityTests(unittest.TestCase):
    def test_gpu_env_matches_cpu_env(self):
        scenarios = [
            (2, 0, [0.2, 0.5]),
            (42, 5, [-0.3, 0.8]),
            (67, 5, [0.0, -0.5]),
            (30, 10, [0.5, 0.2]),
        ]
        n = len(scenarios)
        cpu_envs = [V15RaceEnv(lidar_noise=0.0, max_speed=16.0, safe_grip=3.5, adaptive_aim=True) for _ in range(n)]
        gpu_env = V15RaceEnvGPU(num_envs=n, device="cpu", lidar_noise=0.0, pool_size=0,
                                max_speed=16.0, safe_grip=3.5, domain_rand=False, adaptive_aim=True)
        gpu_env.reset()

        for i, (seed, boxes, _) in enumerate(scenarios):
            c = cpu_envs[i]
            c.reset(seed=seed, boxes=boxes, start_line=(i % 2 == 0))
            gpu_env.obs_seg[i] = torch.tensor(DUMMY_SEG)
            if c.boxes:
                segs = np.vstack([box_edges(b["x"], b["y"], b["yaw"], BOX_SIZE) for b in c.boxes]).astype(np.float32)
                gpu_env.obs_seg[i, :len(segs)] = torch.from_numpy(segs)
            gpu_env.x[i], gpu_env.y[i], gpu_env.yaw[i] = c.x, c.y, c.yaw
            gpu_env.steer[i], gpu_env.speed[i], gpu_env.index[i] = c.steer, c.speed, c.index
            gpu_env.last_action[i] = 0.0

            self.assertAlmostEqual(float(gpu_env.corridor_center()[i].item()), c.corridor_center(), places=4)
            self.assertTrue(np.allclose(gpu_env.lidar()[i].numpy(), c.lidar(), atol=1e-4))
            self.assertEqual(bool(gpu_env.crashed()[i].item()), c.crashed())
            self.assertTrue(np.allclose(gpu_env.observe()[i].numpy(), c.observe(), atol=1e-4))

        actions = np.array([sc[2] for sc in scenarios], dtype=np.float32)
        alive = [True] * n
        for step_idx in range(15):
            g_obs, g_rew, g_crash, _, _ = gpu_env.step(torch.from_numpy(actions))
            for i, c in enumerate(cpu_envs):
                if not alive[i]:
                    continue
                c_obs, c_rew, c_crash, _, _ = c.step(actions[i])
                self.assertEqual(bool(g_crash[i].item()), c_crash, (i, step_idx))
                self.assertAlmostEqual(float(g_rew[i].item()), c_rew, places=3, msg=(i, step_idx))
                if not c_crash:
                    self.assertAlmostEqual(float(gpu_env.x[i].item()), c.x, places=4)
                    self.assertAlmostEqual(float(gpu_env.y[i].item()), c.y, places=4)
                    self.assertAlmostEqual(float(gpu_env.steer[i].item()), c.steer, places=4)
                    self.assertAlmostEqual(float(gpu_env.speed[i].item()), c.speed, places=4)
                    self.assertTrue(np.allclose(g_obs[i].numpy(), c_obs, atol=1e-4), (i, step_idx))
                else:
                    alive[i] = False

    def test_branchless_reset_with_pool(self):
        env = V15RaceEnvGPU(num_envs=16, device="cpu", pool_size=16, domain_rand=True, max_steps=15)
        obs = env.reset()
        self.assertEqual(obs.shape, (16, OBS_DIM))
        self.assertTrue(torch.isfinite(obs).all())
        saw_done = False
        for _ in range(30):
            act = torch.rand((16, 2)) * 2.0 - 1.0
            obs, rew, cr, tr, term_obs = env.step(act)
            self.assertTrue(torch.isfinite(obs).all())
            self.assertTrue(torch.isfinite(rew).all())
            self.assertTrue(torch.isfinite(term_obs).all())
            self.assertLessEqual(float(obs.abs().max().item()), 1.0 + 1e-5)
            if (cr | tr).any():
                saw_done = True
        self.assertTrue(saw_done)

    def test_batched_eval_matches_cpu_eval(self):
        from train import evaluate, evaluate_cpu
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "zero.npz"
            np.savez(path,
                     max_speed=np.float32(16.0), safe_grip=np.float32(3.5), adaptive_aim=np.float32(1.0),
                     w0=np.zeros((64, OBS_DIM), np.float32), b0=np.zeros(64, np.float32),
                     w1=np.zeros((64, 64), np.float32), b1=np.zeros(64, np.float32),
                     w2=np.zeros((2, 64), np.float32), b2=np.array([0.0, 0.0], np.float32))
            rep_gpu = evaluate(path, device="cpu")
            rep_cpu = evaluate_cpu(path)
            self.assertEqual(rep_gpu["finished"], rep_cpu["finished"])
            self.assertAlmostEqual(rep_gpu["mean_distance_m"], rep_cpu["mean_distance_m"], places=1)

    def test_actor_critic_gaussian_math(self):
        from torch.distributions import Normal
        from train import ActorCritic, export_policy
        agent = ActorCritic(hidden=256)
        obs = torch.randn(16, OBS_DIM)
        act = torch.randn(16, 2)
        _, logp, ent, val = agent.get_action_and_value(obs, act)
        dist = Normal(agent.actor(obs), agent.log_std.exp().expand(16, 2))
        self.assertTrue(torch.allclose(logp, dist.log_prob(act).sum(-1), atol=1e-5))
        self.assertAlmostEqual(float(ent.item()), float(dist.entropy().sum(-1).mean().item()), places=5)
        self.assertEqual(val.shape, (16,))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "p256.npz"
            export_policy(agent, p, max_speed=16.0, safe_grip=3.5, adaptive_aim=True)
            drv = RLDriver(p)
            dec = drv.decide(make_scan())
            self.assertIsInstance(dec, RLDecision)
            self.assertEqual(drv.policy.layers[0][0].shape, (256, OBS_DIM))

    def test_configurable_reward_and_min_boxes(self):
        env_boxes = V15RaceEnvGPU(num_envs=4, device="cpu", pool_size=16, min_boxes=6, seed=7)
        dummy_x = torch.tensor(DUMMY_SEG[0])
        active_segs = (env_boxes.obs_pool[:, :, 0] != dummy_x).sum(dim=1)
        self.assertTrue((active_segs >= 24).all())

        env_a = V15RaceEnvGPU(num_envs=2, device="cpu", pool_size=0, lidar_noise=0.0,
                              domain_rand=False, progress_weight=0.15, auto_reset=False)
        env_b = V15RaceEnvGPU(num_envs=2, device="cpu", pool_size=0, lidar_noise=0.0,
                              domain_rand=False, progress_weight=0.30, auto_reset=False)
        for env in (env_a, env_b):
            env.reset()
            env.obs_seg.copy_(torch.tensor(DUMMY_SEG))
            env.x.fill_(float(env.track_x[0]))
            env.y.fill_(float(env.track_y[0]))
            env.yaw.fill_(float(env.track_yaw[0]))
            env.index.zero_()
            env.steer.zero_()
            env.speed.fill_(10.0)
            env.last_action.zero_()

        act = torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float32)
        _, rew_a, _, _, _ = env_a.step(act)
        _, rew_b, _, _, _ = env_b.step(act)
        expected_diff = (0.30 - 0.15) * env_a.last_progress
        self.assertTrue(torch.allclose(rew_b - rew_a, expected_diff, atol=1e-5))

        env_spread = V15RaceEnvGPU(num_envs=2, device="cpu", pool_size=8, min_boxes=6, box_spread=2.2, seed=9)
        self.assertEqual(env_spread.obs_pool.shape[0], 8)

        # Lateral offset by 3.2 m: center_pen > 0 gives strictly lower reward; clearance_dist=3.0 triggers wall penalty
        env_base = V15RaceEnvGPU(num_envs=1, device="cpu", pool_size=0, lidar_noise=0.0,
                                 domain_rand=False, center_pen=0.0, clearance_dist=1.15, auto_reset=False)
        env_ctr = V15RaceEnvGPU(num_envs=1, device="cpu", pool_size=0, lidar_noise=0.0,
                                domain_rand=False, center_pen=0.2, clearance_dist=1.15, auto_reset=False)
        env_clr = V15RaceEnvGPU(num_envs=1, device="cpu", pool_size=0, lidar_noise=0.0,
                                domain_rand=False, center_pen=0.0, clearance_dist=3.0, auto_reset=False)
        yaw0 = float(env_base.track_yaw[0])
        ox = float(env_base.track_x[0]) - 3.2 * math.sin(yaw0)
        oy = float(env_base.track_y[0]) + 3.2 * math.cos(yaw0)
        for env in (env_base, env_ctr, env_clr):
            env.reset()
            env.obs_seg.copy_(torch.tensor(DUMMY_SEG))
            env.x.fill_(ox)
            env.y.fill_(oy)
            env.yaw.fill_(yaw0)
            env.index.zero_()
            env.steer.zero_()
            env.speed.fill_(5.0)
            env.last_action.zero_()
        act1 = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
        _, r_base, _, _, _ = env_base.step(act1)
        _, r_ctr, _, _, _ = env_ctr.step(act1)
        _, r_clr, _, _, _ = env_clr.step(act1)
        self.assertLess(float(r_ctr.item()), float(r_base.item()))
        self.assertLess(float(r_clr.item()), float(r_base.item()))

        # aim_pen=0.05 with action[0]=1.0 reduces reward by exactly 0.05
        env_aim0 = V15RaceEnvGPU(num_envs=1, device="cpu", pool_size=0, lidar_noise=0.0,
                                 domain_rand=False, aim_pen=0.0, auto_reset=False)
        env_aim1 = V15RaceEnvGPU(num_envs=1, device="cpu", pool_size=0, lidar_noise=0.0,
                                 domain_rand=False, aim_pen=0.05, auto_reset=False)
        for env in (env_aim0, env_aim1):
            env.reset()
            env.obs_seg.copy_(torch.tensor(DUMMY_SEG))
            env.x.fill_(float(env.track_x[0]))
            env.y.fill_(float(env.track_y[0]))
            env.yaw.fill_(float(env.track_yaw[0]))
            env.index.zero_()
            env.steer.zero_()
            env.speed.fill_(5.0)
            env.last_action.zero_()
        act_aim = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
        _, r_aim0, _, _, _ = env_aim0.step(act_aim)
        _, r_aim1, _, _, _ = env_aim1.step(act_aim)
        self.assertAlmostEqual(float((r_aim0 - r_aim1).item()), 0.05, places=5)

        from train import ActorCritic
        ac = ActorCritic(hidden=64)
        obs_t = torch.randn(8, OBS_DIM)
        ac.get_action_and_value(obs_t, torch.zeros(8, 2))
        self.assertTrue(torch.allclose(ac._last_mean, ac.actor(obs_t)))
        sat_loss = torch.relu(ac._last_mean.abs() - 0.90).pow(2).mean()
        sat_loss.backward()


if __name__ == "__main__":
    unittest.main()
