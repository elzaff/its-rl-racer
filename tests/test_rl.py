"""Unit tests for Path A2 Semi-RL driver and CPU/GPU simulator parity."""
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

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


class SteerDelayTests(unittest.TestCase):
    def test_steering_acts_after_delay(self):
        for delay in (0, 4):
            cpu = V15RaceEnv(lidar_noise=0.0, steer_delay=delay)
            gpu = V15RaceEnvGPU(num_envs=1, device="cpu", lidar_noise=0.0, pool_size=0, steer_delay=delay)
            cpu.reset(seed=2, boxes=0, start_line=True)
            gpu.reset()
            gpu.x[0], gpu.y[0], gpu.yaw[0] = cpu.x, cpu.y, cpu.yaw
            gpu.speed[0], gpu.index[0], gpu.steer[0] = 8.0, cpu.index, 0.0
            cpu.speed = 8.0
            yaw0 = cpu.yaw
            action = np.array([1.0, 0.0], dtype=np.float32)
            for step in range(delay + 2):
                cpu.step(action)
                gpu.step(torch.from_numpy(action[None]))
                self.assertAlmostEqual(float(gpu.yaw[0]), cpu.yaw, places=4)
                if step < delay:
                    self.assertAlmostEqual(cpu.yaw, yaw0, places=6)
            self.assertNotAlmostEqual(cpu.yaw, yaw0, places=4)


if __name__ == "__main__":
    unittest.main()
