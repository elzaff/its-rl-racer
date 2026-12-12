"""Path A2 Semi-RL driver: RL outputs lateral corridor offset + target speed, pure pursuit steers."""
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from its_racer.driving import AIM, MAX_STEERING, WHEELBASE, Decision, edges, scan_groups

# ---------------- Shared Constants (Gazebo & 2D Training) ----------------
LIDAR_SAMPLES = 720
LIDAR_MAX_RANGE = 16.0
LIDAR_INDICES = list(range(180, 541, 10))  # 37 front rays: -90 deg .. +90 deg every 5 deg
BEAM_ANGLES = [-math.pi + i * 2.0 * math.pi / (LIDAR_SAMPLES - 1) for i in LIDAR_INDICES]

CONTROL_DT = 0.05       # 20 Hz (matches race.py)
LOOKAHEAD_TIME = 0.65   # speed-adaptive lookahead (s): L = max(AIM, 0.65 * speed)
MAX_OFFSET = 3.5        # max lateral aim offset from corridor center (m)
MIN_SPEED = 1.5         # min commanded speed (m/s)
MAX_SPEED = 14.0        # max commanded speed (m/s)
MAX_ACCEL = 3.0         # m/s^2 (AckermannSteering plugin)
MAX_STEER_RATE = 1.0    # rad/s (model.sdf steering joint velocity limit)
GRIP_ACCEL = 4.0        # lateral tire grip limit (m/s^2)
SAFE_GRIP_ACCEL = 3.5   # conservative Gazebo steering grip clamp (m/s^2)
STEER_DELAY_STEPS = 4  # measured Gazebo delay from steering command to yaw response (0.20 s)
CAR_RADIUS = 0.80       # collision circle radius (m)
CAR_CIRCLES = (-0.65, 0.35)

OBS_DIM = len(LIDAR_INDICES) + 5  # 37 LiDAR + center + steer + speed + last_action(2) = 42


def make_observation(ranges, corridor_center, current_steer, speed, last_action, max_speed=MAX_SPEED):
    """Build 42-dim float32 observation vector matching training and Gazebo."""
    r = np.asarray(ranges, dtype=np.float32)
    r = np.nan_to_num(r, nan=LIDAR_MAX_RANGE, posinf=LIDAR_MAX_RANGE, neginf=0.0)
    r = np.clip(r, 0.0, LIDAR_MAX_RANGE) / LIDAR_MAX_RANGE
    center_norm = float(np.clip(corridor_center / 5.0, -1.0, 1.0))
    steer_norm = float(np.clip(current_steer / MAX_STEERING, -1.0, 1.0))
    speed_norm = float(np.clip(speed / max_speed, 0.0, 1.0))
    prev = np.clip(np.asarray(last_action, dtype=np.float32), -1.0, 1.0)
    return np.concatenate([r, [center_norm, steer_norm, speed_norm], prev]).astype(np.float32)


def action_to_controls(action, corridor_center, max_speed=MAX_SPEED, speed=None, adaptive_aim=False):
    """Map policy action [-1, 1]^2 -> (pure_pursuit_steer_rad, target_speed_mps, target_m)."""
    aim_offset = float(np.clip(action[0], -1.0, 1.0)) * MAX_OFFSET
    target = float(corridor_center) + aim_offset
    lookahead = max(AIM, LOOKAHEAD_TIME * float(speed)) if (adaptive_aim and speed is not None) else AIM
    curvature = 2.0 * target / (lookahead * lookahead + target * target)
    steer = float(np.clip(math.atan(WHEELBASE * curvature), -MAX_STEERING, MAX_STEERING))
    speed_u = (float(np.clip(action[1], -1.0, 1.0)) + 1.0) * 0.5
    out_speed = MIN_SPEED + speed_u * (max_speed - MIN_SPEED)
    return steer, out_speed, target


class Policy:
    """Pure NumPy MLP policy: 42 -> 64 (tanh) -> 64 (tanh) -> 2, clipped [-1, 1]."""

    def __init__(self, path):
        weights = np.load(path)
        self.layers = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(3)]
        self.max_speed = float(weights["max_speed"]) if "max_speed" in weights else MAX_SPEED
        self.safe_grip = float(weights["safe_grip"]) if "safe_grip" in weights else SAFE_GRIP_ACCEL
        self.adaptive_aim = bool(float(weights["adaptive_aim"]) > 0.5) if "adaptive_aim" in weights else False

    def __call__(self, observation):
        h = observation
        for i, (w, b) in enumerate(self.layers):
            h = w @ h + b
            if i < 2:
                h = np.tanh(h)
        return np.clip(h, -1.0, 1.0).astype(np.float32)


@dataclass
class RLDecision(Decision):
    speed: float = 0.0


class RLDriver:
    """Drop-in Semi-RL controller for race.py using only LaserScan (no world pose)."""

    def __init__(self, policy_path):
        self.policy = Policy(Path(policy_path))
        self.side = 0
        self.gaps = None
        self.last_action = np.zeros(2, dtype=np.float32)
        self.est_speed = 0.0
        self.est_steer = 0.0
        self.last_width = 8.0

    def _corridor_center(self, walls):
        right, left = edges(walls, AIM)
        if right is None or left is None:
            r2, l2 = edges(walls, AIM / 2.0)
            right = right if right is not None else r2
            left = left if left is not None else l2
        if right is not None and left is not None:
            self.last_width = max(4.0, min(12.0, left - right))
            return (right + left) * 0.5
        if left is not None:
            return left - self.last_width * 0.5
        if right is not None:
            return right + self.last_width * 0.5
        return 0.0

    def decide(self, scan):
        walls, boxes = scan_groups(scan)
        corridor_center = self._corridor_center(walls)

        n_ranges = len(scan.ranges)
        front = [scan.ranges[i] if i < n_ranges else LIDAR_MAX_RANGE for i in LIDAR_INDICES]
        obs = make_observation(front, corridor_center, self.est_steer, self.est_speed,
                               self.last_action, max_speed=self.policy.max_speed)
        action = self.policy(obs)
        self.last_action = action

        steer, speed, target = action_to_controls(
            action, corridor_center, max_speed=self.policy.max_speed,
            speed=self.est_speed, adaptive_aim=self.policy.adaptive_aim,
        )
        max_ds = MAX_STEER_RATE * CONTROL_DT
        max_dv = MAX_ACCEL * CONTROL_DT
        self.est_speed += max(-max_dv, min(max_dv, speed - self.est_speed))
        max_steer_grip = math.atan(WHEELBASE * self.policy.safe_grip / max(self.est_speed, 0.5) ** 2)
        steer = max(-max_steer_grip, min(max_steer_grip, steer))
        self.est_steer += max(-max_ds, min(max_ds, steer - self.est_steer))
        self.est_steer = max(-max_steer_grip, min(max_steer_grip, self.est_steer))

        ahead = [min(x for x, _ in g) for g in boxes if any(0.0 < x <= 16.0 and abs(y) < 1.5 for x, y in g)]
        nearest_box = min(ahead) if ahead else None
        return RLDecision(mode="rl", steering=self.est_steer, bend=abs(self.est_steer) > 0.045,
                          center=target, obstacle=nearest_box, speed=self.est_speed)
