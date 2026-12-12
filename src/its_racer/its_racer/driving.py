"""V1.5 steering uses the car's scan and remembers one passing decision."""
import math
from dataclasses import dataclass
from statistics import median

AIM = 4.0              # metres ahead of the LiDAR
MIN_GAP = 2.1          # car width including wheels, plus clearance on both sides
WHEELBASE = 1.51       # actual distance between the model's axles
MAX_STEERING = 0.5     # radians, Ackermann plugin limit
ENTER_BEND = 0.045     # radians
EXIT_BEND = 0.025      # require straighter steering before accelerating again


@dataclass
class Decision:
    mode: str
    steering: float = 0.0
    bend: bool = False
    center: float | None = None
    obstacle: float | None = None


def scan_groups(scan):
    """Forward x, left y. A box makes a short cluster, walls make long ones."""
    groups = []
    for i, distance in enumerate(scan.ranges):
        if not math.isfinite(distance) or not scan.range_min <= distance <= scan.range_max:
            continue
        angle = scan.angle_min + i * scan.angle_increment
        point = (distance * math.cos(angle), distance * math.sin(angle))
        if not groups or math.dist(groups[-1][-1], point) > 0.36:
            groups.append([])
        groups[-1].append(point)

    walls, boxes = [], []
    for group in groups:
        if len(group) < 4:
            continue
        xs, ys = zip(*group)
        span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        if span > 2.3:
            walls.extend(group)
        elif span >= 0.4:
            boxes.append(group)
    return walls, boxes


def edges(walls, forward):
    strip = [y for x, y in walls if abs(x - forward) <= 0.6]
    right = [y for y in strip if y < 0]
    left = [y for y in strip if y > 0]
    return median(right) if right else None, median(left) if left else None


class Steering:
    def __init__(self, detection):
        self.detection = detection
        self.side = 0  # left +1, right -1
        self.wall_distance = 0.0
        self.alongside = False
        self.returning = False
        self.bend = False
        self.gaps = None

    def decide(self, scan):
        walls, boxes = scan_groups(scan)
        # Stop for close obstructions even if a wide return looks like a wall.
        if any(0 < x < 1.8 and abs(y) < 0.85 for x, y in walls):
            return Decision("blocked")
        right, left = edges(walls, AIM)
        near_right, near_left = edges(walls, 0)
        distance = None

        if not self.side:
            if None in (right, left):
                right, left = edges(walls, AIM / 2)
                if None in (right, left):
                    return Decision("missing walls")
            # Only pass compact returns that intersect our path down the corridor.
            ahead = [group for group in boxes if any(
                0 < x <= self.detection and abs(y) < 1.1 for x, y in group)]
            if ahead:
                group = min(ahead, key=lambda points: min(x for x, _ in points))
                distance = min(x for x, _ in group)
                ys = [y for _, y in group]
                left_gap, right_gap = left - max(ys), min(ys) - right
                self.gaps = (left_gap, right_gap)
                if max(left_gap, right_gap) < MIN_GAP or distance < 1.8:
                    return Decision("blocked", obstacle=distance)
                self.side = 1 if left_gap >= right_gap else -1
                self.wall_distance = max(left_gap, right_gap) / 2
                self.alongside = False
                self.returning = False

        if self.side:
            # Track just the wall on our chosen side while the box hides the other.
            wall = left if self.side > 0 else right
            if wall is None:
                return Decision("missing passing wall")
            nearby = [x for group in boxes for x, y in group
                      if -2.3 <= x <= self.detection and y * self.side < 1.0]
            if nearby:
                distance = min(nearby)
                if distance <= 0.5:
                    self.alongside = True
            if self.alongside and not nearby and None not in (right, left):
                self.side = 0
                self.gaps = None
                self.returning = True

        if self.side:
            target = wall - self.side * self.wall_distance
            mode = "pass left" if self.side > 0 else "pass right"
        else:
            target = (right + left) / 2
            if self.returning and abs(target) < 0.25 and None not in (near_right, near_left):
                self.returning = abs(near_left + near_right) > 0.6
            mode = "recenter" if self.returning else "center"

        # Pure pursuit of a point in the middle of the corridor or gap.
        curvature = 2 * target / (AIM ** 2 + target ** 2)
        angle = math.atan(WHEELBASE * curvature)
        angle = max(-MAX_STEERING, min(MAX_STEERING, angle))
        # Hysteresis prevents repeated braking and acceleration on a long arc.
        bend = abs(angle) > (EXIT_BEND if self.bend else ENTER_BEND)
        # A large steering input during a pass should not latch corner mode.
        self.bend = bend and mode == "center"
        if self.bend:
            mode = "corner"
        return Decision(mode, angle, bend, target, distance)


def rule_speed(decision, settings):
    """Semi RL will supply a speed request here after the baseline review."""
    if decision.center is None:
        return 0.0
    speed = settings["max_speed"]
    if decision.bend:
        speed = min(speed, settings["corner_speed"])
    if decision.mode in ("pass left", "pass right", "recenter"):
        speed = min(speed, settings["pass_speed"])
    return speed
