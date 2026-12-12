"""Course geometry is for building the world and scoring only."""
import csv
import math
import random
from pathlib import Path


def load_track():
    with Path(__file__).with_name("waypoints_1m.csv").open() as source:
        return [{key: float(value) for key, value in row.items() if key != "section"}
                for row in csv.DictReader(source)]


def place_boxes(track, slots, count, seed):
    rng = random.Random(seed)
    boxes = []
    for slot in sorted(rng.sample(slots, count)):
        row = track[slot]
        offset = rng.choice((-0.55, 0.0, 0.55))
        yaw = row["yaw_rad"]
        boxes.append(dict(slot=slot, x=row["x_m"] - offset * math.sin(yaw),
                          y=row["y_m"] + offset * math.cos(yaw), yaw=yaw))
    return boxes


def crossed(previous, current, gate):
    """Interpolate a forward crossing and check that it is between the walls."""
    cosine, sine = math.cos(gate["yaw_rad"]), math.sin(gate["yaw_rad"])

    def local(position):
        dx, dy = position[0] - gate["x_m"], position[1] - gate["y_m"]
        return dx * cosine + dy * sine, dy * cosine - dx * sine

    before, left = local(previous)
    after, right = local(current)
    if before < 0 <= after:
        crossing = left + (right - left) * (-before) / (after - before)
        return abs(crossing) <= gate["width_m"] / 2
    return False
