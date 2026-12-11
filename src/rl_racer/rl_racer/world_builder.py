"""Membuat file world Gazebo (.sdf): Sirkuit ITS + dinding + vertical loop + ramp + obstacle acak.

Jalankan manual (opsional):  python -m rl_racer.world_builder its_race.sdf --obstacles 10 --seed 42
Biasanya dipanggil otomatis oleh launch file.

Semua benda dibuat dari balok (box) supaya mudah dipahami dan tabrakannya stabil.
"""
import argparse
import math

import numpy as np

from rl_racer import config
from rl_racer.stunt_pilot import loop_lateral
from rl_racer.track import Track

WORLD_NAME = "its_race"
GRAY, WHITE, RED, BLUE, ORANGE = "0.6 0.6 0.6", "0.95 0.95 0.95", "0.85 0.15 0.1", "0.1 0.35 0.9", "1 0.55 0"


def box(name, pose, size, color):
    """Satu balok yang bisa ditabrak (collision) dan terlihat (visual)."""
    pose = " ".join(f"{v:.4f}" for v in pose)
    size = " ".join(f"{v:.4f}" for v in size)
    geometry = f"<geometry><box><size>{size}</size></box></geometry>"
    return (f'<collision name="{name}_c"><pose>{pose}</pose>{geometry}</collision>'
            f'<visual name="{name}_v"><pose>{pose}</pose>{geometry}'
            f'<material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse></material></visual>')


def static_model(name, pose, boxes):
    pose = " ".join(f"{v:.4f}" for v in pose)
    return (f'<model name="{name}"><static>true</static><pose>{pose}</pose>'
            f'<link name="link">{"".join(boxes)}</link></model>')


def wall_between(name, x0, y0, x1, y1, color, height=config.WALL_HEIGHT, thickness=config.WALL_THICKNESS):
    """Dinding lurus dari (x0, y0) ke (x1, y1)."""
    length = math.hypot(x1 - x0, y1 - y0) + 0.1  # sedikit overlap supaya tidak ada celah
    pose = ((x0 + x1) / 2, (y0 + y1) / 2, height / 2, 0, 0, math.atan2(y1 - y0, x1 - x0))
    return box(name, pose, (length, thickness, height), color)


# ---------------- bagian-bagian world ----------------
def track_walls(track):
    walls = [wall_between(f"w{i}", *seg, RED if i % 2 else WHITE)
             for i, seg in enumerate(track.wall_segments(step=2))]
    return static_model("track_walls", (0, 0, 0, 0, 0, 0), walls)


def vertical_loop(track):
    """Loop 360 derajat dari papan-papan kecil yang disusun melingkar.

    Koordinat lokal: x = maju sepanjang trek, y = ke kiri, z = ke atas.
    Pusat lingkaran di (0, 0, R). Papan ke-i ada di sudut theta (0 = bawah).
    """
    loop = config.LOOP
    radius, lane, offset = loop["radius"], loop["lane_width"], loop["lane_offset"]
    count, thick, rail_h, rail_t = 96, 0.2, 0.6, 0.15
    plank_len = 2 * math.pi * radius / count * 1.5  # overlap supaya permukaan mulus
    parts = []
    for i in range(count + 1):
        theta = 2 * math.pi * i / count
        out = (math.sin(theta), -math.cos(theta))  # arah dari pusat ke lantai loop
        y = loop_lateral(theta)
        rot = (0, -theta, 0)                        # papan dimiringkan mengikuti lingkaran

        def at(dist):  # titik sejauh `dist` dari pusat loop, ke arah lantai
            return dist * out[0], radius + dist * out[1]

        x, z = at(radius + thick / 2)
        parts.append(box(f"plank{i}", (x, y, z, *rot), (plank_len, lane + 2 * rail_t, thick), BLUE))
        x, z = at(radius - rail_h / 2)
        for side in (-1, 1):  # pagar kiri & kanan di dalam loop
            rail_y = y + side * (lane / 2 + rail_t / 2)
            parts.append(box(f"rail{i}_{side}", (x, rail_y, z, *rot), (plank_len, rail_t, rail_h), WHITE))

    # dinding pengarah di tanah: masuk lewat jalur kanan, keluar lewat jalur kiri
    reach = radius + 12
    for name, y in (("divider", 0.0), ("guide_r", -(offset + lane / 2 + 0.2)), ("guide_l", offset + lane / 2 + 0.2)):
        parts.append(wall_between(name, -reach, y, reach, y, ORANGE, height=0.8, thickness=0.1))

    x, y, yaw = track.point_at(loop["s"])
    return static_model("vertical_loop", (x, y, 0, 0, 0, yaw), parts)


def ramp(track):
    """Ramp lompat: satu balok miring, ujung bawahnya rata dengan tanah."""
    r = config.RAMP
    angle, thick = math.radians(r["angle_deg"]), 0.3
    # pusat balok supaya permukaan atasnya mulai tepat di (0, 0)
    cx = r["length"] / 2 * math.cos(angle) + thick / 2 * math.sin(angle)
    cz = r["length"] / 2 * math.sin(angle) - thick / 2 * math.cos(angle)
    part = box("kicker", (cx, 0, cz, 0, -angle, 0), (r["length"], r["width"], thick), ORANGE)
    x, y, yaw = track.point_at(r["s"])
    return static_model("ramp", (x, y, 0, 0, 0, yaw), [part])


def obstacles(track, count, seed):
    rng = np.random.default_rng(seed)
    size = config.OBSTACLE_SIZE
    return [static_model(f"obstacle{i}", (x, y, 0, 0, 0, yaw),
                         [box("body", (0, 0, size / 2, 0, 0, 0), (size, size, size), RED)])
            for i, (x, y, yaw) in enumerate(track.random_obstacles(rng, count))]


def mesh(name, x, y, yaw, model):
    """Dekorasi 3D (hanya tampilan, tidak bisa ditabrak). `model` = nama file di models/kenney/meshes."""
    uri = f"model://kenney/meshes/{model}.obj"
    return (f'<model name="{name}"><static>true</static><pose>{x:.3f} {y:.3f} 0 0 0 {yaw:.4f}</pose>'
            f'<link name="link"><visual name="v"><geometry><mesh><uri>{uri}</uri></mesh></geometry>'
            f'</visual></link></model>')


def beside_track(track, s, distance):
    """Titik di samping trek (distance > 0 = kiri) dan arah hadap ke trek."""
    x, y, yaw = track.point_at(s, distance)
    return x, y, yaw - math.copysign(math.pi / 2, distance)


def decorations(track):
    """Dekorasi Kenney Racing Kit, semuanya di LUAR dinding.

    LiDAR (tinggi ~0.8 m) terhalang dinding (1.1 m), jadi dekorasi ini tidak
    mengubah apa yang dilihat policy RL.
    """
    parts = []
    x, y, yaw = track.point_at(config.SPAWN_S)
    parts.append(mesh("start_gate", x, y, yaw, "overheadLights"))  # gerbang start/finish
    half = track.width[track.index_at(config.SPAWN_S)] / 2
    for side in (-1, 1):
        parts.append(mesh(f"flag{side}", *beside_track(track, config.SPAWN_S + 3, side * (half + 1)), "flagCheckers"))
        parts.append(mesh(f"tent{side}", *beside_track(track, config.SPAWN_S - 15, side * (half + 6)), "tent"))

    # tribun penonton menghadap loop dan ramp (sisi kiri = luar sirkuit di kedua straight)
    stands = [config.LOOP["s"] + d for d in range(-21, 22, 7)] + [config.RAMP["s"] + d for d in (-7, 0, 7)]
    for i, s in enumerate(stands):
        parts.append(mesh(f"stand{i}", *beside_track(track, s, track.width[track.index_at(s)] / 2 + 4.5),
                          "grandStandCovered"))
    for side in (-1, 1):  # menara banner di pintu masuk loop
        s = config.LOOP["s"] - config.LOOP["radius"] - 12
        parts.append(mesh(f"banner{side}", *beside_track(track, s, side * 6.5), "bannerTowerRed"))

    # pohon acak (seed tetap), jauh dari aspal dan tribun
    rng = np.random.default_rng(7)
    lo, hi = track.xy.min(axis=0) - 40, track.xy.max(axis=0) + 40
    trees, avoid = [], [track.point_at(s)[:2] for s in stands]
    while len(trees) < 120:
        p = rng.uniform(lo, hi)
        if (np.min(np.linalg.norm(track.xy - p, axis=1)) > 10
                and all(math.dist(p, a) > 14 for a in avoid)
                and all(math.dist(p, t) > 6 for t in trees)):
            trees.append(p)
    for i, (tx, ty) in enumerate(trees):
        parts.append(mesh(f"tree{i}", tx, ty, rng.uniform(0, 2 * math.pi), "treeLarge" if i % 2 else "treeSmall"))
    return parts


def road_and_ground():
    scale = config.TRACK_SCALE
    return f"""
<model name="ground"><static>true</static><link name="link">
  <collision name="c"><geometry><plane><normal>0 0 1</normal><size>2000 2000</size></plane></geometry></collision>
  <visual name="v"><geometry><plane><normal>0 0 1</normal><size>2000 2000</size></plane></geometry>
    <material><ambient>0.3 0.45 0.25 1</ambient><diffuse>0.35 0.5 0.3 1</diffuse></material></visual>
</link></model>
<model name="road"><static>true</static><link name="link"><visual name="asphalt"><geometry>
  <mesh><uri>model://sirkuit_its/meshes/track.obj</uri><scale>{scale} {scale} 1</scale></mesh></geometry>
  <material><ambient>0.2 0.22 0.24 1</ambient><diffuse>0.25 0.27 0.29 1</diffuse></material>
</visual></link></model>"""


def build_world(obstacle_count=10, seed=42):
    track = Track()
    x, y, yaw = track.point_at(config.SPAWN_S)
    parts = [
        road_and_ground(),
        track_walls(track),
        vertical_loop(track),
        ramp(track),
        *obstacles(track, obstacle_count, seed),
        *decorations(track),
        f'<include><uri>model://race_car</uri><name>race_car</name>'
        f'<pose>{x:.3f} {y:.3f} 0.4 0 0 {yaw:.4f}</pose></include>',
    ]
    return f"""<?xml version="1.0"?>
<sdf version="1.9"><world name="{WORLD_NAME}">
<physics name="1ms" type="ignored"><max_step_size>0.001</max_step_size><real_time_factor>1</real_time_factor></physics>
<plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
<plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
<plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
<plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
<scene><ambient>0.6 0.6 0.6 1</ambient><background>0.7 0.8 0.95 1</background></scene>
<light name="sun" type="directional"><pose>0 0 100 0 0 0</pose><cast_shadows>true</cast_shadows>
  <diffuse>0.8 0.8 0.8 1</diffuse><specular>0.1 0.1 0.1 1</specular><direction>-0.4 0.2 -1</direction></light>
{chr(10).join(parts)}
</world></sdf>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--obstacles", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with open(args.output, "w") as f:
        f.write(build_world(args.obstacles, args.seed))


if __name__ == "__main__":
    main()
