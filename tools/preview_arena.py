"""Gambar pratinjau arena TANPA Gazebo, langsung dari world SDF yang dibuat world_builder.

    python tools/preview_arena.py --obstacles 10 --seed 42   # hasil: docs/arena_preview.png

Yang digambar = isi world yang sama persis dengan yang dikirim ke Gazebo:
balok (dinding, loop, ramp, obstacle) dan mesh 3D Kenney (mobil, tribun, pohon, gerbang).
"""
import argparse
import math
import sys
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "src" / "rl_racer" / "models"
sys.path.insert(0, str(ROOT / "src" / "rl_racer"))

from rl_racer import config  # noqa: E402
from rl_racer.track import Track  # noqa: E402
from rl_racer.world_builder import build_world  # noqa: E402

BOX_FACES = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
CAR_MESH_OFFSET = (0.0, 0.0, 0.0)  # mesh mobil: titik asalnya sudah di tanah, tengah mobil


def rotation(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (f(a) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def read_pose(element):
    pose = element.find("pose")
    values = [float(v) for v in pose.text.split()] if pose is not None else [0.0] * 6
    return np.array(values[:3]), rotation(*values[3:])


@lru_cache(maxsize=None)
def load_obj(uri):
    """Baca mesh OBJ + warna dari file MTL: (titik, daftar face, warna per face)."""
    path = MODELS / uri.replace("model://", "")
    colors, current, verts, faces, face_colors = {}, None, [], [], []
    for line in path.with_suffix(".mtl").read_text().splitlines():
        if line.startswith("newmtl"):
            current = line.split()[1]
        elif line.startswith("Kd"):
            colors[current] = tuple(float(v) for v in line.split()[1:4])
    for line in path.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            verts.append([float(v) for v in p[1:4]])
        elif p[0] == "usemtl":
            current = p[1]
        elif p[0] == "f":
            faces.append([int(v.split("/")[0]) - 1 for v in p[1:]])
            face_colors.append(colors.get(current, (1, 1, 1)))
    return np.array(verts), faces, face_colors


def shapes(world):
    """Semua permukaan di world: (nama model, poligon 3D, warna)."""
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / 2
    for model in world.iter("model"):
        m_pos, m_rot = read_pose(model)
        for visual in model.iter("visual"):
            b_pos, b_rot = read_pose(visual)
            size, uri = visual.find("geometry/box/size"), visual.find("geometry/mesh/uri")
            if size is not None:
                corners = (b_rot @ (signs * [float(v) for v in size.text.split()]).T).T + b_pos
                corners = (m_rot @ corners.T).T + m_pos
                color = tuple(float(v) for v in visual.find("material/diffuse").text.split()[:3])
                for face in BOX_FACES:
                    yield model.get("name"), corners[face], color
            elif uri is not None and "kenney" in uri.text:
                verts, faces, colors = load_obj(uri.text)
                world_verts = (m_rot @ ((b_rot @ verts.T).T + b_pos).T).T + m_pos
                for face, color in zip(faces, colors):
                    yield model.get("name"), world_verts[face], color


def car_shapes(x, y, yaw):
    """Mobil (mesh Kenney) di posisi tertentu, untuk pembanding ukuran."""
    verts, faces, colors = load_obj("model://kenney/meshes/raceCarGreen.obj")
    world_verts = (rotation(0, 0, yaw) @ verts.T).T + [x, y, 0]
    return [("car", world_verts[f], c) for f, c in zip(faces, colors)]


def draw_3d(ax, items, center, title, span=12.0, view=(20, -60)):
    near = [i for i in items if np.abs(i[1][:, :2].mean(axis=0) - center[:2]).max() < span]
    ax.add_collection3d(Poly3DCollection([p for _, p, _ in near], facecolors=[c for *_, c in near],
                                         edgecolors=(0, 0, 0, 0.08), linewidths=0.2))
    ax.set(xlim=(center[0] - span, center[0] + span), ylim=(center[1] - span, center[1] + span),
           zlim=(0, span), title=title)
    ax.set_box_aspect((1, 1, 0.5))
    ax.view_init(*view)
    ax.set_axis_off()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obstacles", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(ROOT / "docs" / "arena_preview.png"))
    args = parser.parse_args()

    track = Track()
    world = ET.fromstring(build_world(args.obstacles, args.seed))
    items = list(shapes(world))

    fig = plt.figure(figsize=(18, 15))
    # ---------- tampak atas ----------
    top = fig.add_axes([0.01, 0.45, 0.98, 0.53])
    top.set_facecolor((0.35, 0.5, 0.3))
    road = np.vstack([track.left, track.right[::-1]])
    top.fill(road[:, 0], road[:, 1], color=(0.25, 0.27, 0.29))
    flat = sorted(items, key=lambda i: i[1][:, 2].max())  # yang lebih tinggi digambar belakangan
    top.add_collection(PolyCollection([p[:, :2] for _, p, _ in flat], facecolors=[c for *_, c in flat],
                                      linewidths=0))
    for name in ("loop", "ramp"):  # zona autopilot
        st = config.LOOP if name == "loop" else config.RAMP
        a, b = track.point_at(st["s"] - st["start"]), track.point_at(st["s"] + st["end"])
        top.plot([a[0], b[0]], [a[1], b[1]], color="cyan", lw=10, alpha=0.35, solid_capstyle="butt")
    for s, text in [(config.SPAWN_S, "START"), (config.LOOP["s"], "VERTICAL LOOP"), (config.RAMP["s"], "RAMP")]:
        px, py, _ = track.point_at(s, -16)
        top.annotate(text, (px, py), fontsize=13, weight="bold", ha="center", color="white")
    top.set_aspect("equal")
    top.autoscale()
    top.set_xticks([])
    top.set_yticks([])
    top.set_title(f"Sirkuit ITS, tampak atas: lap {track.length:.0f} m, {args.obstacles} obstacle merah (seed "
                  f"{args.seed}), biru muda = zona autopilot stunt", fontsize=13)

    # ---------- close-up 3D ----------
    sx, sy, syaw = track.point_at(config.SPAWN_S)
    lx, ly, lyaw = track.point_at(config.LOOP["s"] - 7, -config.LOOP["lane_offset"])
    rx, ry, ryaw = track.point_at(config.RAMP["s"] - 5)
    panels = [
        ("Start / finish", (sx, sy), car_shapes(sx, sy, syaw), (15, math.degrees(syaw) + 200)),
        (f"Vertical loop R={config.LOOP['radius']:.0f} m + tribun", track.point_at(config.LOOP["s"])[:2],
         car_shapes(lx, ly, lyaw), (18, -70)),
        (f"Ramp lompat celah {config.RAMP['gap']:.0f} m", track.point_at(config.RAMP["s"] + 10)[:2],
         car_shapes(rx, ry, ryaw), (20, -55)),
    ]
    for k, (title, center, car, view) in enumerate(panels):
        ax = fig.add_axes([k / 3, 0.0, 1 / 3, 0.44], projection="3d")
        draw_3d(ax, items + car, np.array(center), title, view=view)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=100)
    print(f"Disimpan ke {args.out}")


if __name__ == "__main__":
    main()
