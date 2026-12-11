"""Ambil model dari Kenney Racing Kit (CC0, https://kenney.nl/assets/racing-kit) dan siapkan untuk Gazebo.

    python tools/import_kenney.py racing-kit.zip raceCarGreen:1.7 treeLarge:5 ...

Untuk tiap model `nama:skala`:
  - putar dari Y-atas (Kenney) ke Z-atas (Gazebo), sumbu depan Kenney (-Z) jadi +X
  - perbesar sesuai skala (model Kenney kecil, 1 unit kira-kira 1 petak jalan)
  - geser titik asal ke tengah-bawah model, supaya mudah ditaruh di tanah (z = 0)
Hasil: src/rl_racer/models/kenney/meshes/<nama>.obj + .mtl (+ tekstur kalau ada)
"""
import sys
import zipfile
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src" / "rl_racer" / "models" / "kenney" / "meshes"
SRC = "Models/OBJ format/"


def convert(text, scale):
    def rotate(values):  # Kenney (x, y, z) -> Gazebo (-z, -x, y)
        x, y, z = (float(v) for v in values[:3])
        return -z, -x, y

    verts = [rotate(line.split()[1:]) for line in text.splitlines() if line.startswith("v ")]
    lo = [min(v[i] for v in verts) for i in range(3)]
    hi = [max(v[i] for v in verts) for i in range(3)]
    shift = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2])  # tengah-bawah jadi titik asal

    out = []
    for line in text.splitlines():
        if line.startswith("v "):
            p = rotate(line.split()[1:])
            out.append("v " + " ".join(f"{(p[i] - shift[i]) * scale:.5f}" for i in range(3)))
        elif line.startswith("vn "):
            out.append("vn " + " ".join(f"{c:.5f}" for c in rotate(line.split()[1:])))
        else:
            out.append(line)
    size = [(hi[i] - lo[i]) * scale for i in range(3)]
    return "\n".join(out) + "\n", size


def main():
    archive, models = zipfile.ZipFile(sys.argv[1]), sys.argv[2:]
    OUT.mkdir(parents=True, exist_ok=True)
    for item in models:
        name, scale = item.split(":")
        obj, size = convert(archive.read(f"{SRC}{name}.obj").decode(), float(scale))
        (OUT / f"{name}.obj").write_text(obj)
        mtl = archive.read(f"{SRC}{name}.mtl").decode()
        (OUT / f"{name}.mtl").write_text(mtl)
        for line in mtl.splitlines():  # salin tekstur yang dipakai
            if line.startswith("map_Kd"):
                texture = line.split()[1]
                (OUT / texture).parent.mkdir(exist_ok=True)
                (OUT / texture).write_bytes(archive.read(SRC + texture))
        print(f"{name:20s} panjang x lebar x tinggi = {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} m")
    (OUT.parent / "LICENSE.txt").write_text(archive.read("License.txt").decode())


if __name__ == "__main__":
    main()
