"""Buat its-rl-racer.zip untuk teman-teman (Colab/Kaggle), di folder SEBELAH repo.

    python tools/make_zip.py

Isi zip = folder its-rl-racer/ tanpa hasil build/training, ditambah VERSION.txt
(versi git + tanggal), yang dicetak notebook supaya jelas kode versi mana yang dipakai.
"""
import datetime
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"build", "install", "log", "__pycache__", ".git", "output", "output_gpu", "runs", ".pytest_cache"}


def main():
    version = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"],
                             capture_output=True, text=True, check=True).stdout.strip()
    version += " " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    target = ROOT.parent / "its-rl-racer.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(ROOT.rglob("*")):
            rel = f.relative_to(ROOT)
            if f.is_file() and not SKIP & set(rel.parts) and f.suffix != ".pyc":
                z.write(f, f"its-rl-racer/{rel.as_posix()}")
        z.writestr("its-rl-racer/VERSION.txt", version + "\n")
    print(f"{target} ({target.stat().st_size // 1024} KB), versi {version}")


if __name__ == "__main__":
    main()
