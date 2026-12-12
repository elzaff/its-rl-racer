from glob import glob
from pathlib import Path

from setuptools import setup

assets = [
    ("share/ament_index/resource_index/packages", ["resource/its_racer"]),
    ("share/its_racer", ["package.xml"]),
    ("share/its_racer/launch", glob("launch/race.*")),
    ("share/its_racer/policies", glob("policies/*.npz")),
]
for folder in ("race_car", "kenney", "kenney/meshes", "sirkuit_its/meshes"):
    files = [str(p) for p in Path("models", folder).iterdir() if p.is_file()]
    assets.append((f"share/its_racer/models/{folder}", files))

setup(
    name="its_racer",
    version="1.5.0",
    packages=["its_racer"],
    package_data={"its_racer": ["waypoints_1m.csv"]},
    data_files=assets,
    install_requires=["setuptools"],
    entry_points={"console_scripts": [
        "terminal = its_racer.terminal:main",
        "race = its_racer.race:main",
    ]},
)
