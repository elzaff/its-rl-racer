from glob import glob

from setuptools import setup

setup(
    name="rl_racer",
    version="0.1.0",
    packages=["rl_racer"],
    package_data={"rl_racer": ["waypoints_1m.csv", "policy.npz"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/rl_racer"]),
        ("share/rl_racer", ["package.xml"]),
        ("share/rl_racer/launch", glob("launch/*.launch.py")),
        ("share/rl_racer/policies", glob("policies/*.npz")),
        ("share/rl_racer/models/race_car", glob("models/race_car/*")),
        ("share/rl_racer/models/sirkuit_its/meshes", glob("models/sirkuit_its/meshes/*")),
        ("share/rl_racer/models/kenney", ["models/kenney/LICENSE.txt"]),
        ("share/rl_racer/models/kenney/meshes", glob("models/kenney/meshes/*.*")),
        ("share/rl_racer/models/kenney/meshes/Textures", glob("models/kenney/meshes/Textures/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="FP Robot group",
    maintainer_email="fp-robot@example.invalid",
    description="Reinforcement-learning race car on Sirkuit ITS with a vertical loop and ramp",
    license="Apache-2.0",
    entry_points={"console_scripts": ["driver = rl_racer.driver_node:main",
                                     "scoreboard = rl_racer.scoreboard_node:main"]},
)
