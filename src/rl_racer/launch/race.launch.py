"""Satu perintah untuk menjalankan semuanya.

Satu agent (policy bawaan package):
    ros2 launch rl_racer race.launch.py
Balapan ghost 2-4 agent (policy di src/rl_racer/policies/<nama>.npz):
    ros2 launch rl_racer race.launch.py agents:=umar,budi,sari,dika laps:=3
Kalibrasi stunt (tanpa policy, kecepatan masuk stunt tetap, lihat log [KALIBRASI]):
    ros2 launch rl_racer race.launch.py obstacles:=0 test_speed:=13

1. buat world Gazebo (obstacle acak sesuai seed, satu mobil per agent)
2. jalankan Gazebo
3. jembatani topic Gazebo <-> ROS 2 untuk tiap mobil
4. jalankan satu node driver per agent + papan skor
"""
import tempfile
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from rl_racer.world_builder import WORLD_NAME, build_world


def setup(context):
    arg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    agents = [a.strip() for a in arg("agents").split(",") if a.strip()]
    laps = int(arg("laps"))
    test_speed = float(arg("test_speed"))
    share = Path(get_package_share_directory("rl_racer"))
    if test_speed and len(agents) != 1:
        raise RuntimeError("Mode kalibrasi (test_speed) hanya untuk 1 mobil.")

    # policy tiap agent: "rl" = policy bawaan, selain itu policies/<nama>.npz
    policies = {}
    for name in agents:
        path = share / "policies" / f"{name}.npz"
        if name != "rl" and not test_speed and not path.exists():
            raise RuntimeError(f"Policy {path} tidak ada. Taruh {name}.npz di src/rl_racer/policies/ "
                               "lalu colcon build lagi.")
        policies[name] = "" if name == "rl" else str(path)

    world_file = Path(tempfile.gettempdir()) / f"{WORLD_NAME}.sdf"
    world_file.write_text(build_world(int(arg("obstacles")), int(arg("seed")), agents,
                                      share / "models" / "race_car" / "model.sdf"))
    gazebo = ["gz", "sim", "-r", str(world_file)]
    if arg("gui") != "true":
        gazebo.insert(2, "-s")  # server saja, tanpa jendela

    bridge_args = [f"/world/{WORLD_NAME}/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]
    remaps = [(f"/world/{WORLD_NAME}/clock", "/clock")]
    for name in agents:
        bridge_args += [f"/model/{name}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
                        f"/model/{name}/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose",
                        f"/{name}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan"]
        remaps += [(f"/model/{name}/cmd_vel", f"/{name}/cmd_vel"),
                   (f"/model/{name}/pose", f"/{name}/race/pose")]

    sim_time = {"use_sim_time": True}
    return [
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", str(share / "models")),
        ExecuteProcess(cmd=gazebo, output="screen"),
        Node(package="ros_gz_bridge", executable="parameter_bridge", arguments=bridge_args,
             remappings=remaps, output="screen"),
        *[Node(package="rl_racer", executable="driver", namespace=name, output="screen",
               parameters=[sim_time, {"policy": policies[name], "laps": laps, "test_speed": test_speed,
                                      "start_time": float(arg("start_delay"))}]) for name in agents],
        Node(package="rl_racer", executable="scoreboard", output="screen",
             parameters=[sim_time, {"laps": laps}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("agents", default_value="rl", description="nama agent dipisah koma (maks 4)"),
        DeclareLaunchArgument("laps", default_value="3", description="jumlah lap balapan (0 = tanpa batas)"),
        DeclareLaunchArgument("start_delay", default_value="5",
                              description="semua mobil mulai serentak pada detik simulasi ini"),
        DeclareLaunchArgument("test_speed", default_value="0",
                              description="> 0: mode kalibrasi stunt dengan kecepatan ini (m/s)"),
        DeclareLaunchArgument("obstacles", default_value="10", description="jumlah obstacle"),
        DeclareLaunchArgument("seed", default_value="42", description="seed posisi obstacle"),
        DeclareLaunchArgument("gui", default_value="true", choices=["true", "false"]),
        OpaqueFunction(function=setup),
    ])
