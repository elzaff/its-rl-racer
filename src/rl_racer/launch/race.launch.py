"""Satu perintah untuk menjalankan semuanya:

    ros2 launch rl_racer race.launch.py obstacles:=10 seed:=42

1. buat world Gazebo (obstacle acak sesuai seed)
2. jalankan Gazebo
3. jembatani topic Gazebo <-> ROS 2
4. jalankan node driver (RL + autopilot stunt)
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
    obstacles = int(LaunchConfiguration("obstacles").perform(context))
    seed = int(LaunchConfiguration("seed").perform(context))
    gui = LaunchConfiguration("gui").perform(context) == "true"

    world_file = Path(tempfile.gettempdir()) / f"{WORLD_NAME}.sdf"
    world_file.write_text(build_world(obstacles, seed))

    gazebo = ["gz", "sim", "-r", str(world_file)]
    if not gui:
        gazebo.insert(2, "-s")  # server saja, tanpa jendela

    share = Path(get_package_share_directory("rl_racer"))
    return [
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", str(share / "models")),
        ExecuteProcess(cmd=gazebo, output="screen"),
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            arguments=[
                "/model/race_car/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
                "/model/race_car/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose",
                "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                f"/world/{WORLD_NAME}/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            ],
            remappings=[
                ("/model/race_car/cmd_vel", "/cmd_vel"),
                ("/model/race_car/pose", "/race/pose"),
                (f"/world/{WORLD_NAME}/clock", "/clock"),
            ],
            output="screen",
        ),
        Node(package="rl_racer", executable="driver", output="screen",
             parameters=[{"use_sim_time": True}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("obstacles", default_value="10", description="jumlah obstacle"),
        DeclareLaunchArgument("seed", default_value="42", description="seed posisi obstacle"),
        DeclareLaunchArgument("gui", default_value="true", choices=["true", "false"]),
        OpaqueFunction(function=setup),
    ])
