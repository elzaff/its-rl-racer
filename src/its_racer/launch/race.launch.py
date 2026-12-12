"""One command starts the ITS Circuit, ROS bridge and V1.5 controller."""
import json
from datetime import datetime
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, ExecuteProcess
from launch.actions import OpaqueFunction, Shutdown, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from its_racer.circuit import load_track, place_boxes
from its_racer.settings import BOX_SLOTS, FIELDS, validate
from its_racer.world import build_world


def follow_car(delay):
    # The camera plugin needs FOLLOW mode after the scene has loaded.
    message = ('track_mode: FOLLOW, follow_target: {name: "race_car"}, '
               'follow_offset: {x: -10, z: 6}, follow_pgain: 0.08, track_pgain: 0.08')
    return TimerAction(period=delay, actions=[
        ExecuteProcess(cmd=["gz", "topic", "-t", "/gui/track", "-m", "gz.msgs.CameraTrack",
                            "-p", message])
    ])


def start_race(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    settings = {key: type(default)(arg(key)) for key, (_, default) in FIELDS.items()}
    validate(settings)
    controller = arg("controller")
    agent = arg("agent").strip()
    share = Path(get_package_share_directory("its_racer"))
    policy_path = ""
    if controller == "rl":
        if agent and Path(agent).is_file():
            policy_path = str(Path(agent).resolve())
        elif agent:
            candidate = share / "policies" / f"{agent}.npz"
            if not candidate.is_file():
                raise RuntimeError(f"Policy {candidate} not found. Place {agent}.npz in src/its_racer/policies/ and rebuild.")
            policy_path = str(candidate)
        else:
            found = sorted((share / "policies").glob("*.npz")) if (share / "policies").is_dir() else []
            if not found:
                raise RuntimeError("No .npz policy found in share/its_racer/policies/. Pass agent:=<name> or rebuild with a policy.")
            policy_path = str(found[0])
            agent = found[0].stem
    ctrl_label = f"rl:{Path(policy_path).stem if policy_path else agent}" if controller == "rl" else "V1.5"

    folder = Path(arg("run_dir")).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    track = load_track()
    boxes = place_boxes(track, BOX_SLOTS, settings["boxes"], settings["seed"])
    metadata = dict(controller=ctrl_label, settings=settings, boxes=boxes, ramp_m=566)
    (folder / "settings.json").write_text(json.dumps(metadata, indent=2))
    world = folder / "its.sdf"
    world.write_text(build_world(track, boxes, settings["pace"]))
    gazebo = ["gz", "sim"]
    camera = []
    if arg("gui") == "true":
        gazebo.extend(["--gui-config", str(share / "launch" / "race.gui.config")])
        camera = [follow_car(5.0), follow_car(12.0)]  # retry on slower WSL starts
    else:
        gazebo.append("-s")
    if arg("paused") == "false":
        gazebo.append("-r")
    gazebo.append(str(world))

    clock = "/world/its/clock"
    return [
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", str(share / "models")),
        ExecuteProcess(cmd=gazebo, output="screen", on_exit=[Shutdown(reason="Gazebo closed")]),
        *camera,
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
             arguments=[
                 f"{clock}@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
                 "/world/its/stats@ros_gz_interfaces/msg/WorldStatistics[gz.msgs.WorldStatistics",
                 "/world/its/control@ros_gz_interfaces/srv/ControlWorld",
                 "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                 "/model/race_car/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose",
                 "/race/contacts@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts",
                 "/model/race_car/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
             ],
             remappings=[(clock, "/clock"), ("/model/race_car/pose", "/race/pose"),
                         ("/model/race_car/cmd_vel", "/cmd_vel")],
             on_exit=[Shutdown(reason="Bridge exited")]),
        Node(package="its_racer", executable="race", output="screen",
             parameters=[{"use_sim_time": True,
                          "run_dir": ParameterValue(str(folder), value_type=str),
                          "controller": ParameterValue(controller, value_type=str),
                          "policy": ParameterValue(policy_path, value_type=str)}],
             on_exit=[Shutdown(reason="Controller exited")]),
    ]


def generate_launch_description():
    run = Path.cwd().parent / "its-racer-runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return LaunchDescription([
        DeclareLaunchArgument("run_dir", default_value=str(run)),
        DeclareLaunchArgument("gui", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("paused", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("controller", default_value="v1.5", choices=["v1.5", "rl"]),
        DeclareLaunchArgument("agent", default_value=""),
        *[DeclareLaunchArgument(name, default_value=str(default), description=label)
          for name, (label, default) in FIELDS.items()],
        OpaqueFunction(function=start_race),
    ])
