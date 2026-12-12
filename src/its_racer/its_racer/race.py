"""Run one timed attempt. Only the monitor and logs have access to world pose."""
import csv
import json
import math
import signal
from pathlib import Path
from threading import Event

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from its_racer.circuit import crossed, load_track
from its_racer.driving import WHEELBASE, Decision, Steering, rule_speed
from its_racer.rl_driver import RLDriver

SCAN_TIMEOUT = 0.4
TIME_LIMIT = 600.0
PLUGIN_WHEELBASE = 1.0  # wheel_base in models/race_car/model.sdf


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class Race(Node):
    def __init__(self):
        super().__init__("its_race")
        self.folder = Path(self.declare_parameter("run_dir", "").value)
        self.settings = json.loads((self.folder / "settings.json").read_text())["settings"]
        ctrl = self.declare_parameter("controller", "v1.5").value
        policy_path = self.declare_parameter("policy", "").value
        if ctrl == "rl":
            self.driver = RLDriver(policy_path)
            self.controller_name = f"rl:{Path(policy_path).stem}"
        else:
            self.driver = Steering(self.settings["detection"])
            self.controller_name = "V1.5"
        self.scan = None
        self.pose = None
        self.speed = 0.0
        self.yaw = 0.0
        self.start = None
        self.result = None
        self.mode = ""
        self.track = load_track()
        self.gates = [275, 550, 825, 0]
        self.gate = 0
        self.log = (self.folder / "telemetry.csv").open("w", buffering=1, newline="")
        self.rows = csv.writer(self.log)
        self.rows.writerow(["elapsed_s", "sim_s", "x_m", "y_m", "z_m", "measured_mps",
                            "mode", "target_mps", "steering_deg", "aim_left_m",
                            "box_forward_m", "scan_age_s", "next_gate_m", "yaw_deg",
                            "initial_left_gap_m", "initial_right_gap_m"])
        self.scans = (self.folder / "lidar.csv").open("w", buffering=1, newline="")
        self.scan_rows = csv.writer(self.scans)
        self.commands = self.create_publisher(Twist, "/cmd_vel", 10)
        self.dashboard = self.create_publisher(String, "/race/decision", 1)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, "/race/pose", self.on_pose, qos_profile_sensor_data)
        self.create_subscription(Contacts, "/race/contacts", self.on_contact, 10)
        self.create_timer(0.05, self.drive)
        self.get_logger().info(f"V1.5 ready. Run logs: {self.folder}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_scan(self, msg):
        if self.result:
            return
        if self.scan is None:
            self.scan_rows.writerow(["sim_s", "first_rad", "step_rad",
                                     *(f"ray_{i}_m" for i in range(len(msg.ranges)))])
        self.scan = msg
        self.scan_rows.writerow([round(seconds(msg.header.stamp), 6), msg.angle_min,
                                 msg.angle_increment, *(round(r, 3) for r in msg.ranges)])

    def on_pose(self, msg):
        p = msg.pose.position
        q = msg.pose.orientation
        self.yaw = math.degrees(math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z)))
        current = (p.x, p.y, p.z, seconds(msg.header.stamp))
        previous = self.pose
        self.pose = current
        if previous is None or self.result:
            return
        dt = current[3] - previous[3]
        if dt > 0:
            self.speed = math.dist(current[:3], previous[:3]) / dt
        if self.start is None:
            return
        gate = self.gates[self.gate]
        if crossed(previous, current, self.track[gate]):
            self.gate += 1
            if self.gate == len(self.gates):
                self.end("FINISHED", "one clean lap", current[3])
            else:
                self.get_logger().info(f"Checkpoint {self.gate}/3 at {current[3] - self.start:.2f} s")

    def on_contact(self, msg):
        if self.start is None or self.result:
            return
        for hit in msg.contacts:
            names = [hit.collision1.name, hit.collision2.name]
            if not any("race_car" in name.split("::") for name in names):
                continue
            # Only barriers and boxes have contact sensors in the generated world.
            reason = "hit box" if any("box_" in name for name in names) else "hit wall"
            self.end("DID NOT FINISH", reason, seconds(msg.header.stamp), names)
            return

    def end(self, status, reason, stamp, contact=None):
        if self.result:
            return
        self.commands.publish(Twist())
        elapsed = round(max(0.0, stamp - self.start), 3)
        self.result = dict(controller=getattr(self, "controller_name", "V1.5"), **self.settings, status=status, reason=reason,
                           elapsed_s=elapsed, sim_s=stamp, contact=contact, pose=self.pose,
                           last_mode=self.mode, measured_mps=self.speed, yaw_deg=self.yaw,
                           checkpoints=min(self.gate, 3))
        (self.folder / "result.json").write_text(json.dumps(self.result, indent=2))
        self.get_logger().info(
            f"{self.result['controller']} | seed {self.settings['seed']} | boxes {self.settings['boxes']} | "
            f"{status} | {elapsed:.3f} s | {reason}")
        self.get_logger().info("Attempt ended. Close Gazebo to exit.")

    def show_decision(self, decision, speed, now, age):
        # One-way telemetry. The panel never sends steering or speed commands.
        data = dict(elapsed=now - self.start, speed=self.speed, target=speed,
                    mode=decision.mode, steering=math.degrees(decision.steering),
                    aim=decision.center, box=decision.obstacle, age=age,
                    gaps=self.driver.gaps if self.driver.side else None, gate=self.gate)
        self.dashboard.publish(String(data=json.dumps(data)))

    def drive(self):
        now = self.now()
        age = now - seconds(self.scan.header.stamp) if self.scan else math.inf
        fresh = -0.1 <= age <= SCAN_TIMEOUT and self.pose and now - self.pose[3] < 0.4
        if self.start is None:
            if not fresh or now < 1.0 or self.commands.get_subscription_count() == 0:
                self.commands.publish(Twist())
                return
            self.start = now
            self.get_logger().info("GO | timer started")
        if now - self.start >= TIME_LIMIT:
            self.end("DID NOT FINISH", "timeout", now)
            return

        decision = self.driver.decide(self.scan) if fresh else Decision("stale sensor data")
        speed = getattr(decision, "speed", None)
        if speed is None:
            speed = rule_speed(decision, self.settings)
        command = Twist()
        command.linear.x = speed
        # The plugin turns the car at the commanded yaw rate. The RL policy was trained on a
        # bicycle model with the real 1.51 m wheelbase, so convert with that; V1.5 keeps its tuning.
        wheelbase = WHEELBASE if decision.mode == "rl" else PLUGIN_WHEELBASE
        command.angular.z = speed * math.tan(decision.steering) / wheelbase
        self.commands.publish(command)
        self.show_decision(decision, speed, now, age)
        if decision.mode != self.mode:
            self.mode = decision.mode
            self.get_logger().info(f"{now - self.start:7.2f} s | {self.mode} | target {speed:.2f} m/s")
        self.rows.writerow([round(now - self.start, 3), round(now, 3), *self.pose[:3],
                            self.speed, self.mode, speed, math.degrees(decision.steering),
                            decision.center, decision.obstacle, round(age, 3), self.gates[self.gate],
                            self.yaw, *(self.driver.gaps if self.driver.side else (None, None))])


def main():
    # Finish the current callback before closing ROS subscriptions.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    closing = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: closing.set())
    node = Race()
    try:
        while not closing.is_set() and not node.result:
            rclpy.spin_once(node, timeout_sec=0.1)
        # Keep the scene open for inspection without processing more contacts.
        while not closing.wait(0.1):
            node.commands.publish(Twist())
    finally:
        node.log.close()
        node.scans.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
