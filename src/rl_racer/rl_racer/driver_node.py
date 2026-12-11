"""Node ROS 2 yang menyetir mobil di Gazebo.

Satu node per agent, dijalankan di namespace = nama agent (misal /umar):
Input : /umar/scan (LiDAR) dan /umar/race/pose (posisi mobil dari simulator)
Output: /umar/cmd_vel (kecepatan + belok), dan tiap lap selesai -> /race/laps
Parameter: policy (path .npz, kosong = policy bawaan package), laps (0 = tanpa batas)

Di trek biasa  -> policy RL memegang setir + gas dari data LiDAR.
Di zona stunt  -> setir dari StuntPilot (pakai pose), gas tetap dari policy RL.
Di dalam loop  -> gas ditahan di kecepatan saat masuk loop (seperti di simulator 2D,
                  yang menentukan berhasil/gagal adalah kecepatan masuk).
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from rl_racer import config
from rl_racer.policy import Policy, action_to_command, make_observation
from rl_racer.stunts import StuntPilot
from rl_racer.track import Track


class Driver(Node):
    def __init__(self):
        super().__init__("rl_driver")
        self.name = self.get_namespace().strip("/") or "rl"
        policy_path = self.declare_parameter("policy", "").value
        self.laps_target = self.declare_parameter("laps", 0).value
        self.policy = Policy(policy_path) if policy_path else Policy()
        self.track = Track()
        self.pilot = StuntPilot(self.track)
        self.scan = None
        self.scan_time = None
        self.pose = None          # (x, y, z, waktu)
        self.speed = 0.0
        self.last_action = np.zeros(2, np.float32)
        self.index = None
        self.distance = 0.0       # total jarak maju, untuk hitung lap
        self.lap_start = None
        self.race_start = None
        self.laps_done = 0
        self.mode = None
        self.loop_speed = 0.0     # kecepatan yang ditahan selama di dalam loop

        # nama topic relatif -> otomatis diberi awalan namespace agent
        self.create_subscription(LaserScan, "scan", self.on_scan, 10)
        self.create_subscription(PoseStamped, "race/pose", self.on_pose, 10)
        self.cmd_pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.lap_pub = self.create_publisher(String, "/race/laps", 10)
        self.create_timer(config.CONTROL_DT, self.drive)

    def on_scan(self, msg):
        self.scan = np.array(msg.ranges[::config.LIDAR_STEP], dtype=np.float32)
        self.scan_time = self.now()

    def on_pose(self, msg):
        p = msg.pose.position
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.pose is not None and t > self.pose[3]:
            measured = math.dist((p.x, p.y, p.z), self.pose[:3]) / (t - self.pose[3])
            self.speed = 0.7 * self.speed + 0.3 * measured  # haluskan noise
        self.pose = (p.x, p.y, p.z, t)

    def drive(self):
        if self.scan is None or self.pose is None or self.now() - self.scan_time > 0.5:
            self.send(0.0, 0.0)  # sensor belum ada / macet -> berhenti
            return
        if self.laps_target and self.laps_done >= self.laps_target:
            self.send(0.0, 0.0)  # sudah finis
            return
        x, y, z, _ = self.pose
        self.update_lap(x, y)

        s = self.track.s[self.index]
        observation = make_observation(self.scan, self.speed, self.last_action, self.track.stunt_features(s))
        self.last_action = self.policy(observation)
        steer, speed = action_to_command(self.last_action)

        stunt = self.track.stunt_at(s)
        if stunt:
            steer = self.pilot.steer(stunt, x, y, z, self.speed, config.CONTROL_DT)
            if self.pilot.phase == "loop":
                speed = self.loop_speed  # tahan gas selama berputar di loop
            else:
                self.loop_speed = speed
        else:
            self.pilot.reset()
        self.set_mode(f"stunt {stunt} (setir autopilot, gas RL)" if stunt else "RL")
        self.send(steer, speed)

    def send(self, steer, speed):
        msg = Twist()
        msg.linear.x = speed
        # plugin Ackermann menerima yaw rate, lalu mengubahnya kembali jadi sudut setir
        msg.angular.z = speed * math.tan(steer) / config.WHEELBASE_PLUGIN
        self.cmd_pub.publish(msg)

    def update_lap(self, x, y):
        new_index = self.track.nearest_index(x, y, hint=self.index)
        if self.index is not None:
            self.distance += self.track.progress(self.index, new_index)
        self.index = new_index
        if self.lap_start is None:
            self.lap_start = self.race_start = self.now()
        if self.distance >= self.track.length:
            self.distance -= self.track.length
            self.laps_done += 1
            lap_time, total = self.now() - self.lap_start, self.now() - self.race_start
            self.get_logger().info(f"LAP {self.laps_done} selesai dalam {lap_time:.1f} s")
            self.lap_pub.publish(String(data=f"{self.name},{self.laps_done},{lap_time:.2f},{total:.2f}"))
            self.lap_start = self.now()

    def set_mode(self, mode):
        if mode != self.mode:
            self.get_logger().info(f"Mode: {mode}")
            self.mode = mode

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9


def main():
    rclpy.init()
    node = Driver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.send(0.0, 0.0)
        node.destroy_node()
        rclpy.try_shutdown()
