"""Node ROS 2 yang menyetir mobil di Gazebo.

Satu node per agent, dijalankan di namespace = nama agent (misal /umar):
Input : /umar/scan (LiDAR) dan /umar/race/pose (posisi mobil dari simulator)
Output: /umar/cmd_vel (kecepatan + belok), dan tiap lap selesai -> /race/laps

Parameter:
  policy      path .npz (kosong = policy bawaan package)
  laps        jumlah lap sampai finis (0 = tanpa batas)
  start_time  waktu simulasi (detik) saat semua mobil boleh jalan, supaya start serentak
  test_speed  > 0 = MODE KALIBRASI: tanpa policy, mobil ikut garis tengah dan masuk
              loop/ramp dengan kecepatan ini, lalu melaporkan stunt berhasil/gagal

Di trek biasa  -> policy RL memegang setir + gas dari data LiDAR.
Di zona stunt  -> setir dari StuntPilot (pakai pose), gas tetap dari policy RL.
Di dalam loop  -> gas ditahan di kecepatan saat masuk loop (seperti di simulator 2D,
                  yang menentukan berhasil/gagal adalah kecepatan masuk).
Sensor basi    -> kalau LiDAR atau pose tidak datang > 0,5 s, mobil berhenti.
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
from rl_racer.stunts import StuntPilot, ramp_geometry
from rl_racer.track import STUNTS, Track

STALE_AFTER = 0.5      # detik tanpa data sensor sebelum mobil dihentikan
CRUISE_SPEED = 6.0     # mode kalibrasi: kecepatan di luar pendekatan stunt (aman di tikungan)
APPROACH = 45.0        # mode kalibrasi: mulai ngebut sejauh ini sebelum titik stunt (m)


class Driver(Node):
    def __init__(self):
        super().__init__("rl_driver")
        self.name = self.get_namespace().strip("/") or "rl"
        policy_path = self.declare_parameter("policy", "").value
        self.laps_target = self.declare_parameter("laps", 0).value
        self.start_time = float(self.declare_parameter("start_time", 0.0).value)
        self.test_speed = float(self.declare_parameter("test_speed", 0.0).value)
        self.policy = None if self.test_speed else (Policy(policy_path) if policy_path else Policy())
        self.track = Track()
        self.pilot = StuntPilot(self.track)
        self.scan, self.scan_time = None, None
        self.pose, self.pose_time = None, None   # pose = (x, y, z, yaw, stempel waktu)
        self.speed = 0.0
        self.last_action = np.zeros(2, np.float32)
        self.index = None
        self.distance = 0.0       # total jarak maju, untuk hitung lap
        self.race_start = self.start_time if self.start_time > 0 else None
        self.lap_start = self.race_start
        self.laps_done = 0
        self.mode = None
        self.loop_speed = 0.0     # kecepatan yang ditahan selama di dalam loop
        self.watch = None         # catatan stunt yang sedang dilewati (mode kalibrasi)

        # nama topic relatif -> otomatis diberi awalan namespace agent
        self.create_subscription(LaserScan, "scan", self.on_scan, 10)
        self.create_subscription(PoseStamped, "race/pose", self.on_pose, 10)
        self.cmd_pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.lap_pub = self.create_publisher(String, "/race/laps", 10)
        self.create_timer(config.CONTROL_DT, self.drive)

    # ---------------- sensor ----------------
    def on_scan(self, msg):
        self.scan = np.array(msg.ranges[::config.LIDAR_STEP], dtype=np.float32)
        self.scan_time = self.now()

    def on_pose(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.pose is not None and t > self.pose[4]:
            measured = math.dist((p.x, p.y, p.z), self.pose[:3]) / (t - self.pose[4])
            self.speed = 0.7 * self.speed + 0.3 * measured  # haluskan noise
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, p.z, yaw, t)
        self.pose_time = self.now()

    def sensors_fresh(self, now):
        return (self.scan_time is not None and self.pose_time is not None
                and now - self.scan_time <= STALE_AFTER and now - self.pose_time <= STALE_AFTER)

    # ---------------- setir ----------------
    def drive(self):
        now = self.now()
        if not self.sensors_fresh(now):
            return self.stop("sensor belum ada / basi, berhenti")
        if now < self.start_time:
            return self.stop(f"menunggu start (t={self.start_time:.0f} s)")
        if self.laps_target and self.laps_done >= self.laps_target:
            return self.stop("finis")
        x, y, z, yaw, _ = self.pose
        self.update_lap(x, y)
        s = self.track.s[self.index]
        features = self.track.stunt_features(s)

        if self.test_speed:
            steer, speed = self.follow_centerline(x, y, yaw), self.calibration_speed(features)
        else:
            self.last_action = self.policy(make_observation(self.scan, self.speed, self.last_action, features))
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
        if self.test_speed:
            self.watch_stunt(stunt, x, y, z)
        who = "kalibrasi" if self.test_speed else "RL"
        self.set_mode(f"stunt {stunt} (setir autopilot, gas {who})" if stunt else who)
        self.send(steer, speed)

    def follow_centerline(self, x, y, yaw):
        """Mode kalibrasi: arahkan ke titik garis tengah 8 m di depan."""
        tx, ty, _ = self.track.point_at(self.track.s[self.index] + 8.0)
        error = math.atan2(ty - y, tx - x) - yaw
        error = (error + math.pi) % (2 * math.pi) - math.pi
        return max(-config.MAX_STEER, min(config.MAX_STEER, error))

    def calibration_speed(self, features):
        distance, in_zone = features[0] * config.STUNT_VIEW, features[3]
        return self.test_speed if in_zone or 0 <= distance <= APPROACH else CRUISE_SPEED

    def watch_stunt(self, stunt, x, y, z):
        """Mode kalibrasi: catat kejadian di zona stunt, laporkan saat keluar zona (atau macet)."""
        if stunt and self.watch is None:
            self.watch = {"name": stunt, "speed": None, "max_z": 0.0, "deck_z": 0.0, "stuck": 0.0}
        if self.watch is None:
            return
        w, geo = self.watch, ramp_geometry()
        forward, _ = self.track.to_local(STUNTS[w["name"]]["s"], x, y)
        if w["speed"] is None and forward >= 0:
            w["speed"] = self.speed  # kecepatan di dasar loop / kaki ramp
        w["max_z"] = max(w["max_z"], z)
        if geo["deck_start"] + 1 <= forward <= geo["deck_end"] - 1:
            w["deck_z"] = max(w["deck_z"], z)
        w["stuck"] = w["stuck"] + config.CONTROL_DT if self.speed < 0.3 else 0.0
        if stunt and w["stuck"] < 3.0:
            return
        if w["name"] == "loop":
            ok = w["max_z"] > 1.6 * config.LOOP["radius"]   # sampai dekat puncak loop
        else:
            ok = w["deck_z"] > 0.5 * geo["height"]          # mendarat di dek, bukan di celah
        ok = ok and w["stuck"] < 3.0
        speed = "?" if w["speed"] is None else f"{w['speed']:.1f}"
        self.get_logger().info(f"[KALIBRASI] {w['name']}: kecepatan {speed} m/s -> "
                               f"{'BERHASIL' if ok else 'GAGAL'} (z maks {w['max_z']:.2f} m)")
        self.watch = None

    # ---------------- lap & perintah ----------------
    def update_lap(self, x, y):
        new_index = self.track.nearest_index(x, y, hint=self.index)
        if self.index is not None:
            self.distance += self.track.progress(self.index, new_index)
        self.index = new_index
        if self.race_start is None:  # tanpa start_time: waktu mulai = data pertama
            self.race_start = self.lap_start = self.now()
        if self.distance >= self.track.length:
            self.distance -= self.track.length
            self.laps_done += 1
            lap_time, total = self.now() - self.lap_start, self.now() - self.race_start
            self.get_logger().info(f"LAP {self.laps_done} selesai dalam {lap_time:.1f} s")
            self.lap_pub.publish(String(data=f"{self.name},{self.laps_done},{lap_time:.2f},{total:.2f}"))
            self.lap_start = self.now()

    def stop(self, reason):
        self.set_mode(reason)
        self.send(0.0, 0.0)

    def send(self, steer, speed):
        msg = Twist()
        msg.linear.x = speed
        # plugin Ackermann menerima yaw rate, lalu mengubahnya kembali jadi sudut setir
        msg.angular.z = speed * math.tan(steer) / config.WHEELBASE_PLUGIN
        self.cmd_pub.publish(msg)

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
