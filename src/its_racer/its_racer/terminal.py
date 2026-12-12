"""Race Control for WSLg. Launch one Gazebo session and observe its ROS topics."""
import json
import math
import os
import signal
import subprocess
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path
from tkinter import messagebox

import rclpy
from rclpy.qos import qos_profile_sensor_data
from ros_gz_interfaces.msg import WorldStatistics
from ros_gz_interfaces.srv import ControlWorld
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from its_racer.dashboard import Dashboard, DIM, GOLD, MINT, RED, stamp


class RacePanel:
    def __init__(self, root):
        self.root = root
        self.ui = Dashboard(root)
        self.process = None
        self.closing = False
        self.stopping = False
        self.node = None
        for key in self.ui.buttons:
            self.ui.buttons[key].configure(command=getattr(self, key))
        self.ui.controls()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(50, self.poll)

    def start(self):
        try:
            settings = self.ui.values()
        except ValueError as error:
            messagebox.showerror("Race settings", str(error), parent=self.root)
            return
        folder = Path.cwd().parent / "its-racer-runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        command = ["ros2", "launch", "its_racer", "race.launch.py", f"run_dir:={folder}"]
        command.extend(f"{key}:={value}" for key, value in settings.items())
        try:
            folder.mkdir(parents=True)
            with (folder / "console.log").open("w") as log:
                self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED":"1",
                                                 "ROS_LOG_DIR":str(folder / "ros")})
        except OSError as error:
            messagebox.showerror("Launch error", str(error), parent=self.root)
            return

        self.folder = folder
        self.result = self.request = self.stats = self.scan = self.data = None
        self.timing = deque()
        self.last_mode = ""
        self.last_gate = 0
        self.stopping = False
        self.ui.reset_data()
        self.ui.controls(active=True)
        self.ui.status.config(text="OPENING GAZEBO    /    Waiting for the simulator", fg=GOLD)
        self.ui.event(f"Seed {settings['seed']}   •   Boxes {settings['boxes']}   •   Target {settings['pace']}×")
        self.ui.event(f"Run   {folder.name}")
        self.node = rclpy.create_node("its_control_panel")
        self.service = self.node.create_client(ControlWorld, "/world/its/control")
        self.node.create_subscription(WorldStatistics, "/world/its/stats", self.on_stats, qos_profile_sensor_data)
        self.node.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.node.create_subscription(String, "/race/decision", self.on_decision, 1)

    def on_stats(self, message):
        self.stats = message
        if message.paused:
            self.timing.clear()
            self.ui.metrics["pace"].config(text="Paused")
            return
        # Smooth the display over two real seconds, excluding pauses.
        wall = message.real_time.sec + message.real_time.nanosec * 1e-9
        sim = message.sim_time.sec + message.sim_time.nanosec * 1e-9
        self.timing.append((wall, sim))
        while wall - self.timing[0][0] > 2:
            self.timing.popleft()
        dt = wall - self.timing[0][0]
        value = (sim - self.timing[0][1]) / dt if dt > 0.25 else None
        self.ui.metrics["pace"].config(text=f"{value:.2f}×" if value is not None else "—")

    def on_scan(self, message):
        self.scan = message

    def on_decision(self, message):
        data = json.loads(message.data)
        self.data = data
        when = stamp(data["elapsed"])
        if data["mode"] != self.last_mode:
            self.last_mode = data["mode"]
            self.ui.event(f"{when}   {self.last_mode.upper():<20}  {data['target']:.2f} m/s")
        if data["gate"] != self.last_gate:
            self.last_gate = data["gate"]
            self.ui.event(f"{when}   Checkpoint {self.last_gate} / 3")

    def play(self):
        if self.request or not self.stats or self.result:
            return
        request = ControlWorld.Request()
        request.world_control.pause = not self.stats.paused
        self.request = self.service.call_async(request)
        self.request_time = time.monotonic()
        self.ui.controls(active=True, paused=self.stats.paused)

    def stop(self):
        if self.process and self.process.poll() is None and not self.stopping:
            self.stopping = True
            self.stop_time = time.monotonic()
            self.ui.controls(active=True, stopping=True)
            self.ui.status.config(text="CLOSING GAZEBO", fg=DIM)
            self.process.send_signal(signal.SIGINT)

    def reset(self):
        self.ui.defaults()
        self.ui.reset_data()

    def close(self):
        self.closing = True
        if self.process:
            self.stop()
        else:
            self.root.destroy()

    def check_result(self):
        path = self.folder / "result.json"
        if not path.is_file():
            return
        try:
            result = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return  # the monitor may still be writing
        self.result = result
        color = MINT if result["status"] == "FINISHED" else RED
        self.ui.mode.config(text=result["status"], fg=color)
        self.ui.reason.config(text=result["reason"].capitalize() + "   •   Last readings held at race end.")
        self.ui.detail.config(text=f"Seed {result['seed']}   /   {result['boxes']} boxes   /   V1.5")
        self.ui.metrics["time"].config(text=stamp(result["elapsed_s"]))
        self.ui.metrics["speed"].config(text=f"{result['measured_mps']:.2f}")
        self.ui.metrics["target"].config(text="0.00")
        self.ui.readings["Checkpoints"].config(text=f"{result['checkpoints']} / 3")
        self.ui.event(f"{stamp(result['elapsed_s'])}   {result['status']}   •   {result['reason']}")
        self.ui.status.config(text="ATTEMPT ENDED    /    Stop or close Gazebo to run again", fg=color)
        self.ui.controls(active=True)

    def refresh(self):
        if self.request:
            if self.request.done():
                if self.request.exception() or not self.request.result().success:
                    self.ui.event("Gazebo rejected the playback command.")
                self.request = None
            elif time.monotonic() - self.request_time > 3:
                self.request.cancel()
                self.request = None
                self.ui.event("Playback request timed out. Use Gazebo playback controls.")
        if not self.stats:
            return
        paused = self.stats.paused
        ready = self.service.service_is_ready() and self.node.count_publishers("/race/decision") > 0
        self.ui.controls(True, ready and not self.request, paused)
        if ready:
            self.ui.status.config(text="PAUSED    /    Press Play to drive" if paused else
                                  "RUNNING    /    ITS Circuit    •    One timed lap",
                                  fg=GOLD if paused else MINT)
        if self.data:
            self.ui.display(self.data)
        if self.scan is not None:
            angle = math.radians(self.data["steering"]) if self.data else 0
            self.ui.draw_scan(self.scan, angle)
            self.scan = None

    def poll(self):
        if self.process:
            if not self.result:
                for _ in range(12):
                    rclpy.spin_once(self.node, timeout_sec=0)
                self.check_result()
            if self.process.poll() is not None:
                self.node.destroy_node()
                self.node = self.process = None
                if self.closing:
                    self.root.destroy()
                    return
                if not self.result:
                    self.ui.mode.config(text="STOPPED", fg=GOLD)
                    self.ui.reason.config(text="No scored result. See console.log for this attempt.")
                    self.ui.detail.config(text=f"Run   {self.folder.name}")
                    self.ui.metrics["target"].config(text="—")
                    self.ui.metrics["pace"].config(text="—")
                self.ui.status.config(text="SESSION CLOSED    /    Open Gazebo to run again", fg=DIM)
                self.ui.controls()
            elif self.stopping:
                if time.monotonic() - self.stop_time > 12:
                    os.killpg(self.process.pid, signal.SIGTERM)
            elif not self.result:
                self.refresh()
        self.root.after(80, self.poll)


def main():
    rclpy.init()
    root = tk.Tk()
    panel = RacePanel(root)
    try:
        root.mainloop()
    finally:
        panel.stop()
        if panel.node:
            panel.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
