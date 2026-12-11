"""Papan skor balapan: dengar /race/laps dari semua driver, cetak klasemen tiap ada lap selesai.

Pesan /race/laps (std_msgs/String): "nama,lap_ke,waktu_lap,waktu_total" (detik, waktu simulasi).
Urutan: yang sudah finis (urut waktu total tercepat, pakai waktu SIMULASI, bukan urutan pesan datang),
lalu lap terbanyak, lalu waktu total tercepat.
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


def standings(state, finished):
    """state: {nama: (lap, waktu_lap_terakhir, total)} -> list nama urut klasemen."""
    done = sorted(finished, key=lambda n: state[n][2])
    rest = sorted((n for n in state if n not in finished), key=lambda n: (-state[n][0], state[n][2]))
    return done + rest


class Scoreboard(Node):
    def __init__(self):
        super().__init__("scoreboard")
        self.laps_target = self.declare_parameter("laps", 0).value
        self.state = {}
        self.finished = []
        self.create_subscription(String, "/race/laps", self.on_lap, 10)

    def on_lap(self, msg):
        name, lap, lap_time, total = msg.data.split(",")
        self.state[name] = (int(lap), float(lap_time), float(total))
        if self.laps_target and int(lap) >= self.laps_target and name not in self.finished:
            self.finished.append(name)
            place = standings(self.state, self.finished).index(name) + 1
            self.get_logger().info(f"FINIS: {name}, sementara posisi {place} ({float(total):.1f} s)")
        lines = ["=== PAPAN SKOR ==="]
        for pos, n in enumerate(standings(self.state, self.finished), 1):
            lap, last, tot = self.state[n]
            flag = "  FINIS" if n in self.finished else ""
            lines.append(f"{pos}. {n:10s} lap {lap}  total {tot:6.1f} s  (lap terakhir {last:5.1f} s){flag}")
        self.get_logger().info("\n".join(lines))


def main():
    rclpy.init()
    node = Scoreboard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
