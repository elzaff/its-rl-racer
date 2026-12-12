"""Synthetic ROS messages exercise the monitor without starting Gazebo."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import LaserScan

from its_racer.circuit import load_track
from its_racer.race import Race


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.race = SimpleNamespace(
            gates=[275, 550, 825, 0], gate=0, start=1.0, pose=None, result=None,
            end=Mock(), get_logger=Mock(), track=load_track(), commands=Mock(),
            mode="", speed=0.0, yaw=0.0, scan=LaserScan(), rows=Mock(), settings={}, now=lambda: 5,
            show_decision=Mock(), driver=SimpleNamespace(side=0))

    def position(self, index, second):
        point = self.race.track[index]
        msg = PoseStamped()
        msg.header.stamp.sec = second
        msg.pose.position.x = point["x_m"]
        msg.pose.position.y = point["y_m"]
        msg.pose.orientation.w = 1.0
        Race.on_pose(self.race, msg)

    def test_finish_requires_all_checkpoints(self):
        self.position(-3, 4)
        self.position(1, 5)
        self.assertEqual(self.race.gate, 0)
        self.race.end.assert_not_called()
        for i, slot in enumerate(self.race.gates):
            self.race.pose = None
            self.position(slot-1 if slot else -3, 6+2*i)
            self.position(slot+1, 7+2*i)
            self.assertEqual(self.race.gate, i+1)
        self.race.end.assert_called_once_with("FINISHED", "one clean lap", 13)

    def test_stale_scan_and_timeout(self):
        self.position(1, 5)
        Race.drive(self.race)
        self.assertEqual(self.race.commands.publish.call_args.args[0].linear.x, 0)
        self.assertEqual(self.race.mode, "stale sensor data")
        self.race.now = lambda: 601
        Race.drive(self.race)
        self.race.end.assert_called_once_with("DID NOT FINISH", "timeout", 601)

    def test_only_car_contacts_end_race(self):
        def hit(a, b):
            pair = SimpleNamespace(collision1=SimpleNamespace(name=a),
                                   collision2=SimpleNamespace(name=b))
            return SimpleNamespace(contacts=[pair], header=SimpleNamespace(
                stamp=SimpleNamespace(sec=3, nanosec=0)))
        wall = "wall_left::body::segment_25"
        box = "box_1::body::cube"
        car = "race_car::front_left_wheel::collision"
        Race.on_contact(self.race, hit(box, wall))
        self.race.end.assert_not_called()
        for names, reason in (([car, wall], "hit wall"), ([box, car], "hit box")):
            self.race.end.reset_mock()
            Race.on_contact(self.race, hit(*names))
            self.race.end.assert_called_once_with("DID NOT FINISH", reason, 3.0, names)


if __name__ == "__main__":
    unittest.main()
