"""Offline checks for the controller and the generated ITS world."""
import math
import unittest
from types import SimpleNamespace
from xml.etree import ElementTree

from its_racer.circuit import crossed, load_track, place_boxes
from its_racer.driving import Decision, Steering, rule_speed
from its_racer.settings import BOX_SLOTS, FIELDS, PACE_OPTIONS, validate
from its_racer.world import build_world

DEFAULTS = {name: default for name, (_, default) in FIELDS.items()}


def corridor(offset=0.0, stop=False, box=None):
    """Model two parallel walls, optionally with a front obstruction."""
    scan = SimpleNamespace(range_min=0.08, range_max=16.0, angle_min=-math.pi,
                           angle_increment=2*math.pi/719, ranges=[])
    for i in range(720):
        angle = scan.angle_min + i * scan.angle_increment
        x, y = math.cos(angle), math.sin(angle)
        wall = offset + (4 if y > 0 else -4)
        distance = wall / y if y else math.inf
        if x > 0 and stop:
            distance = min(distance, 1.6/x)
        if x > 0 and box is not None and abs(7*y/x - box) < 0.65:
            distance = min(distance, 7/x)
        scan.ranges.append(distance if distance <= 16 else math.inf)
    return scan


class ControllerTests(unittest.TestCase):
    def test_bend_entry_hold_and_exit(self):
        driver = Steering(10)
        modes = [driver.decide(corridor(offset)).mode for offset in (0, .3, .2, .1, .2)]
        self.assertEqual(modes, ["center", "corner", "corner", "center", "center"])

    def test_pass_toward_larger_gap(self):
        for offset, mode in ((-.55, "pass left"), (.55, "pass right")):
            with self.subTest(offset=offset):
                decision = Steering(10).decide(corridor(box=offset))
                self.assertEqual(decision.mode, mode)
                self.assertEqual(rule_speed(decision, DEFAULTS), 2.5)

    def test_blocked_or_unusable_scan(self):
        invalid = corridor()
        invalid.ranges = [math.inf] * 720
        for scan in (corridor(stop=True), invalid):
            self.assertEqual(rule_speed(Steering(10).decide(scan), DEFAULTS), 0)

    def test_lowest_speed_cap_wins(self):
        turn = Decision("corner", bend=True, center=-1)
        self.assertEqual(rule_speed(turn, {**DEFAULTS, "max_speed": 2}), 2)
        passing = Decision("pass right", bend=True, center=-1)
        self.assertEqual(rule_speed(passing, DEFAULTS), 2.5)


class CourseTests(unittest.TestCase):
    def test_settings(self):
        validate(DEFAULTS)
        for key, value in (("boxes", -1), ("boxes", 12), ("detection", 17),
                           ("max_speed", math.nan), ("pass_speed", 0),
                           ("corner_speed", -2), ("pace", 3)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate({**DEFAULTS, key: value})

    def test_repeatable_layout_and_clearance(self):
        track = load_track()
        for count in range(len(BOX_SLOTS) + 1):
            layout = place_boxes(track, BOX_SLOTS, count, 31)
            self.assertEqual(layout, place_boxes(track, BOX_SLOTS, count, 31))
            slots = [box["slot"] for box in layout]
            self.assertEqual(len(set(slots)), count)
            for slot in slots:
                self.assertGreater(abs(slot - 566), 25)
                gap = (track[slot]["width_m"] - 1.3)/2 - 0.55 - 0.10
                self.assertGreaterEqual(gap, 2.1)
            self.assertTrue(all(b - a >= 25 for a, b in zip(slots, slots[1:])))
        sample = place_boxes(track, BOX_SLOTS, 5, 42)
        self.assertEqual([box["slot"] for box in sample], [60, 89, 364, 918, 983])

    def test_fixed_physics_step_and_sensors(self):
        track = load_track()
        boxes = place_boxes(track, BOX_SLOTS, 5, 42)
        for pace in PACE_OPTIONS:
            root = ElementTree.fromstring(build_world(track, boxes, pace))
            self.assertEqual(float(root.findtext(".//max_step_size")), 0.001)
            self.assertEqual(float(root.findtext(".//real_time_factor")), pace)
            self.assertIsNotNone(root.find(".//model[@name='ramp']"))
            self.assertEqual(len(root.findall(".//sensor[@type='contact']")), 7)

    def test_directional_gate(self):
        gate = dict(x_m=0, y_m=0, yaw_rad=0, width_m=7)
        self.assertTrue(crossed((-1, 0), (1, 0), gate))
        self.assertFalse(crossed((1, 0), (-1, 0), gate))
        self.assertFalse(crossed((0, 0), (1, 0), gate))
        self.assertFalse(crossed((-1, 5), (1, 5), gate))


if __name__ == "__main__":
    unittest.main()
