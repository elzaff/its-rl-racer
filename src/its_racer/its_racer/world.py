"""Generate the ITS course from the group's meter-spaced track edges."""
import math

RED = "0.80 0.10 0.06"
WHITE = "0.94 0.94 0.92"
ORANGE = "1 0.46 0.04"


def box(name, pose, size, color, solid=True):
    position = " ".join(f"{v:.5f}" for v in pose)
    dimensions = " ".join(f"{v:.5f}" for v in size)
    shape = (f"<pose>{position}</pose><geometry><box>"
             f"<size>{dimensions}</size></box></geometry>")
    collision = f'<collision name="{name}">{shape}</collision>' if solid else ""
    if color is None:
        return collision
    return collision + f"""
    <visual name="{name}_visual">{shape}
      <material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse></material>
    </visual>"""


def fixed(name, parts, contacts=False):
    sensor = ""
    if contacts:
        monitored = "".join(f"<collision>{part}</collision>" for part in parts)
        sensor = f"""<sensor name="hits" type="contact"><contact>
            {monitored}<topic>/race/contacts</topic>
            </contact></sensor>"""
    return f"""<model name="{name}"><static>true</static><link name="body">
        {"".join(parts.values())}{sensor}</link></model>"""


def walls(track, side):
    points = [(row[f"{side}_x_m"], row[f"{side}_y_m"]) for row in track[::2]]
    points[-1] = points[0]  # the last partial metre closes at the start
    # Merge only collinear pieces on straights. Keep every vertex of each bend.
    # The tolerance accommodates rounding in the metre-spaced input CSV.
    corners = [points[0]]
    for a, b, c in zip(points, points[1:], points[2:]):
        cross = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        if abs(cross) > 0.00001:
            corners.append(b)
    corners.append(points[-1])
    parts = {}
    for i, ((x, y), (u, v)) in enumerate(zip(corners, corners[1:])):
        name = f"segment_{i}"
        length = math.hypot(u - x, v - y)
        pose = ((x + u) / 2, (y + v) / 2, 0.8, 0, 0, math.atan2(v - y, u - x))
        parts[name] = box(name, pose, (length + 0.12, 0.2, 1.6), None)
    return fixed(f"wall_{side}", parts, contacts=True)


def wall_paint(name, color):
    # The original striped panels are batched by color for Gazebo and GPU LiDAR.
    return f"""<visual name="wall_{name}"><geometry><mesh>
      <uri>model://sirkuit_its/meshes/wall_{name}.obj</uri>
      </mesh></geometry><cast_shadows>false</cast_shadows>
      <material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse></material>
    </visual>"""


def ramp(track):
    """Full-width rise, level deck and descent on straight F."""
    center = track[566]
    x, y = center["x_m"], center["y_m"]
    height, run, deck, thickness = 0.30, 9.0, 4.0, 0.15
    angle = math.atan2(height, run)
    parts = {"deck": box("deck", (x, y, height - thickness / 2, 0, 0, 0),
                         (deck, 10, thickness), "0.1 0.38 0.8")}
    for side, name in ((-1, "up"), (1, "down")):
        offset = (deck + run) / 2 - thickness / 2 * math.sin(angle)
        z = height / 2 - thickness / 2 * math.cos(angle)
        parts[name] = box(name, (x + side * offset, y, z, 0, side * angle, 0),
                          (math.hypot(height, run), 10, thickness), ORANGE)
    return fixed("ramp", parts)


def build_world(track, boxes, pace=1.0):
    start = track[0]
    pieces = [walls(track, "left"), walls(track, "right"), ramp(track)]
    for i, item in enumerate(boxes, 1):
        pose = (item["x"], item["y"], 0.65, 0, 0, item["yaw"])
        pieces.append(fixed(f"box_{i}", {"cube": box("cube", pose, (1.3, 1.3, 1.3), ORANGE)},
                            contacts=True))
    stripe = (0, 0, 0.03, 0, 0, start["yaw_rad"])
    pieces.append(fixed("finish", {"stripe": box("stripe", stripe, (0.32, 9.8, 0.01), WHITE, False)}))
    return f"""<?xml version="1.0"?>
<sdf version="1.9"><world name="its">
  <physics name="race" type="ignored">
    <max_step_size>0.001</max_step_size><real_time_factor>{pace}</real_time_factor>
  </physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
    <render_engine>ogre2</render_engine>
  </plugin>
  <scene><ambient>0.65 0.65 0.65 1</ambient><background>0.6 0.78 0.95 1</background><grid>false</grid></scene>
  <light name="sun" type="directional">
    <direction>-0.4 0.2 -1</direction><diffuse>0.85 0.85 0.85 1</diffuse>
  </light>
  <model name="ground"><static>true</static><link name="base">
    {wall_paint("red", RED)}{wall_paint("white", WHITE)}
    <collision name="floor"><geometry><plane><normal>0 0 1</normal><size>1200 1200</size></plane></geometry></collision>
    <visual name="grass"><geometry><plane><normal>0 0 1</normal><size>1200 1200</size></plane></geometry>
      <material><ambient>0.23 0.4 0.19 1</ambient><diffuse>0.3 0.52 0.26 1</diffuse></material>
    </visual>
    <visual name="road"><geometry><mesh><uri>model://sirkuit_its/meshes/track.obj</uri></mesh></geometry>
      <material><ambient>0.2 0.22 0.24 1</ambient><diffuse>0.25 0.27 0.29 1</diffuse></material>
    </visual>
  </link></model>
  {"".join(pieces)}
  <include><uri>model://race_car</uri><pose>0 0 0.325 0 0 {start["yaw_rad"]}</pose></include>
</world></sdf>"""
