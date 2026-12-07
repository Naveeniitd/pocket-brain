#!/usr/bin/env python3
"""The whole robot as a 3D model at real sizes (mm), every part coloured by where it is bought.

  .venv/bin/python cad/show_assembly.py          -> docs/robot-3d.png (three views), docs/robot-bench.png
                                                   (the three carts laid on the desk), cad/out/robot_assembly.step
  .venv/bin/mjpython cad/show_assembly.py live   -> a window: drag to turn the model, scroll to zoom

Printed frame parts and servo, phone, battery, board, motor places come from cad/frame_parts.py (the same
description the printed files and the simulator use). Added here, as plain shapes: wheels, casters, the three
edge sensors, the I2C switch board, the 5 V converter, the capacitor, and the hand.
NOT designed yet, so only stand-ins: the hand (two small servos + fingers), where the three edge sensors,
the switch board and the capacitor sit. Several bought-part sizes are still guesses (see frame_parts.py).
"""
import math
import os
import sys

import mujoco
import numpy as np
from build123d import Box, Compound, Cylinder, Location, Pos, Rot, export_step, export_stl
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sim"))
import frame_parts as fp
import robot_v3 as bot

OUT = os.path.join(HERE, "out", "asm")
os.makedirs(OUT, exist_ok=True)
TURN = {"x": Rot(0, 90, 0), "y": Rot(90, 0, 0), "z": Rot(0, 0, 0)}
GROUPS = {"evelta": ("Evelta cart: 5 big + 3 small servos", "0.15 0.45 0.95 1"),
          "robocraze": ("Robocraze cart: board, wheels, casters, converter, switch board", "0.10 0.70 0.35 1"),
          "robu": ("Robu cart: 2 wheel motors, 3 edge sensors", "0.95 0.35 0.15 1"),
          "later": ("Bought later: battery, standoffs", "0.75 0.60 0.10 1"),
          "phone": ("Your iPhone 16 Pro", "0.08 0.08 0.10 1"),
          "printed": ("Printed frame (ordered after measuring the parts)", "0.85 0.85 0.88 0.38"),
          "todo": ("Hand: not designed yet (stand-in shape)", "0.60 0.30 0.75 0.45")}


def solid(kind, centre, size):
    if kind == "box":
        return Pos(*centre) * Box(*size)
    radius, length, axis = size
    return Pos(*centre) * TURN[axis] * Cylinder(radius, length)


def build(solids):
    shape = None
    for op, kind, centre, size, _ in solids:
        piece = solid(kind, centre, size)
        shape = piece if shape is None else (shape + piece if op == "add" else shape - piece)
    return shape


def body_places():
    """Where each moving body is (arm held out in front, phone looking a little down), from the simulator."""
    bot.set_parts("prototype")
    model, data = bot.build(arm=bot.arm_angles(0.14, -0.09, 0.06), nod=math.radians(20))
    mujoco.mj_forward(model, data)
    base = data.body("base")
    places = {}
    for name in ("base", "head_pan", "head_nod", "arm_pan", "upper", "fore", "hand", "finger_l", "finger_r"):
        b = data.body(name)
        quat = b.xquat
        angle = 2 * math.acos(max(-1.0, min(1.0, quat[0])))
        axis = quat[1:] / max(math.sin(angle / 2), 1e-9) if angle > 1e-6 else (0, 0, 1)
        places[name] = Location(tuple((b.xpos - [base.xpos[0], base.xpos[1], 0]) * 1000), tuple(axis), math.degrees(angle))
    return places


def pieces():
    """[(name, group, body, solids)] for everything on the robot."""
    P = []
    for name, spec in fp.parts().items():
        P.append((name, "printed", spec["body"], spec["solids"]))
    for name, spec in fp.bought().items():
        group = ("evelta" if name.startswith("servo") else "phone" if name == "phone" else "robu" if name.startswith("motor")
                 else "robocraze" if name == "board" else "later")
        P.append((name, group, spec["body"], spec["solids"]))
    add = lambda *a: P.append(a)
    for side, tag in ((1, "l"), (-1, "r")):
        add(f"wheel_{tag}", "robocraze", "base", [("add", "cyl", (fp.WHEEL_X, side * fp.WHEEL_Y, fp.WHEEL_D / 2), (fp.WHEEL_D / 2, fp.WHEEL_W, "y"), "")])
    low_under = fp.LOW_TOP - fp.PLATE_T
    for i, (x, y) in enumerate(fp.CASTERS):
        add(f"caster_{i}", "robocraze", "base", [("add", "cyl", (x, y, low_under / 2 + 3), (8.0, low_under - 6, "z"), ""),
                                                  ("add", "cyl", (x, y, 5.0), (5.0, 10.0, "z"), "")])
    add("converter_5v", "robocraze", "base", [("add", "box", (45, -30, fp.LOW_TOP + 4), (30, 17, 8), "")])
    add("switch_board", "robocraze", "base", [("add", "box", (-38, -8, fp.TOP_UNDER - 5), (21, 18, 3), "")])            # place and size: stand-in
    add("capacitor", "robocraze", "base", [("add", "cyl", (-27, 34, fp.TOP_UNDER - 9), (5.0, 20.0, "x"), "")])           # place: stand-in
    for i, (x, y) in enumerate(((57, 24), (57, -24), (-56, 16))):                                                      # places: stand-ins
        add(f"edge_sensor_{i}", "robu", "base", [("add", "box", (x, y, low_under - 1.6), (11, 25, 3.2), "")])
    # hand: stand-in. Two SCS0009 (gripper turn, gripper) side by side, a block round them, two fingers
    add("hand_block", "todo", "hand", [("add", "box", (12, 0, 0), (26, 48, 16), "")])
    add("servo_gripturn", "evelta", "hand", [("add", "box", (12, 8, 2), (fp.C_L, fp.C_W, fp.C_T), "")])
    add("servo_gripper", "evelta", "hand", [("add", "box", (12, -8, 2), (fp.C_L, fp.C_W, fp.C_T), "")])
    add("finger_l", "todo", "finger_l", [("add", "box", (18, 3, 0), (32, 6, 14), "")])
    add("finger_r", "todo", "finger_r", [("add", "box", (18, -3, 0), (32, 6, 14), "")])
    return P


def make():
    places = body_places()
    made, lo, hi = [], np.full(3, 1e9), np.full(3, -1e9)
    for name, group, body, solids in pieces():
        shape = build(solids).moved(places[body])
        shape.label = f"{group}_{name}"
        path = os.path.join(OUT, name + ".stl")
        export_stl(shape, path)
        box = shape.bounding_box()
        if group != "phone" or True:
            lo, hi = np.minimum(lo, [box.min.X, box.min.Y, box.min.Z]), np.maximum(hi, [box.max.X, box.max.Y, box.max.Z])
        made.append((name, group, path, shape, ((box.min.X + box.max.X) / 2, (box.min.Y + box.max.Y) / 2, (box.min.Z + box.max.Z) / 2)))
    export_step(Compound(children=[m[3] for m in made], label="robot"), os.path.join(HERE, "out", "robot_assembly.step"))
    return made, lo, hi


def scene(made):
    assets = "".join(f'<mesh name="{n}" file="{p}" scale="0.001 0.001 0.001"/>' for n, _, p, _, _ in made)
    order = sorted(made, key=lambda m: GROUPS[m[1]][1].endswith(" 1") is False)          # see-through parts last
    geoms = "".join(f'<geom name="{n}" type="mesh" mesh="{n}" rgba="{GROUPS[g][1]}" contype="0" conaffinity="0"/>' for n, g, _, _, _ in order)
    return f"""<mujoco><asset>{assets}
      <texture name="grid" type="2d" builtin="checker" rgb1="0.80 0.72 0.60" rgb2="0.76 0.68 0.56" width="256" height="256"/>
      <material name="desk" texture="grid" texrepeat="12 12"/></asset>
      <visual><global offwidth="1400" offheight="1200"/><headlight ambient="0.5 0.5 0.5" diffuse="0.6 0.6 0.6"/><quality shadowsize="4096"/></visual>
      <worldbody><light pos="0.3 -0.5 1.0" dir="-0.2 0.4 -1"/><geom type="plane" size="1 1 0.1" material="desk"/>{geoms}</worldbody></mujoco>"""


def project(cam, fovy, W, H, p):
    az, el = math.radians(cam.azimuth), math.radians(cam.elevation)
    forward = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
    right = np.cross(forward, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    q = np.asarray(p) - (np.array(cam.lookat) - cam.distance * forward)
    f = (H / 2) / math.tan(math.radians(fovy) / 2)
    return W / 2 + f * (q @ right) / (q @ forward), H / 2 - f * (q @ up) / (q @ forward)


CALL = [("servo_headturn", "1"), ("servo_nod", "2"), ("servo_armturn", "3"), ("servo_lift", "4"), ("servo_elbow", "5"), ("servo_wrist", "6"),
        ("servo_gripturn", "7"), ("servo_gripper", "8"), ("board", "9"), ("motor_r", "10"), ("wheel_r", "11"), ("caster_1", "12"),
        ("edge_sensor_1", "13"), ("converter_5v", "14"), ("battery", "15"), ("phone", "16")]
NAMES = ["1 head turn servo", "2 head nod servo", "3 arm turn servo", "4 arm lift servo", "5 elbow servo", "6 wrist servo (small)",
         "7 gripper turn servo (small)", "8 gripper servo (small)", "9 driver board (ESP32)", "10 wheel motor", "11 wheel 43 mm",
         "12 ball caster", "13 edge sensor (looks down)", "14 5 V converter", "15 battery", "16 iPhone"]


def pictures(made, lo, hi):
    model = mujoco.MjModel.from_xml_string(scene(made))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    W, H = 1000, 1000
    renderer = mujoco.Renderer(model, H, W)
    centres = {n: np.array(c) / 1000 for n, _, _, _, c in made}
    sheet = Image.new("RGB", (W * 3, H + 330), (22, 22, 26))
    draw = ImageDraw.Draw(sheet)
    for i, (title, az, el, dist) in enumerate((("front right", 140, -22, 0.62), ("back left", -50, -22, 0.62), ("from above", 90, -89, 0.62))):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.02, -0.02, 0.11]
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        renderer.update_scene(data, camera=cam)
        sheet.paste(Image.fromarray(renderer.render()), (W * i, 0))
        draw.text((W * i + 20, 14), title, fill=(255, 255, 255), font_size=30, stroke_width=3, stroke_fill=(0, 0, 0))
        for name, number in CALL:
            px, py = project(cam, model.vis.global_.fovy, W, H, centres[name])
            if 0 < px < W and 0 < py < H:
                draw.text((W * i + px - 10, py - 13), number, fill=(255, 255, 255), font_size=26, stroke_width=4, stroke_fill=(0, 0, 0))
    size = hi - lo
    y0 = H + 14
    draw.text((20, y0), f"Whole robot, arm held out, phone upright: {size[0]:.0f} mm long x {size[1]:.0f} mm wide x {hi[2]:.0f} mm tall", fill=(255, 255, 255), font_size=30)
    for k, (key, (text, rgba)) in enumerate(GROUPS.items()):
        r, g, b = (int(255 * float(v)) for v in rgba.split()[:3])
        yy = y0 + 52 + 38 * k
        draw.rectangle((20, yy + 4, 52, yy + 30), fill=(r, g, b), outline=(255, 255, 255))
        draw.text((64, yy), text, fill=(255, 255, 255), font_size=26)
    for k, text in enumerate(NAMES):
        draw.text((1150 + (k // 6) * 600, y0 + 52 + 38 * (k % 6)), text, fill=(255, 255, 255), font_size=26)
    out = os.path.join(ROOT, "docs", "robot-3d.png")
    sheet.save(out)
    return out


def bench():
    """The three carts laid out on the desk as they arrive: no frame yet."""
    S = lambda mm: mm / 2000                                                 # full size in mm -> MuJoCo half size in m
    col = {k: v[1] for k, v in GROUPS.items()}
    items, labels = "", []

    def put(name, x, y, size, group, kind="box", label=None):
        nonlocal items
        if kind == "box":
            items += f'<geom name="{name}" type="box" pos="{x} {y} {size[2] / 2000}" size="{S(size[0])} {S(size[1])} {S(size[2])}" rgba="{col[group]}"/>'
        else:                                                               # wheel lying flat
            items += f'<geom name="{name}" type="cylinder" pos="{x} {y} {size[1] / 2000}" size="{size[0] / 2000} {S(size[1])}" rgba="{col[group]}"/>'
        if label:
            labels.append((name, label))
    put("board", 0.0, 0.0, (65, 65, 13), "robocraze", label="driver board 65 x 65")
    for i in range(5):
        put(f"big{i}", -0.16 + 0.062 * i, 0.11, (45.4, 24.8, 32.1), "evelta", label="5 big servos 45 x 25 x 32" if i == 2 else None)
    for i in range(3):
        put(f"small{i}", 0.17 + 0.035 * i, 0.11, (23.2, 12.1, 25.3), "evelta", label="3 small servos 23 x 12 x 25" if i == 1 else None)
    for i, y in enumerate((-0.10, -0.15)):
        put(f"motor{i}", -0.17, y, (34, 12, 10), "robu", label="2 motors" if i == 0 else None)
        put(f"wheel{i}", -0.085, y, (43, 19), "robocraze", kind="cyl", label="2 wheels 43" if i == 0 else None)
        put(f"caster{i}", -0.01, y, (16, 14), "robocraze", kind="cyl", label="2 casters" if i == 0 else None)
    for i in range(3):
        put(f"sensor{i}", 0.06 + 0.03 * i, -0.10, (11, 25, 3.2), "robu", label="3 edge sensors" if i == 1 else None)
    put("switch", 0.07, -0.16, (21, 18, 3), "robocraze", label="switch board")
    put("converter", 0.14, -0.16, (30, 17, 8), "robocraze", label="5 V converter")
    put("adapter", 0.22, -0.02, (95, 45, 30), "robocraze", label="12 V adapter")
    xml = f"""<mujoco><asset><texture name="grid" type="2d" builtin="checker" rgb1="0.80 0.72 0.60" rgb2="0.76 0.68 0.56" width="256" height="256"/>
      <material name="desk" texture="grid" texrepeat="12 12"/></asset>
      <visual><global offwidth="1600" offheight="1000"/><headlight ambient="0.5 0.5 0.5" diffuse="0.6 0.6 0.6"/></visual>
      <worldbody><light pos="0.2 -0.4 1.0" dir="-0.1 0.3 -1"/><geom type="plane" size="1 1 0.1" material="desk"/>{items}</worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    W, H = 1600, 1000
    renderer = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.04, -0.02, 0.0]
    cam.distance, cam.azimuth, cam.elevation = 0.62, 90, -52
    renderer.update_scene(data, camera=cam)
    sheet = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(sheet)
    for name, text in labels:
        px, py = project(cam, model.vis.global_.fovy, W, H, data.geom(name).xpos + [0, 0, 0.02])
        draw.text((px - 6 * len(text), py - 44), text, fill=(255, 255, 255), font_size=24, stroke_width=4, stroke_fill=(0, 0, 0))
    draw.text((20, 14), "What the three carts give you on the desk (no frame, no battery yet); sizes in mm", fill=(255, 255, 255), font_size=30, stroke_width=4, stroke_fill=(0, 0, 0))
    out = os.path.join(ROOT, "docs", "robot-bench.png")
    sheet.save(out)
    return out


if __name__ == "__main__":
    made, lo, hi = make()
    if "live" in sys.argv[1:]:
        import mujoco.viewer
        model = mujoco.MjModel.from_xml_string(scene(made))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as v:
            v.cam.lookat[:] = [0.02, -0.02, 0.11]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.6, 140, -22
            import time
            while v.is_running():
                v.sync()
                time.sleep(0.03)
    else:
        size = hi - lo
        print(f"{len(made)} pieces; whole robot {size[0]:.0f} x {size[1]:.0f} x {hi[2]:.0f} mm (long, wide, tall)")
        print(pictures(made, lo, hi))
        print(bench())
        print(os.path.join(HERE, "out", "robot_assembly.step"))
