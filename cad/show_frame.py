#!/usr/bin/env python3
"""Picture of the eight printed frame parts, laid out side by side with names and sizes.

  .venv/bin/python cad/show_frame.py      -> docs/frame-parts.png

Reads the .stl files that cad/frame.py wrote to cad/out/.
"""
import math
import os

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
PARTS = [("plate_low", "1 Lower plate: wheels, motors, battery, casters"),
         ("plate_top", "2 Top plate: head-turn servo on top, arm-turn servo under the ear"),
         ("arm_servo_strap", "3 Strap: holds the arm-turn servo up"),
         ("head_yoke", "4 Head yoke: turntable + two uprights + nod servo pocket"),
         ("head_cradle", "5 Phone cradle: MagSafe pad, shelf, nod horn disc"),
         ("shoulder_bracket", "6 Shoulder bracket: on the arm-turn horn"),
         ("upper_arm", "7 Upper arm: lift servo frame + elbow fork"),
         ("forearm", "8 Forearm: elbow servo frame + wrist servo seat")]
COLS, CELL = 4, 0.19
assets, bodies = "", ""
for i, (name, _) in enumerate(PARTS):
    x, y = (i % COLS) * CELL, -(i // COLS) * CELL
    assets += f'<mesh name="{name}" file="{os.path.join(OUT, "frame_" + name + ".stl")}" scale="0.001 0.001 0.001"/>\n'
    bodies += f'<body name="{name}" pos="{x} {y} 0"><geom type="mesh" mesh="{name}" rgba="0.93 0.55 0.15 1"/></body>\n'
xml = f"""<mujoco><asset>{assets}</asset><visual><global offwidth="2000" offheight="1200"/><headlight ambient="0.45 0.45 0.45" diffuse="0.7 0.7 0.7"/></visual>
<worldbody><light pos="0.3 -0.6 1.2" dir="0 0.4 -1"/><geom type="plane" size="3 3 0.1" pos="0 0 -0.085" rgba="0.82 0.84 0.87 1"/>{bodies}</worldbody></mujoco>"""
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
W, H = 2000, 1100
renderer = mujoco.Renderer(model, H, W)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [(COLS - 1) * CELL / 2 + 0.02, -CELL / 2 - 0.02, 0.0]
cam.distance, cam.azimuth, cam.elevation = 0.70, 62, -40
renderer.update_scene(data, camera=cam)
sheet = Image.new("RGB", (W, H + 150), (20, 20, 22))
sheet.paste(Image.fromarray(renderer.render()), (0, 0))
draw = ImageDraw.Draw(sheet)
az, el = math.radians(cam.azimuth), math.radians(cam.elevation)
forward = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
right = np.cross(forward, [0, 0, 1.0]); right /= np.linalg.norm(right)
up = np.cross(right, forward)
pos = np.array(cam.lookat) - cam.distance * forward
f = (H / 2) / math.tan(math.radians(model.vis.global_.fovy) / 2)
for i, (name, text) in enumerate(PARTS):
    q = data.geom(model.body(name).geomadr[0]).xpos - pos
    px, py = W / 2 + f * (q @ right) / (q @ forward), H / 2 - f * (q @ up) / (q @ forward)
    draw.text((px - 8, py - 12), str(i + 1), fill=(255, 255, 255), font_size=30, stroke_width=3, stroke_fill=(0, 0, 0))
    draw.text((30 + (i % 2) * W / 2, H + 10 + (i // 2) * 34), text, fill=(255, 255, 255), font_size=24)
out = os.path.join(os.path.dirname(HERE), "docs", "frame-parts.png")
sheet.save(out)
print(out)
