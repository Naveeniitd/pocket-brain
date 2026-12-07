#!/usr/bin/env python3
"""One picture per everyday case of the simulated robot (bought parts, CAD frame) -> docs/sim-cases.png

  .venv/bin/python sim/show_cases.py        (about 1 min)
"""
import math
import os
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import objects
import robot_v3 as bot

bot.set_parts("prototype")
SHOTS = []


def snap(model, data, caption, dist=0.55, az=125, el=-18):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = data.body("base").xpos + np.array([0.04, -0.02, 0.07])
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    r = mujoco.Renderer(model, 360, 480)
    r.update_scene(data, cam)
    SHOTS.append((caption, r.render().copy()))
    r.close()


m, d = bot.build()
bot.step(m, d, 0.5)
snap(m, d, "1 at rest: arm parked beside the head")
snap(m, d, "2 from below-front: wheels, 2 casters on ears, rear skid", dist=0.45, az=200, el=-4)

m, d = bot.build([{"name": "block", "colour": "red", "x": 0.14, "y": -0.07}], nod=math.radians(50))
bot.step(m, d, 0.4)
bx, by = bot.to_base_frame(d, 0.14, -0.07)
bot.move_arm(m, d, bot.arm_angles(bx, by, 0.06), 1.2)
bot.open_wide(m, d)
snap(m, d, "3 above a block, fingers open 60 mm, head looks down")
bot.move_arm(m, d, bot.arm_angles(bx, by, 0.014), 0.8)
bot.grip(m, d, 0.0, 1.0)
bot.move_arm(m, d, bot.arm_angles(bx, by, 0.06), 0.8)
snap(m, d, "4 block gripped and lifted")

for n, kind in ((5, "pen"), (6, "small bottle")):
    spec = objects.thing(kind, 0.14, -0.07, 0.7)
    m, d = bot.build([spec, objects.thing("mug", 0.30, 0.10), objects.thing("eraser", 0.24, -0.20, 0.3)], nod=math.radians(50))
    bot.step(m, d, 0.4)
    ok, why = objects.pick_thing(m, d, spec)
    bot.move_arm(m, d, bot.arm_angles(0.11, -0.07, 0.10), 0.9)
    bot.wheels(d, 5, 5)
    bot.step(m, d, 0.8)
    snap(m, d, f"{n} carrying the {kind} while driving" + ("" if ok else f" (FAILED: {why})"))

m, d = bot.build(payload=0.045, arm=np.array(bot.arm_angles(0.02, -0.24, 0.06), float), nod=math.radians(50))
bot.step(m, d, 1.0)
snap(m, d, f"7 farthest right with 45 g: lean {bot.base_tilt_deg(d):.1f} deg", az=180)

m, d = bot.build(nod=bot.NOD_BACK, pan=3.1)
bot.step(m, d, 0.5)
snap(m, d, "8 head turned round: FRONT camera looks at the desk")

w, h, pad, cols = 480, 360, 22, 4
rows = (len(SHOTS) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w, rows * (h + pad)), "white")
draw = ImageDraw.Draw(sheet)
for i, (caption, pic) in enumerate(SHOTS):
    x, y = (i % cols) * w, (i // cols) * (h + pad)
    sheet.paste(Image.fromarray(pic), (x, y + pad))
    draw.text((x + 6, y + 5), caption, fill="black")
out = os.path.join(bot.ROOT, "docs", "sim-cases.png")
sheet.save(out)
print(out)
