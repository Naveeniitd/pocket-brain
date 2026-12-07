#!/usr/bin/env python3
"""Video: the robot tidies everyday things (pen, eraser, glue stick, small
bottle) into a row, with gravity, real weights and balance; then it tries a
bottle that is too heavy (200 g): the caption says what happened.

  .venv/bin/python sim/show_objects.py     -> build/sim/show-objects.mp4 (copy: docs/sim-objects.mp4)

Left: outside view. Right: what the phone's back camera sees. Positions are
true values (no vision model in this video) and the robot drives straight
(no path planning here: things are laid out so that nothing is in its way); the mug and the big water bottle
are too wide for the gripper and are left alone. Played at 1.5 x speed.
"""
import math
import os
import shutil
import subprocess
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import objects
import robot_v3 as bot

bot.set_parts("prototype")
things = [objects.thing("pen", 0.34, 0.10, 0.5), objects.thing("eraser", 0.30, -0.10, 1.2),
          objects.thing("glue stick", 0.44, -0.02), objects.thing("small bottle", 0.46, 0.14),
          objects.thing("mug", 0.56, 0.16), objects.thing("water bottle", 0.60, -0.10),
          dict(objects.thing("small bottle", 0.24, 0.22, name="heavy_bottle"), mass=0.200, rgba="0.9 0.4 0.1 0.9")]
ROW = [(0.02, -0.42), (0.14, -0.42), (0.24, -0.42), (0.34, -0.42)]             # where the tidy row goes (10 cm or more apart)
model, data = bot.build(things, nod=math.radians(45))
outside, small = mujoco.Renderer(model, 720, 960), mujoco.Renderer(model, 720, 540)
if bot.ROOM:                                # ROBOT_SCENE=room: same run, drawn in the photographed room
    import render_real
    real = render_real.Real(model)
cam = mujoco.MjvCamera()
mujoco.mjv_defaultFreeCamera(model, cam)
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance, cam.azimuth, cam.elevation = 1.0, 150, -30
frames = os.path.join(bot.BUILD, f"show-objects{'-room' if bot.ROOM else ''}-frames")
shutil.rmtree(frames, ignore_errors=True)
os.makedirs(frames)
state = {"step": 0, "frame": 0, "caption": "", "look": np.array([0.25, -0.1, 0.05]), "lean": 0.0}


def record(m, d):
    state["step"] += 1
    state["lean"] = max(state["lean"], bot.base_tilt_deg(d))
    if state["step"] % 30:
        return
    state["look"] += 0.08 * (np.array([*d.body("base").xpos[:2], 0.05]) + [0.12, -0.08, 0] - state["look"])
    cam.lookat[:] = state["look"]
    sheet = Image.new("RGB", (1500, 780), (20, 20, 22))
    if bot.ROOM:
        sheet.paste(Image.fromarray(real.picture(d, cam, 960, 720)), (0, 60))
        sheet.paste(Image.fromarray(real.picture(d, "phone", 540, 720)), (960, 60))
    else:
        outside.update_scene(d, camera=cam)
        small.update_scene(d, camera="phone")
        sheet.paste(Image.fromarray(outside.render()), (0, 60))
        sheet.paste(Image.fromarray(small.render()), (960, 60))
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 14), state["caption"], fill=(255, 255, 255), font_size=28)
    draw.text((980, 70), "phone's back camera", fill=(255, 255, 255), font_size=20)
    draw.text((16, 742), f"base lean now {bot.base_tilt_deg(d):4.1f} deg", fill=(255, 215, 70), font_size=22)
    sheet.save(os.path.join(frames, f"{state['frame']:05d}.png"))
    state["frame"] += 1


def say(text):
    state["caption"] = text
    print(text, flush=True)


bot.STEP_HOOK = record
say("Things on the desk: pen 10 g, eraser 18 g, glue stick 35 g, small bottle 45 g (mug and big bottle: too wide)")
bot.step(model, data, 2.0)
for spec, goal in zip(things[:4], ROW):
    grams = spec["mass"] * 1000
    say(f"{spec['kind']} ({grams:.0f} g): drive to it and pick it up")
    at = data.body(spec["name"]).xpos.copy()
    bot.go_near(model, data, at[0], at[1])
    bot.head(model, data, pan=bot.head_pan_towards(data, at[0], at[1]), nod=math.radians(55), seconds=0.4, settle=0.1)
    ok, why = objects.pick_thing(model, data, spec)
    if not ok:
        say(f"{spec['kind']}: not picked ({why})")
        continue
    objects.carry_pose(model, data, spec)
    say(f"{spec['kind']} ({grams:.0f} g): carry it to the row and put it down")
    bot.head(model, data, pan=0.0, nod=math.radians(45), seconds=0.3, settle=0.0)
    bot.go_near(model, data, goal[0], goal[1])
    objects.put_down(model, data, spec, goal[0], goal[1])
    bot.park(model, data)                   # lift the hand first, then fold (a direct swing can hit what was just put down)
    off = math.hypot(data.body(spec["name"]).xpos[0] - goal[0], data.body(spec["name"]).xpos[1] - goal[1])
    print(f"   put down {off * 1000:.0f} mm from its place; most lean so far {state['lean']:.1f} deg", flush=True)
heavy = things[-1]
weight = model.body_subtreemass[model.body("base").id] * 1000
say(f"Now a bottle that is too heavy: 200 g (the whole robot weighs {weight:.0f} g)")
at = data.body(heavy["name"]).xpos.copy()
z0 = at[2]
bot.go_near(model, data, at[0], at[1])
state["lean"] = 0.0
ok, why = objects.pick_thing(model, data, heavy)
if ok:
    objects.carry_pose(model, data, heavy)
    say("200 g held in front: turning and driving with it")
    bot.go_near(model, data, -0.15, 0.35)
bot.step(model, data, 1.0)
still = data.body(heavy["name"]).xpos[2] - z0 > 0.02
say(f"200 g: {'kept' if still else 'slipped out of the gripper'} (most lean {state['lean']:.1f} deg). Tests: reliable up to 45 g")
bot.step(model, data, 3.0)
bot.STEP_HOOK = None
out = os.path.join(bot.BUILD, f"show-objects{'-room' if bot.ROOM else ''}.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", os.path.join(frames, "%05d.png"),
                "-pix_fmt", "yuv420p", "-vf", "scale=1500:780", out], check=True)
shutil.copy(out, os.path.join(bot.ROOT, "docs", f"sim-objects{'-room' if bot.ROOM else ''}.mp4"))
print("video:", out, f"{state['frame'] / 25:.0f} s")
