#!/usr/bin/env python3
"""Video of one small-table tidy scene (sim/test_small_desk.py) -> docs/sim-small-desk.mp4

  .venv/bin/python sim/show_small_desk.py [scene number] things 5 gap 10     (4x speed; about 2 min to make)
"""
import os
import random
import shutil
import subprocess
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_v3 as bot
import test_small_desk as T

pick = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 0
rng = random.Random(T.SEED)
for _ in range(pick + 1):
    things = T.scene(rng)
frames = os.path.join(bot.BUILD, "small-desk-frames")
shutil.rmtree(frames, ignore_errors=True)
os.makedirs(frames)
state = {"n": 0, "step": 0, "r": None}
cam = mujoco.MjvCamera()
cam.lookat[:] = (0.17, 0.0, 0.02)
cam.distance, cam.azimuth, cam.elevation = 1.05, 150, -38


def hook(model, data):
    state["step"] += 1
    if state["step"] % 80:                       # 0.16 s of robot time per frame, 25 frames/s = 4x speed
        return
    if state["r"] is None:
        state["r"] = mujoco.Renderer(model, 720, 960)
    state["r"].update_scene(data, cam)
    img = Image.fromarray(state["r"].render())
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 960, 56), fill=(20, 20, 24))
    draw.text((16, 14), getattr(hook, "caption", "") + "   (4x speed)", fill=(255, 255, 255), font_size=26)
    img.save(os.path.join(frames, f"{state['n']:05d}.png"))
    state["n"] += 1


T.HOOK = hook
r = T.one(things)
print([w or "ok" for w in r["jobs"]], "pushed", r["pushed"], "over", r["fell"])
out = os.path.join(bot.ROOT, "docs", "sim-small-desk.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", os.path.join(frames, "%05d.png"),
                "-pix_fmt", "yuv420p", out], check=True)
shutil.rmtree(frames)
print(out, f"{state['n'] / 25:.0f} s")
