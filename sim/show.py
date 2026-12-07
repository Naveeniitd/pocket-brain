#!/usr/bin/env python3
"""Pictures and a video of the simulated robot: an outside view of the desk,
arm and phone next to what the phone's camera sees.

  .venv/bin/python sim/show.py [seed]

The phone sits on the rotate-and-tilt head (two servos on a mast, see
sim.set_head); the head turns to look at what the model pointed at. One task is
played: the vision model (on this Mac) points at a block in the phone's
picture, the outline method turns the point into a position, the arm picks
the block and puts it on the pad. Output in build/sim/: show.mp4, show-start.png
"""
import os
import random
import re
import subprocess
import sys

import mujoco
import numpy as np
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desk_sim as sim
import grasp_point
import test_side_view

sim.set_head()                      # rotate-and-tilt phone head, mast left of the arm and behind it
rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
items = sim.random_task(rng)
pad, block, other = items
model, data = sim.build(items)
for _ in range(100):
    mujoco.mj_step(model, data)
camera = sim.Camera(model)
sim.aim_head(model, data, *sim.head_angles_for(model, data, [0.22, 0.0, 0.0]))    # look at the work area
outside = mujoco.Renderer(model, 720, 960)
frames_dir = os.path.join(sim.BUILD, "show-frames")
os.makedirs(frames_dir, exist_ok=True)
for f in os.listdir(frames_dir):
    os.remove(os.path.join(frames_dir, f))
state = {"step": 0, "frame": 0, "caption": "", "mark": None}


def picture():
    outside.update_scene(data, camera="overview")
    left = Image.fromarray(outside.render())
    phone = Image.fromarray(camera.colour(data))
    if state["mark"]:
        u, v = state["mark"]
        ImageDraw.Draw(phone).ellipse([u - 14, v - 14, u + 14, v + 14], outline=(0, 255, 255), width=5)
    phone = phone.resize((540, 720))
    sheet = Image.new("RGB", (1500, 776), (20, 20, 20))
    sheet.paste(left, (0, 56))
    sheet.paste(phone, (960, 56))
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 18), "Outside view: arm and the phone on its rotate-and-tilt head", fill=(255, 255, 255), font_size=24)
    draw.text((976, 18), "What the phone's camera sees", fill=(255, 255, 255), font_size=24)
    draw.text((16, 740), state["caption"], fill=(255, 220, 90), font_size=24)
    return sheet


def record(model, data):
    state["step"] += 1
    if state["step"] % 20 == 0:                      # 25 pictures per simulated second
        picture().save(os.path.join(frames_dir, f"{state['frame']:05d}.png"))
        state["frame"] += 1


def hold(seconds):
    for _ in range(int(seconds * 25)):
        picture().save(os.path.join(frames_dir, f"{state['frame']:05d}.png"))
        state["frame"] += 1


vlm, processor = load("models/mac/LFM3-VL-2B-MLX-4bit")


def point_at(words):
    path = os.path.join(sim.BUILD, "show-phone.png")
    Image.fromarray(camera.colour(data)).save(path)
    prompt = apply_chat_template(
        processor, vlm.config,
        f'Point to {words}. Answer with JSON only: [{{"point_2d": [x, y], "label": "name"}}], '
        'with x and y from 0 to 1000. If it is not in the image, answer [].', num_images=1, enable_thinking=False)
    text = generate(vlm, processor, prompt, image=[path], max_tokens=60, temperature=0.0, verbose=False).text
    found = re.search(r"point_2d\W+(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)", text)
    return (float(found[1]) / 1000 * sim.CAM_W, float(found[2]) / 1000 * sim.CAM_H) if found else None


state["caption"] = f'Command: "Pick up {block["words"]}."'
picture().save(os.path.join(sim.BUILD, "show-start.png"))
hold(1.5)
point = point_at(block["words"])
print("model pointed at the block:", point)
state["mark"] = point
state["caption"] = f'The model points at {block["words"]} (circle)'
hold(1.5)
# Turn the head so the pointed spot is in the middle of the picture, then measure.
u, v = int(point[0]), int(point[1])
rough = camera.pixel_to_world(data, u, v, camera.depth(data)[v, u])
state["mark"] = None
state["caption"] = "The head turns to look straight at it"
sim.STEP_HOOK = record
sim.aim_head(model, data, *sim.head_angles_for(model, data, rough))
sim.STEP_HOOK = None
point = camera.world_to_pixel(data, rough)
centre, _ = grasp_point.outline(camera, data, camera.colour(data), camera.depth(data), *point)
true = data.body(block["name"]).xpos.copy()
print(f"position error {1000 * np.hypot(centre[0] - true[0], centre[1] - true[1]):.1f} mm")
state["mark"] = None
state["caption"] = "The arm picks it up"
sim.STEP_HOOK = record
picked = sim.pick(model, data, centre[0], centre[1])
sim.carry_to_look_pose(model, data)
print("picked:", picked, "held:", data.body(block["name"]).xpos[2] > 0.04)
sim.STEP_HOOK = None
state["caption"] = f'Command: "Put it on {pad["words"]}."'
hold(1.0)
point = point_at(pad["words"])
print("model pointed at the pad:", point)
state["mark"] = point
state["caption"] = f'The model points at {pad["words"]} (circle)'
hold(1.5)
u, v = int(point[0]), int(point[1])
spot = camera.pixel_to_world(data, u, v, camera.depth(data)[v, u])
state["mark"] = None
state["caption"] = "The head turns to the pad, the arm puts the block on it"
sim.STEP_HOOK = record
sim.aim_head(model, data, *sim.head_angles_for(model, data, spot))
placed = sim.place(model, data, spot[0], spot[1])
sim.STEP_HOOK = None
end = data.body(block["name"]).xpos
print("placed:", placed, f"block ends {1000 * np.hypot(end[0] - pad['pos'][0], end[1] - pad['pos'][1]):.0f} mm from the pad centre "
      f"(pad is {2000 * pad['half']:.0f} mm wide)")
state["caption"] = "Done"
hold(1.5)
picture().save(os.path.join(sim.BUILD, "show-end.png"))
video = os.path.join(sim.BUILD, "show.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", os.path.join(frames_dir, "%05d.png"),
                "-pix_fmt", "yuv420p", "-vf", "scale=1500:776", video], check=True)
print("video:", video, f"{state['frame'] / 25:.0f} s")
