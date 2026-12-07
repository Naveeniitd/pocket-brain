#!/usr/bin/env python3
"""Video: both sides of the phone at once. The BACK camera does the work
(find, drive round, pick); the head keeps the SCREEN and FRONT camera on the
person whenever the work allows (bot.both_view, measured in test_smart_head.py).

  .venv/bin/python sim/show_smart_head.py     -> build/sim/show-smart-head.mp4

Left: outside view with the person. Right: back camera (cyan ring = where the
vision model pointed) and front camera, with a line saying whether the front
camera has the person in its picture. Poses and the person's place are true
values; prototype part weights.
"""
import math
import os
import re
import subprocess
import sys

import mujoco
import numpy as np
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import avoid
import desk_sim as sim
import grasp_point
import robot_v3 as bot
import test_depth
import test_grasp_point

sim.CAM_W, sim.CAM_H = bot.PHONE_W, bot.PHONE_H
GRID = (192, 256)
WORDS = "the red block"
PROMPT = (f'Point to {WORDS}. Answer with JSON only: [{{"point_2d": [x, y], "label": "name"}}], '
          'with x and y from 0 to 1000. If it is not in the image, answer [].')
blocks = [{"name": "red", "colour": "red", "x": 0.52, "y": -0.04},
          {"name": "blue", "colour": "blue", "x": 0.27, "y": -0.03},
          {"name": "yellow", "colour": "yellow", "x": 0.33, "y": 0.10},
          {"name": "green", "colour": "green", "x": 0.40, "y": -0.20}]
bot.set_parts("prototype")
PERSON = (-0.55, 0.20, 0.38)
bot.set_person(PERSON)
model, data = bot.build(blocks)
tracker = bot.HeadTracker(model, PERSON)
camera = bot.PhoneCamera(model)
vlm, processor = load("models/mac/LFM3-VL-2B-MLX-4bit")
noise = np.random.default_rng(3)

outside = mujoco.Renderer(model, 720, 960)
small = mujoco.Renderer(model, 360, 270)
follow_cam = mujoco.MjvCamera()
follow_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
follow_cam.distance, follow_cam.azimuth, follow_cam.elevation = 1.45, 150, -24
frames_dir = os.path.join(bot.BUILD, "show-smart-head-frames")
os.makedirs(frames_dir, exist_ok=True)
for f in os.listdir(frames_dir):
    os.remove(os.path.join(frames_dir, f))
state = {"step": 0, "frame": 0, "caption": "", "look": np.array([0.0, 0.05, 0.12]), "mark": None, "path": None, "map": None}


def map_picture(desk_map, path):
    """Top view of the map, robot's start at the bottom, forwards = up."""
    occ = desk_map.occupied()
    img = Image.new("RGB", (220, 220), (30, 30, 34))
    d = ImageDraw.Draw(img)
    spot = lambda x, y: (110 - y * 220 / 0.9, 205 - x * 220 / 0.9)
    for i, j in np.argwhere(occ):
        px, py = spot(avoid.X0 + (i + 0.5) * avoid.CELL, avoid.Y0 + (j + 0.5) * avoid.CELL)
        d.rectangle([px - 1.5, py - 1.5, px + 1.5, py + 1.5], fill=(240, 240, 240))
    if path:
        d.line([spot(*p) for p in path], fill=(255, 210, 60), width=3)
    bx, by, _ = bot.base_pose(data)
    px, py = spot(bx, by)
    d.ellipse([px - 7, py - 7, px + 7, py + 7], outline=(90, 170, 255), width=3)
    d.text((6, 4), "map from depth", fill=(200, 200, 200), font_size=15)
    return img


def picture():
    want = np.array([data.body("base").xpos[0] * 0.5 - 0.02, data.body("base").xpos[1] * 0.5 + 0.05, 0.12])
    state["look"] += 0.08 * (want - state["look"])
    follow_cam.lookat[:] = state["look"]
    outside.update_scene(data, camera=follow_cam)
    if state["path"]:
        scene = outside.scene
        for x, y in state["path"][::2]:
            if scene.ngeom >= scene.maxgeom:
                break
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.005, 0, 0]),
                                np.array([x, y, 0.002]), np.eye(3).flatten(), np.array([1.0, 0.82, 0.2, 1.0], dtype=np.float32))
            scene.ngeom += 1
    small.update_scene(data, camera="phone")
    view = Image.fromarray(small.render())
    if state["mark"]:
        u, v = state["mark"][0] * 270 / camera.W, state["mark"][1] * 360 / camera.H
        ImageDraw.Draw(view).ellipse([u - 9, v - 9, u + 9, v + 9], outline=(0, 255, 255), width=4)
    small.update_scene(data, camera="front")
    front = Image.fromarray(small.render())
    sees = bot.front_sees(model, data, PERSON)[0]
    sheet = Image.new("RGB", (1500, 776), (20, 20, 20))
    sheet.paste(Image.fromarray(outside.render()), (0, 56))
    sheet.paste(view, (960, 56))
    sheet.paste(front, (1230, 56))
    if state["map"] is not None:
        sheet.paste(map_picture(state["map"], state["path"]), (730, 66))
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 18), "Outside view", fill=(255, 255, 255), font_size=24)
    draw.text((964, 22), "BACK camera: the work", fill=(255, 255, 255), font_size=20)
    draw.text((1234, 22), "FRONT camera: you", fill=(255, 255, 255), font_size=20)
    draw.rectangle([1230, 56, 1499, 415], outline=(90, 230, 120) if sees else (230, 90, 90), width=5)
    draw.text((964, 440), "Front camera sees you: " + ("YES" if sees else "no"), fill=(90, 230, 120) if sees else (230, 90, 90), font_size=30)
    draw.text((964, 490), f"Head: turn {math.degrees(data.joint('head_pan').qpos[0]):+4.0f} deg, nod {math.degrees(data.joint('head_nod').qpos[0]):+3.0f} deg",
              fill=(200, 200, 200), font_size=22)
    draw.text((964, 530), "Rule: keep the work in the back camera,\nthen bring you into the front camera.", fill=(200, 200, 200), font_size=20)
    draw.text((16, 740), state["caption"], fill=(255, 220, 90), font_size=24)
    return sheet


def ahead(d):
    x, y, facing = bot.base_pose(d)
    return (x + 0.25 * math.cos(facing), y + 0.25 * math.sin(facing), 0.0)


def record(model, data):
    tracker(model, data)
    state["step"] += 1
    if state["step"] % 20 == 0:
        picture().save(os.path.join(frames_dir, f"{state['frame']:05d}.png"))
        state["frame"] += 1


def hold(seconds):
    for _ in range(int(seconds * 25)):
        picture().save(os.path.join(frames_dir, f"{state['frame']:05d}.png"))
        state["frame"] += 1


def phone_depth():
    return test_grasp_point.smear(test_depth.spoil(camera.depth(data), GRID, 2, noise), grid=GRID)


def look(tag):
    shot = camera.colour(data)
    path = os.path.join(bot.BUILD, f"show-loop-{tag}.png")
    Image.fromarray(shot).save(path)
    prompt = apply_chat_template(processor, vlm.config, PROMPT, num_images=1, enable_thinking=False)
    text = generate(vlm, processor, prompt, image=[path], max_tokens=60, temperature=0.0, verbose=False).text
    found = re.search(r"point_2d\W+(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", text)
    if not found:
        return None
    u, v = float(found[1]) / 1000 * camera.W, float(found[2]) / 1000 * camera.H
    depth = phone_depth()
    centre, _ = grasp_point.outline_v2_core(shot, depth, camera.world_points(data, depth), camera.position(data),
                                            camera.ray(data), u, v)
    state["mark"] = (u, v)
    return centre


bot.STEP_HOOK = record
state["caption"] = f'Told: "Pick up {WORDS}."'
pan, nod = bot.face_angles(data, PERSON)
bot.head(model, data, pan=pan, nod=nod, seconds=0.8, settle=1.5)
state["caption"] = "Back camera to the work: searches ahead, right, left. Every look goes on the map"
bot.head(model, data, pan=0.0, nod=math.radians(35), seconds=1.4)
desk_map = avoid.DeskMap()
state["map"] = desk_map
centre = None
for pan_deg in (0, -40, 40):
    bot.head(model, data, pan=math.radians(pan_deg), nod=math.radians(35), seconds=0.6)
    desk_map.add_look(camera, data, phone_depth())
    if centre is None:
        centre = look(f"far{pan_deg}")
        if centre is not None:
            state["caption"] = "The vision model points at the red block (cyan ring)"
    hold(0.8)
    state["mark"] = None
true = data.body("red").xpos.copy()
print(f"far look: {1000 * math.hypot(centre[0] - true[0], centre[1] - true[1]):.0f} mm off")
path, heading, info = avoid.plan(desk_map, bot.axle_pose(data)[:2], (centre[0], centre[1]))
state["path"] = path
state["caption"] = f"Path round the blocks in the way: {info['length'] * 100:.0f} cm (straight line: {info['straight'] * 100:.0f} cm)"
state["mark"] = None
tracker.work = ahead
hold(1.0)
before = {b["name"]: data.body(b["name"]).xpos.copy() for b in blocks[1:]}
state["caption"] += ". Head keeps the path AND you in view"
avoid.follow(model, data, path, heading)
tracker.work = None
push = 1000 * max(float(np.hypot(*(data.body(k).xpos[:2] - v[:2]))) for k, v in before.items())
state["caption"] = "Close look with the back camera (nod 55 deg)"
bot.head(model, data, pan=bot.head_pan_towards(data, centre[0], centre[1]), nod=math.radians(55), seconds=0.6)
centre2 = look("near")
true = data.body("red").xpos.copy()
hold(1.0)
state["mark"] = None
state["caption"] = "Picking: back camera stays on the block, front camera comes back to you"
tracker.work = (centre2[0], centre2[1], 0.0125)
picked = bot.pick(model, data, centre2[0], centre2[1])
bot.move_arm(model, data, bot.arm_angles(0.10, -0.07, 0.08), 0.8)
tracker.work = None
state["caption"] = "Picked. The face turns fully to you"
pan, nod = bot.face_angles(data, PERSON)
bot.head(model, data, pan=pan, nod=nod, seconds=1.2, settle=1.5)
bot.STEP_HOOK = None
picture().save(os.path.join(bot.BUILD, "show-smart-head-end.png"))
print(f"near look: {1000 * math.hypot(centre2[0] - true[0], centre2[1] - true[1]):.1f} mm off; other blocks moved {push:.0f} mm; "
      f"picked: {picked and data.body('red').xpos[2] > 0.04}")
video = os.path.join(bot.BUILD, "show-smart-head.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", os.path.join(frames_dir, "%05d.png"),
                "-pix_fmt", "yuv420p", "-vf", "scale=1500:776", video], check=True)
print("video:", video, f"{state['frame'] / 25:.0f} s")
