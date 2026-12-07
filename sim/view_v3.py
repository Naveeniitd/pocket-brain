#!/usr/bin/env python3
"""LIVE simulator window on the Mac: the prototype robot (the parts on the
shopping list) finds, drives to and picks a block, again and again with new
scenes, until the window is closed.

  .venv/bin/mjpython sim/view_v3.py [concept]        (mjpython, not python)

In the window: drag with the mouse to turn the view, scroll to zoom,
right-drag to move it; Space pauses; [ and ] switch camera ("phone" is what
the phone sees). Corner pictures: left = BACK camera (the work), right = FRONT
camera (the person). The head keeps both in view when it can (bot.both_view). Yellow
dots are the planned path. The vision model (LFM3-VL-2B) runs on this Mac;
depth is made phone-like; camera and robot poses are true values.
"""
import math
import os
import random
import re
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import avoid
import desk_sim as sim
import grasp_point
import robot_v3 as bot
import test_depth
import test_grasp_point

bot.set_parts("concept" if "concept" in sys.argv[1:] else "prototype")
sim.CAM_W, sim.CAM_H = bot.PHONE_W, bot.PHONE_H
GRID = (192, 256)
PROMPT = ('Point to {query}. Answer with JSON only: [{{"point_2d": [x, y], "label": "name"}}], '
          'with x and y from 0 to 1000. If it is not in the image, answer [].')
COLOURS = ["red", "blue", "green", "yellow"]
blocks = [{"name": c, "colour": c, "x": 0.3 + 0.1 * i, "y": 0.0} for i, c in enumerate(COLOURS)]
PERSON = (-0.55, 0.20, 0.38)
bot.set_person(PERSON)
model, data = bot.build(blocks)
tracker = bot.HeadTracker(model, PERSON)
camera = bot.PhoneCamera(model)
inset = mujoco.Renderer(model, 320, 240)
print("loading the vision model ...", flush=True)
vlm, processor = load("models/mac/LFM3-VL-2B-MLX-4bit")
noise = np.random.default_rng(3)
rng = random.Random()
state = {"step": 0, "start": None, "path": None, "text": "", "mark": None}


class Closed(Exception):
    pass


def reset_scene():
    """Robot back to the start; the four blocks at new random places."""
    mujoco.mj_resetData(model, data)
    for name, q in zip(bot.ARM, bot.FOLD):
        data.joint(name).qpos = data.actuator(name).ctrl = q
    data.joint("finger_l").qpos = data.joint("finger_r").qpos = bot.GRIP_OPEN
    data.actuator("grip").ctrl = data.actuator("grip_r").ctrl = bot.GRIP_OPEN
    placed = []
    for b in blocks:
        for _ in range(200):
            dist, ang = rng.uniform(0.25, 0.55), rng.uniform(-0.7, 0.7)
            x, y = dist * math.cos(ang), dist * math.sin(ang)
            if all(math.hypot(x - px, y - py) > 0.07 for px, py in placed):
                break
        placed.append((x, y))
        data.joint(model.body(b["name"]).jntadr[0]).qpos[:] = [x, y, 0.0125, 1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    state["path"] = None


def show(viewer):
    """Push the current state to the window: path dots, phone picture, caption."""
    with viewer.lock():
        scn = viewer.user_scn
        scn.ngeom = 0
        for x, y in (state["path"] or [])[::2]:
            if scn.ngeom >= scn.maxgeom:
                break
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.005, 0, 0]),
                                np.array([x, y, 0.002]), np.eye(3).flatten(), np.array([1.0, 0.82, 0.2, 1.0], dtype=np.float32))
            scn.ngeom += 1
    if state["step"] % 100 == 0:                         # phone picture 5 times a simulated second
        inset.update_scene(data, camera="phone")
        picture = inset.render()
        inset.update_scene(data, camera="front")
        front = inset.render()
        try:
            viewer.set_images([(mujoco.MjrRect(10, 10, 240, 320), picture), (mujoco.MjrRect(260, 10, 240, 320), front)])
            viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, state["text"], ""))
        except Exception:
            pass                                         # older viewer: no corner picture or caption
    viewer.sync()


def make_hook(viewer):
    def hook(m, d):
        tracker(m, d)
        state["step"] += 1
        if state["step"] % 10:
            return
        if not viewer.is_running():
            raise Closed()
        show(viewer)
        ahead = state["start"] + state["step"] * model.opt.timestep - time.time()      # keep to real time
        if ahead > 0:
            time.sleep(ahead)
        else:
            state["start"] -= ahead                      # fell behind (model was thinking): do not rush to catch up
    return hook


def say(text):
    state["text"] = text
    print(text, flush=True)


def phone_depth():
    return test_grasp_point.smear(test_depth.spoil(camera.depth(data), GRID, 2, noise), grid=GRID)


def look(words):
    picture = camera.colour(data)
    path = os.path.join(bot.BUILD, "view-v3-look.png")
    Image.fromarray(picture).save(path)
    prompt = apply_chat_template(processor, vlm.config, PROMPT.format(query=words), num_images=1, enable_thinking=False)
    text = generate(vlm, processor, prompt, image=[path], max_tokens=60, temperature=0.0, verbose=False).text
    found = re.search(r"point_2d\W+(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", text)
    if not found:
        return None
    u, v = float(found[1]) / 1000 * camera.W, float(found[2]) / 1000 * camera.H
    depth = phone_depth()
    centre, _ = grasp_point.outline_v2_core(picture, depth, camera.world_points(data, depth), camera.position(data),
                                            camera.ray(data), u, v)
    return centre


def ahead(d):
    x, y, facing = bot.base_pose(d)
    return (x + 0.25 * math.cos(facing), y + 0.25 * math.sin(facing), 0.0)


def face_person(settle):
    tracker.work = None
    pan, nod = bot.face_angles(data, PERSON)
    bot.head(model, data, pan=pan, nod=nod, seconds=1.0, settle=settle)


def one_task(count):
    reset_scene()
    face_person(0.2)
    target = rng.choice(blocks)
    words = f"the {target['colour']} block"
    say(f'Task {count}: "Pick up {words}."')
    bot.step(model, data, 1.0)
    say(f"Task {count}: searching for {words} with the head")
    desk_map, centre = avoid.DeskMap(), None
    for pan_deg in (0, -40, 40):
        bot.head(model, data, pan=math.radians(pan_deg), nod=math.radians(35), seconds=0.6)
        desk_map.add_look(camera, data, phone_depth())
        if centre is None:
            centre = look(words)
    if centre is None:
        say(f"Task {count}: {words} not found")
        face_person(1.5)
        return False
    path, heading, info = avoid.plan(desk_map, bot.axle_pose(data)[:2], (centre[0], centre[1]))
    tracker.work = ahead                                 # head keeps the path ahead AND the person in view
    if path is None:
        say(f"Task {count}: no free path ({info}); driving straight")
        bot.go_near(model, data, centre[0], centre[1])
    else:
        state["path"] = path
        say(f"Task {count}: found it; driving {info['length'] * 100:.0f} cm round the other blocks")
        avoid.follow(model, data, path, heading)
    tracker.work = None
    say(f"Task {count}: looking again from close, then picking")
    bot.head(model, data, pan=bot.head_pan_towards(data, centre[0], centre[1]), nod=math.radians(55), seconds=0.6)
    centre2 = look(words)
    if centre2 is None:
        say(f"Task {count}: lost sight of {words}")
        bot.step(model, data, 1.5)
        return False
    z0 = data.body(target["name"]).xpos[2]
    tracker.work = (centre2[0], centre2[1], 0.0125)      # back camera stays on the block, front camera back to the person
    reach = bot.pick(model, data, centre2[0], centre2[1])
    if reach:
        bot.move_arm(model, data, bot.arm_angles(0.10, -0.07, 0.08), 0.8)
    ok = bool(reach and data.body(target["name"]).xpos[2] - z0 > 0.03)
    say(f"Task {count}: {'PICKED ' + words if ok else 'FAILED to pick ' + words}")
    face_person(1.5)
    return ok


with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = model.body("base").id
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.35, 150, -24
    bot.STEP_HOOK = make_hook(viewer)
    state["start"] = time.time()
    done = wins = 0
    try:
        while viewer.is_running():
            state["start"] = time.time() - state["step"] * model.opt.timestep
            done += 1
            wins += one_task(done)
            print(f"picked so far: {wins}/{done}", flush=True)
    except Closed:
        pass
print("window closed")
