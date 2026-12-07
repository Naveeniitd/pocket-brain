#!/usr/bin/env python3
"""Both sides of the phone at once: the BACK camera does the work, the FRONT
camera and screen face the person whenever the work allows.

  .venv/bin/python sim/test_smart_head.py [runs]        default 20

The rule ("smart head"), work first:
  1. listening: screen and front camera turn to the person
  2. search looks and the close look: the back camera looks at the work, head
     poses as measured before (nod 35 and 55 deg)
  3. driving and picking: of all head poses that keep the work (the path
     ahead / the target) inside the back camera's picture, take the one that
     brings the person nearest the middle of the front camera (bot.both_view)
  4. where to stand for the pick: prefer places where the head's back is to
     the person (sim/avoid.py plan(person=...))
  5. after the pick: screen turns back to the person
Each scene is run three ways: "plain" (rules 3, 4 off), "head" (rule 3),
"head+stand" (rules 3 and 4).
Counted every simulator step: is the person's face inside the front camera's
picture, and is the screen within 60 deg of facing the person.
True values: robot and camera poses, the person's position (the phone would
get it from front-camera face tracking). Front camera view angle is assumed
(70 deg upright). Things in the way of the front camera are not checked.
Vision model on this Mac; prototype part weights.
"""
import math
import os
import random
import re
import statistics
import sys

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

runs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
bot.set_parts("prototype")
sim.CAM_W, sim.CAM_H = bot.PHONE_W, bot.PHONE_H
GRID = (192, 256)
PROMPT = ('Point to {query}. Answer with JSON only: [{{"point_2d": [x, y], "label": "name"}}], '
          'with x and y from 0 to 1000. If it is not in the image, answer [].')
vlm, processor = load("models/mac/LFM3-VL-2B-MLX-4bit")
noise = np.random.default_rng(3)


def random_scene(rng):
    blocks = []
    for colour in rng.sample(list(bot.COLOURS), 3):
        for _ in range(200):
            dist, ang = rng.uniform(0.25, 0.55), rng.uniform(-0.7, 0.7)
            x, y = dist * math.cos(ang), dist * math.sin(ang)
            if all(math.hypot(x - b["x"], y - b["y"]) > 0.07 for b in blocks):
                break
        blocks.append({"name": colour, "colour": colour, "x": x, "y": y, "words": f"the {colour} block"})
    dist, ang = rng.uniform(0.45, 0.75), math.pi + rng.uniform(-0.9, 0.9)       # person: behind the start, up to 50 deg to a side
    person = (dist * math.cos(ang), dist * math.sin(ang), rng.uniform(0.30, 0.45))
    return blocks, person


def look(camera, data, words):
    picture = camera.colour(data)
    path = os.path.join(bot.BUILD, "smart-head-look.png")
    Image.fromarray(picture).save(path)
    prompt = apply_chat_template(processor, vlm.config, PROMPT.format(query=words), num_images=1, enable_thinking=False)
    text = generate(vlm, processor, prompt, image=[path], max_tokens=60, temperature=0.0, verbose=False).text
    found = re.search(r"point_2d\W+(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", text)
    if not found:
        return None
    u, v = float(found[1]) / 1000 * camera.W, float(found[2]) / 1000 * camera.H
    depth = test_grasp_point.smear(test_depth.spoil(camera.depth(data), GRID, 2, noise), grid=GRID)
    centre, _ = grasp_point.outline_v2_core(picture, depth, camera.world_points(data, depth), camera.position(data),
                                            camera.ray(data), u, v)
    return centre


def one(blocks, person, policy):
    """Returns dict of results for one task."""
    bot.set_person(person)
    model, data = bot.build(blocks)
    camera = bot.PhoneCamera(model)
    face = np.array(person)
    count = {"phase": "listen", "listen": [0, 0, 0], "work": [0, 0, 0], "after": [0, 0, 0]}

    tracker = bot.HeadTracker(model, face)

    def ahead(d):                                                                # desk point 25 cm in front of the robot
        x, y, facing = bot.base_pose(d)
        return (x + 0.25 * math.cos(facing), y + 0.25 * math.sin(facing), 0.0)

    def hook(m, d):
        tracker(m, d)
        c = count[count["phase"]]
        sees, angle = bot.front_sees(m, d, face)
        c[0] += 1
        c[1] += sees
        c[2] += angle < 60
    bot.STEP_HOOK = hook
    target = blocks[0]
    pan, nod = bot.face_angles(data, face)
    bot.head(model, data, pan=pan, nod=nod, seconds=0.8, settle=1.0)             # 1. listening
    count["phase"] = "work"
    desk_map, centre = avoid.DeskMap(), None
    for pan_deg in (0, -40, 40):                                                 # 2. search
        bot.head(model, data, pan=math.radians(pan_deg), nod=math.radians(35), seconds=0.5)
        desk_map.add_look(camera, data, test_grasp_point.smear(test_depth.spoil(camera.depth(data), GRID, 2, noise), grid=GRID))
        if centre is None:
            centre = look(camera, data, target["words"])
    out = {"picked": False, "pushed": False, "length": None}
    if centre is not None:
        others = {b["name"]: data.body(b["name"]).xpos.copy() for b in blocks[1:]}
        path, heading, info = avoid.plan(desk_map, bot.axle_pose(data)[:2], (centre[0], centre[1]),
                                         person=person[:2] if policy == 'head+stand' else None)   # 4. where to stand
        bot.head(model, data, pan=0.0, nod=math.radians(50), seconds=0.4, settle=0.1)
        if policy != "plain":
            tracker.work = ahead                                                 # 3. smart head while driving
        if path is None:
            bot.go_near(model, data, centre[0], centre[1])
        else:
            avoid.follow(model, data, path, heading)
            out["length"] = info["length"]
        out["pushed"] = max(float(np.hypot(*(data.body(k).xpos[:2] - v[:2]))) for k, v in others.items()) > 0.005
        tracker.work = None
        z0 = data.body(target["name"]).xpos[2]
        bot.head(model, data, pan=bot.head_pan_towards(data, centre[0], centre[1]), nod=math.radians(55), seconds=0.5)
        centre2 = look(camera, data, target["words"])
        if centre2 is not None:
            if policy != "plain":
                tracker.work = (centre2[0], centre2[1], 0.0125)                  # 3. smart head while picking
            reach = bot.pick(model, data, centre2[0], centre2[1])
            bot.step(model, data, 1.0)
            out["picked"] = bool(reach and data.body(target["name"]).xpos[2] - z0 > 0.03)
    tracker.work = None
    count["phase"] = "after"
    pan, nod = bot.face_angles(data, face)                                       # 4. back to the person
    bot.head(model, data, pan=pan, nod=nod, seconds=1.0, settle=1.0)
    bot.STEP_HOOK = None
    out["time"] = sum(count[k][0] for k in ("listen", "work", "after")) * model.opt.timestep
    for k in ("listen", "work", "after"):
        n = max(count[k][0], 1)
        out[k] = (100 * count[k][1] / n, 100 * count[k][2] / n)
    out["end_sees"] = bot.front_sees(model, data, face)[0]
    return out


rng = random.Random(21)
results = {"plain": [], "head": [], "head+stand": []}
for n in range(runs):
    blocks, person = random_scene(rng)
    line = f"run {n:2d} person {math.degrees(math.atan2(person[1], person[0])):+5.0f} deg | "
    for name in results:
        r = one(blocks, person, name)
        results[name].append(r)
        line += f"{name}: {'picked' if r['picked'] else 'FAILED'} {r['work'][0]:3.0f}% {r['time']:.0f} s | "
    print(line, flush=True)

print(f"\n{runs} scenes, each run three ways (per run: picked?, % of work time the front camera sees the person, task time). 'work' = from the first search look to the end of the pick")
for name, rs in results.items():
    mean = lambda f: statistics.mean(f(r) for r in rs)
    lengths = [r["length"] for r in rs if r["length"]]
    print(f"{name:10}: picked {sum(r['picked'] for r in rs)}/{runs}, pushed another block {sum(r['pushed'] for r in rs)}/{runs}, "
          f"path mean {statistics.mean(lengths) * 100:.0f} cm, task time mean {mean(lambda r: r['time']):.1f} s\n"
          f"       front camera sees the person: listening {mean(lambda r: r['listen'][0]):.0f}%, work {mean(lambda r: r['work'][0]):.0f}%, "
          f"after {mean(lambda r: r['after'][0]):.0f}% of the time; at the end {sum(r['end_sees'] for r in rs)}/{runs}\n"
          f"       screen within 60 deg of the person:  listening {mean(lambda r: r['listen'][1]):.0f}%, work {mean(lambda r: r['work'][1]):.0f}%, "
          f"after {mean(lambda r: r['after'][1]):.0f}%")
