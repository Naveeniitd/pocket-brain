#!/usr/bin/env python3
"""See, point, drive, pick on the concept-v3 robot, vision model on this Mac.

  .venv/bin/python sim/test_loop_v3.py [runs] [method] [model folder] [round|straight]
      defaults: 20, "outline v2", models/mac/LFM3-VL-2B-MLX-4bit
      method: "outline v1" | "outline v2"

Each run: three blocks of different colours 25-55 cm away, anywhere within
40 deg left or right. The robot is told only words ("the red block").
  1. search: head nodded 35 deg, looks ahead, then right, then left, until
     the model gives a point
  2. the point + phone-like depth (256x192, 2 mm noise, smear) -> a position
  3. drive so the block is at the arm's best spot (13 cm ahead, 7 cm right).
     "round" (default): everything standing on the desk in the three depth
     pictures goes on a map and the path keeps clear of it (sim/avoid.py);
     "straight": the old straight line
  4. look again from close (nod 55 deg, head turned to the block), point
     again, position again
  5. pick. Success = the RIGHT block is 3 cm up one second later.
Still true values: the camera's pose and the robot's pose while driving
(the real robot would get these from ARKit).
"""
import math
import os
import random
import re
import statistics
import sys
import time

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
method = sys.argv[2] if len(sys.argv) > 2 else "outline v2"
model_dir = sys.argv[3] if len(sys.argv) > 3 else "models/mac/LFM3-VL-2B-MLX-4bit"
go_round = (sys.argv[4] if len(sys.argv) > 4 else "round") == "round"
sim.CAM_W, sim.CAM_H = bot.PHONE_W, bot.PHONE_H            # the depth-spoiling helpers use these sizes
GRID = (192, 256)                                           # LiDAR depth picture, upright
PROMPT = ('Point to {query}. Answer with JSON only: [{{"point_2d": [x, y], "label": "name"}}], '
          'with x and y from 0 to 1000. If it is not in the image, answer [].')
CORE = {"outline v1": grasp_point.outline_core, "outline v2": grasp_point.outline_v2_core}
vlm, processor = load(model_dir)
noise = np.random.default_rng(3)
seconds = []


def random_blocks(rng):
    blocks = []
    for colour in rng.sample(list(bot.COLOURS), 3):
        for _ in range(200):
            dist, ang = rng.uniform(0.25, 0.55), rng.uniform(-0.7, 0.7)
            x, y = dist * math.cos(ang), dist * math.sin(ang)
            if all(math.hypot(x - b["x"], y - b["y"]) > 0.07 for b in blocks):
                break
        blocks.append({"name": colour, "colour": colour, "x": x, "y": y, "words": f"the {colour} block"})
    return blocks


def phone_depth(camera, data):
    return test_grasp_point.smear(test_depth.spoil(camera.depth(data), GRID, 2, noise), grid=GRID)


def look(camera, data, words, tag):
    """One look: picture -> model's point -> position. Returns (position or None, pixel or None, note)."""
    picture = camera.colour(data)
    path = os.path.join(bot.BUILD, f"v3-loop-{tag}.png")
    Image.fromarray(picture).save(path)
    start = time.time()
    prompt = apply_chat_template(processor, vlm.config, PROMPT.format(query=words), num_images=1, enable_thinking=False)
    text = generate(vlm, processor, prompt, image=[path], max_tokens=60, temperature=0.0, verbose=False).text
    seconds.append(time.time() - start)
    found = re.search(r"point_2d\W+(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", text)
    if not found:
        return None, None, "no point"
    u, v = float(found[1]) / 1000 * camera.W, float(found[2]) / 1000 * camera.H
    depth = phone_depth(camera, data)
    centre, details = CORE[method](picture, depth, camera.world_points(data, depth), camera.position(data),
                                   camera.ray(data), u, v)
    return centre, (u, v), "" if centre is not None else f"no position ({details})"


rng = random.Random(11)
wins = found_far = right_far = right_near = 0
far_err, near_err, looks_used, extra = [], [], [], []
pushed = 0
for n in range(runs):
    blocks = random_blocks(rng)
    target = blocks[0]
    model, data = bot.build(blocks)
    camera = bot.PhoneCamera(model)
    bot.step(model, data, 0.3)
    true = data.body(target["name"]).xpos.copy()
    line = f"run {n:2d} {target['words']:17} at {math.hypot(true[0], true[1]) * 100:3.0f} cm, {math.degrees(math.atan2(true[1], true[0])):+4.0f} deg | "

    # 1-2. search with the head, far looks; every look also goes on the map
    centre, desk_map, looks = None, avoid.DeskMap(), 0
    for i, pan_deg in enumerate((0, -40, 40)):
        bot.head(model, data, pan=math.radians(pan_deg), nod=math.radians(35), seconds=0.5)
        desk_map.add_look(camera, data, phone_depth(camera, data))
        if centre is None:
            centre, pixel, note = look(camera, data, target["words"], f"{n:02d}-far{i}")
            looks = i + 1
        if centre is not None and not go_round:
            break
    if centre is None:
        print(line + f"not found in three looks ({note})", flush=True)
        continue
    found_far += 1
    looks_used.append(looks)
    err = 1000 * math.hypot(centre[0] - true[0], centre[1] - true[1])
    ok_far = err < 35
    right_far += ok_far
    if ok_far:
        far_err.append(err)
    line += f"found in look {looks}, {'right block' if ok_far else 'WRONG thing'} {err:4.0f} mm off | "

    # 3. drive near
    bot.head(model, data, pan=0.0, nod=math.radians(50), seconds=0.4, settle=0.1)
    others = {b["name"]: data.body(b["name"]).xpos.copy() for b in blocks[1:]}
    path = None
    if go_round:
        path, heading, info = avoid.plan(desk_map, bot.axle_pose(data)[:2], (centre[0], centre[1]))
    if path is None:
        bot.go_near(model, data, centre[0], centre[1])
        line += "straight | " if not go_round else f"NO PATH ({info}), straight | "
    else:
        avoid.follow(model, data, path, heading)
        extra.append(info["length"] - info["straight"])
        line += f"path {info['length'] * 100:.0f} cm ({(info['length'] - info['straight']) * 100:+.0f}) | "
    push = 1000 * max(float(np.hypot(*(data.body(k).xpos[:2] - v[:2]))) for k, v in others.items())
    pushed += push > 5
    line += f"others moved {push:.0f} mm | "
    true = data.body(target["name"]).xpos.copy()            # (the robot may have nudged it)

    # 4. near look
    bot.head(model, data, pan=bot.head_pan_towards(data, centre[0], centre[1]), nod=math.radians(55), seconds=0.5)
    centre2, pixel, note = look(camera, data, target["words"], f"{n:02d}-near")
    if centre2 is None:
        print(line + f"near look: {note}", flush=True)
        continue
    err = 1000 * math.hypot(centre2[0] - true[0], centre2[1] - true[1])
    ok_near = err < 35
    right_near += ok_near
    if ok_near:
        near_err.append(err)
    line += f"near look {err:4.1f} mm off | "

    # 5. pick
    reach = bot.pick(model, data, centre2[0], centre2[1])
    bot.step(model, data, 1.0)
    lifted = data.body(target["name"]).xpos[2] - true[2]
    ok = bool(reach and lifted > 0.03)
    wins += ok
    where = bot.to_base_frame(data, centre2[0], centre2[1])
    detail = (f" (block {where[0] * 100:.1f} cm ahead, {-where[1] * 100:.1f} cm right of the robot; "
              f"robot turned {math.degrees(bot.base_pose(data)[2]):+.0f} deg; lean {bot.base_tilt_deg(data):.1f} deg)")
    print(line + ("PICKED" if ok else ("out of reach" if not reach else f"FAILED, lifted {lifted * 1000:.0f} mm") + detail), flush=True)

med = lambda a: statistics.median(a) if a else float("nan")
print(f"\nmethod {method}   model {os.path.basename(model_dir)}   depth 192x256 + 2 mm + smear")
print(f"found by the head search: {found_far}/{runs} (looks needed: {looks_used.count(1)} x one, {looks_used.count(2)} x two, {looks_used.count(3)} x three)")
print(f"right block, far look: {right_far}/{runs}, position error median {med(far_err):.0f} mm, worst {max(far_err, default=float('nan')):.0f} mm")
print(f"right block, near look: {right_near}/{runs}, position error median {med(near_err):.1f} mm, worst {max(near_err, default=float('nan')):.1f} mm")
print(f"driving {'round things' if go_round else 'straight'}: another block pushed more than 5 mm in {pushed}/{runs} runs"
      + (f"; path longer than straight by median {med(extra) * 100:.0f} cm, most {max(extra, default=0) * 100:.0f} cm" if extra else ""))
print(f"picked the right block: {wins}/{runs}")
print(f"model time per look: median {statistics.median(seconds):.2f} s (this Mac), {len(seconds)} looks")
