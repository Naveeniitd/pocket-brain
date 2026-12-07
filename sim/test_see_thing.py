#!/usr/bin/env python3
"""How well does one close look measure a thing (place, turn, size)? No vision
model here: the pointed pixel is the thing's true middle, so this tests the
measuring alone (sim/see_thing.py) with phone-like depth.

  .venv/bin/python sim/test_see_thing.py [runs per thing]

The robot stands as for a pick (thing about 13 cm ahead, 7 cm right, head
nodded 55 deg towards it); the thing's place and turn vary.
"""
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desk_sim as sim
import objects
import robot_v3 as bot
import see_thing
import test_depth
import test_grasp_point

bot.set_parts("prototype")
sim.CAM_W, sim.CAM_H = bot.PHONE_W, bot.PHONE_H
GRID = (192, 256)
runs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
noise = np.random.default_rng(3)
print(f"{'thing':13} {'seen':>6} {'place error mm':>16} {'turn error deg':>15} {'length mm (true)':>18} {'width mm (true)':>17} {'top mm (true)':>15}  grasp plan")
for kind in ("pen", "marker", "AA battery", "eraser", "USB stick", "small box", "glue stick", "small bottle", "sticky notes", "mug"):
    rng = random.Random(4)
    place, turn, lengths, widths, tops, plans, seen_n = [], [], [], [], [], [], 0
    spec0 = objects.THINGS[kind]
    for n in range(runs):
        x, y, yaw = 0.13 + rng.uniform(-0.02, 0.02), -0.07 + rng.uniform(-0.02, 0.02), rng.uniform(0, math.pi)
        spec = objects.thing(kind, x, y, yaw)
        model, data = bot.build([spec])
        camera = bot.PhoneCamera(model)
        bot.head(model, data, pan=bot.head_pan_towards(data, x, y), nod=math.radians(55), seconds=0.4)
        true = data.body(spec["name"]).xpos
        u, v = camera.world_to_pixel(data, true)
        picture = camera.colour(data)
        depth = test_grasp_point.smear(test_depth.spoil(camera.depth(data), GRID, 2, noise), grid=GRID)
        seen, why = see_thing.measure(picture, depth, camera.world_points(data, depth), camera.position(data), camera.ray(data), u, v)
        if seen is None:
            continue
        seen_n += 1
        place.append(1000 * math.hypot(seen["x"] - true[0], seen["y"] - true[1]))
        if spec0["shape"] == "box" or spec0.get("lying"):
            long_true = yaw + (math.pi / 2 if spec0["shape"] == "box" and spec0["dims"][1] > spec0["dims"][0] else 0)
            e = abs((seen["yaw"] - long_true + math.pi / 2) % math.pi - math.pi / 2)
            if not (spec0["shape"] == "box" and abs(spec0["dims"][0] - spec0["dims"][1]) < 0.002):
                turn.append(math.degrees(e))
        lengths.append(seen["length"] * 1000)
        widths.append(seen["width"] * 1000)
        tops.append(seen["top"] * 1000)
        plan, no = objects.grasp_plan(see_thing.as_spec(seen, "x"))
        plans.append("pick" if plan else "too wide")
    if spec0["shape"] == "box":
        tl, tw, tt = max(spec0["dims"][:2]) * 1000, min(spec0["dims"][:2]) * 1000, spec0["dims"][2] * 1000
    elif spec0.get("lying"):
        tl, tw, tt = spec0["dims"][1] * 1000, spec0["dims"][0] * 2000, spec0["dims"][0] * 2000
    else:
        tl, tw, tt = spec0["dims"][0] * 2000, spec0["dims"][0] * 2000, spec0["dims"][1] * 1000
    med = lambda a: float(np.median(a)) if a else float("nan")
    print(f"{kind:13} {seen_n:>3}/{runs} {med(place):7.1f} max {max(place or [0]):4.1f} {med(turn):7.1f} max {max(turn or [0]):4.1f} "
          f"{med(lengths):9.0f} ({tl:3.0f}) {med(widths):10.0f} ({tw:2.0f}) {med(tops):8.0f} ({tt:3.0f})   "
          f"{plans.count('pick')} pick, {plans.count('too wide')} too wide")
