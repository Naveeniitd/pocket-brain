#!/usr/bin/env python3
"""Can the FRONT camera (screen side, TrueDepth) do the close look for a pick?
The head turns half round and nods BACKWARD so the front camera looks down
at the desk (needs the widened nod range, bot.NOD_BACK).

  .venv/bin/python sim/test_front_pick.py [runs]        default 20
  .venv/bin/python sim/test_front_pick.py clear         only the clearance sweep

1. clearance sweep: over every head turn and nod, arm folded, how close does
   the phone come to the rest of the robot
2. per scene (three blocks near the arm's best spot, robot standing), the
   close look is done two ways and each is followed by a pick:
     back:  back camera, head towards the block, nod 55 deg (as before)
     front: front camera, head half round, nodded back until the block is
            nearest the middle of the front picture
   Depth: back 192x256, front 480x640 (sizes measured on the phone); 2 mm
   noise and smear on both - the front sensor's real noise is NOT measured.
   The head stays where it looked during the pick; the smallest gap between
   phone and arm is recorded.
True values: camera and robot poses. Vision model on this Mac; prototype weights.
"""
import math
import os
import random
import re
import statistics
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_v3 as bot

bot.set_parts("prototype")


def groups(model):
    """(geoms that move with the phone, geoms of the rest of the robot, geoms of the arm)."""
    nod, pan, arm = model.body("head_nod").id, model.body("head_pan").id, model.body("arm_pan").id
    def under(body, root):
        while body > 0:
            if body == root:
                return True
            body = model.body_parentid[body]
        return False
    phone, rest, arm_geoms = [], [], []
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        if under(b, nod):
            phone.append(g)
        elif under(b, pan) or b == 0 or not under(b, model.body("base").id):
            continue                                   # the yoke that holds it, the desk, blocks
        else:
            rest.append(g)
            if under(b, arm):
                arm_geoms.append(g)
    return phone, rest, arm_geoms


def gap(model, data, a, b):
    best, pair = 1.0, None
    for g1 in a:
        for g2 in b:
            d = mujoco.mj_geomDistance(model, data, g1, g2, 0.2, None)
            if d < best:
                best, pair = d, (model.geom(g1).name or f"phone part {g1}", model.geom(g2).name or f"geom {g2} on {model.body(model.geom_bodyid[g2]).name}")
    return best, pair


def sweep():
    model, data = bot.build()
    bot.step(model, data, 0.3)
    phone, rest, _ = groups(model)
    jp, jn = model.joint("head_pan").qposadr[0], model.joint("head_nod").qposadr[0]
    worst = {}
    for label, lo in (("old range (29 deg back)", -0.5), ("new range (63 deg back)", bot.NOD_BACK)):
        best = (1.0, None, None)
        for pan in np.radians(np.arange(-189, 190, 9)):
            for nod in np.arange(lo, 1.501, 0.1):
                data.qpos[jp], data.qpos[jn] = pan, nod
                mujoco.mj_kinematics(model, data)
                d, pair = gap(model, data, phone, rest)
                if d < best[0]:
                    best = (d, pair, (math.degrees(pan), math.degrees(nod)))
        print(f"clearance, arm folded, {label}: smallest gap {best[0] * 1000:.0f} mm, {best[1][0]} to {best[1][1]}, "
              f"at head turn {best[2][0]:+.0f} deg, nod {best[2][1]:+.0f} deg", flush=True)


sweep()
if "clear" in sys.argv[1:]:
    sys.exit()

from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image
import desk_sim as sim
import grasp_point
import test_depth
import test_grasp_point

runs = int(next((a for a in sys.argv[1:] if a.isdigit()), 20))
sim.CAM_W, sim.CAM_H = bot.PHONE_W, bot.PHONE_H
PROMPT = ('Point to {query}. Answer with JSON only: [{{"point_2d": [x, y], "label": "name"}}], '
          'with x and y from 0 to 1000. If it is not in the image, answer [].')
vlm, processor = load("models/mac/LFM3-VL-2B-MLX-4bit")
noise = np.random.default_rng(3)


def look(camera, data, words, grid):
    picture = camera.colour(data)
    path = os.path.join(bot.BUILD, f"front-pick-{camera.name}.png")
    Image.fromarray(picture).save(path)
    prompt = apply_chat_template(processor, vlm.config, PROMPT.format(query=words), num_images=1, enable_thinking=False)
    text = generate(vlm, processor, prompt, image=[path], max_tokens=60, temperature=0.0, verbose=False).text
    found = re.search(r"point_2d\W+(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", text)
    if not found:
        return None
    u, v = float(found[1]) / 1000 * camera.W, float(found[2]) / 1000 * camera.H
    depth = test_grasp_point.smear(test_depth.spoil(camera.depth(data), grid, 2, noise), grid=grid)
    centre, _ = grasp_point.outline_v2_core(picture, depth, camera.world_points(data, depth), camera.position(data),
                                            camera.ray(data), u, v)
    return centre


def one(blocks, way):
    model, data = bot.build(blocks)
    phone, _, arm = groups(model)
    target = blocks[0]
    bot.step(model, data, 0.3)
    true = data.body(target["name"]).xpos.copy()
    toward = bot.head_pan_towards(data, true[0], true[1])          # (a far look would give this direction)
    if way == "back":
        camera, grid = bot.PhoneCamera(model), (192, 256)
        bot.head(model, data, pan=toward, nod=math.radians(55), seconds=0.5)
    else:
        camera, grid = bot.PhoneCamera(model, name="front", fovy=bot.FRONT_FOVY), (480, 640)
        pan = toward + math.pi if toward < 0 else toward - math.pi
        jn = model.joint("head_nod").qposadr[0]
        bot.head(model, data, pan=pan, nod=0.0, seconds=1.0, settle=0.1)
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = data.qpos
        best = (999, 0.0)
        for nod in np.arange(bot.NOD_BACK, 0.01, 0.05):
            scratch.qpos[jn] = nod
            mujoco.mj_kinematics(model, scratch)
            mujoco.mj_camlight(model, scratch)
            angle = bot.front_sees(model, scratch, true)[1]
            if angle < best[0]:
                best = (angle, float(nod))
        bot.head(model, data, nod=best[1], seconds=0.5)
    out = {"nod": math.degrees(data.joint("head_nod").qpos[0]), "error": None, "picked": False, "gap": None}
    centre = look(camera, data, target["words"], grid)
    if centre is None:
        return out
    out["error"] = 1000 * math.hypot(centre[0] - true[0], centre[1] - true[1])
    small = [1.0]

    def hook(m, d, n=[0]):
        n[0] += 1
        if n[0] % 20 == 0:
            small[0] = min(small[0], gap(m, d, phone, arm)[0])
    bot.STEP_HOOK = hook
    reach = bot.pick(model, data, centre[0], centre[1])
    bot.step(model, data, 1.0)
    bot.STEP_HOOK = None
    out["picked"] = bool(reach and data.body(target["name"]).xpos[2] - true[2] > 0.03)
    out["gap"] = small[0] * 1000
    return out


rng = random.Random(31)
results = {"back": [], "front": []}
for n in range(runs):
    blocks = []
    for colour in rng.sample(list(bot.COLOURS), 3):
        for _ in range(200):
            x, y = rng.uniform(0.09, 0.17), rng.uniform(-0.13, 0.0)
            if blocks:
                x, y = rng.uniform(0.09, 0.30), rng.uniform(-0.22, 0.12)
            if all(math.hypot(x - b["x"], y - b["y"]) > 0.06 for b in blocks):
                break
        blocks.append({"name": colour, "colour": colour, "x": x, "y": y, "words": f"the {colour} block"})
    line = f"run {n:2d} {blocks[0]['words']:17} {blocks[0]['x'] * 100:4.1f} cm ahead, {-blocks[0]['y'] * 100:4.1f} right | "
    for way in results:
        r = one(blocks, way)
        results[way].append(r)
        line += (f"{way}: nod {r['nod']:+4.0f}, " + ("no point" if r["error"] is None else f"{r['error']:4.1f} mm off, "
                 f"{'picked' if r['picked'] else 'FAILED'}, phone-arm gap {r['gap']:.0f} mm") + " | ")
    print(line, flush=True)

print("\narm moves:", bot.ROUTES)
for way, rs in results.items():
    errs = [r["error"] for r in rs if r["error"] is not None]
    right = [e for e in errs if e < 35]
    gaps = [r["gap"] for r in rs if r["gap"] is not None]
    print(f"{way:5} camera: pointed {len(errs)}/{runs}, right block {len(right)}/{runs}, position error median "
          f"{statistics.median(right) if right else float('nan'):.1f} mm, worst {max(right, default=float('nan')):.1f} mm; "
          f"picked {sum(r['picked'] for r in rs)}/{runs}; smallest phone-arm gap {min(gaps, default=float('nan')):.0f} mm")
