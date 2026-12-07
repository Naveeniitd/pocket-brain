#!/usr/bin/env python3
"""Stage S5b, closed loop in simulation: see -> point -> 3D -> pick.

  .venv/bin/python sim/test_loop.py [runs] [model folder] [pixel|top]
      defaults: 20, models/mac/LFM3-VL-2B-MLX-4bit, top

Each run: 3 blocks at random places. The head camera takes a picture, the
vision model is asked to point at one block ("the red block"), the depth
picture turns that pixel into a 3D position, and the arm picks there.
Reported per run: pointing error in pixels (to the centre of the block's top
face), position error in mm (on the desk plane), and whether the right block
was lifted. Everything runs on the Mac; the phone is not involved yet.
"""
import os
import random
import re
import sys
import statistics
import time

import mujoco
import numpy as np
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desk_sim as sim

runs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
model_dir = sys.argv[2] if len(sys.argv) > 2 else "models/mac/LFM3-VL-2B-MLX-4bit"
# How the pointed pixel becomes a 3D grasp position:
#   pixel  read the depth of that one pixel
#   top    grow the object's region in the depth picture, use the centre of its top face
method = sys.argv[3] if len(sys.argv) > 3 else "top"
PROMPT = ('Point to {query}. Answer with JSON only: [{{"point_2d": [x, y], "label": "name"}}], '
          'with x and y from 0 to 1000. If it is not in the image, answer [].')
vlm, processor = load(model_dir)


def point_at(image_path, query):
    prompt = apply_chat_template(processor, vlm.config, PROMPT.format(query=query), num_images=1,
                                 enable_thinking=False)
    text = generate(vlm, processor, prompt, image=[image_path], max_tokens=60,
                    temperature=0.0, verbose=False).text
    found = re.search(r"point_2d\W+(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", text)
    if not found:
        return None
    return float(found.group(1)) / 1000 * sim.CAM_W, float(found.group(2)) / 1000 * sim.CAM_H


rng = random.Random(7)
rows = []
for n in range(runs):
    objects = sim.random_objects(rng)
    model, data = sim.build(objects)
    for _ in range(100):
        mujoco.mj_step(model, data)
    camera = sim.Camera(model)
    path = os.path.join(sim.BUILD, f"loop-{n:02d}.png")
    Image.fromarray(camera.colour(data)).save(path)
    depth = camera.depth(data)
    target = objects[0]
    rest = {o["name"]: data.body(o["name"]).xpos.copy() for o in objects}
    top = rest[target["name"]] + [0, 0, target["height"] / 2]
    true_u, true_v = camera.world_to_pixel(data, top)
    start = time.time()
    point = point_at(path, target["words"])
    seconds = time.time() - start
    row = {"run": n, "query": target["words"], "seconds": seconds, "ok": False, "note": "no point"}
    if point:
        u, v = point
        row["pixel_error"] = float(np.hypot(u - true_u, v - true_v))
        ui, vi = int(min(max(u, 0), sim.CAM_W - 1)), int(min(max(v, 0), sim.CAM_H - 1))
        position = camera.pixel_to_world(data, u, v, depth[vi, ui])
        row["mm_error_single_pixel"] = float(
            1000 * np.hypot(position[0] - top[0], position[1] - top[1]))
        if method == "top":
            centre = camera.object_top_centre(data, depth, u, v)
            if centre is not None:
                position = centre
        row["mm_error"] = float(1000 * np.hypot(position[0] - top[0], position[1] - top[1]))
        reachable = sim.pick(model, data, position[0], position[1])
        lifted = {name: data.body(name).xpos[2] - rest[name][2] for name in rest}
        row["ok"] = bool(reachable and lifted[target["name"]] > 0.03)
        wrong = [name for name, rise in lifted.items() if rise > 0.03 and name != target["name"]]
        row["note"] = ("unreachable" if not reachable else "wrong object lifted" if wrong
                       else "lifted" if row["ok"] else "missed")
    rows.append(row)
    print(f"run {n:2d} {row['query']:22} pixel error {row.get('pixel_error', float('nan')):6.1f}  "
          f"position error {row.get('mm_error', float('nan')):6.1f} mm  {row['note']:20} "
          f"{'OK' if row['ok'] else 'FAIL'}", flush=True)

pixel = [r["pixel_error"] for r in rows if "pixel_error" in r]
mm = [r["mm_error"] for r in rows if "mm_error" in r]
print(f"\nmodel {os.path.basename(model_dir)}   3D method: {method}")
print(f"closed-loop pick success: {sum(r['ok'] for r in rows)}/{len(rows)}")
if pixel:
    print(f"pointing error: median {statistics.median(pixel):.1f} px, max {max(pixel):.1f} px "
          f"(image {sim.CAM_W}x{sim.CAM_H})")
    print(f"position error on the desk: median {statistics.median(mm):.1f} mm, max {max(mm):.1f} mm")
print(f"model time per point: median {statistics.median(r['seconds'] for r in rows):.2f} s (this Mac)")
