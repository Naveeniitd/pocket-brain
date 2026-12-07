#!/usr/bin/env python3
"""Closed loop on the Mac with the planned side view: the vision model points
at a block in the side-view picture, the point becomes a grasp position, the
arm picks. Depth is spoiled to a phone-like level (256x192, 2 mm noise, smear).

  .venv/bin/python sim/test_loop_side.py [runs] [view] [model folder]
      defaults: 20, "upright, 20 deg down", models/mac/LFM3-VL-2B-MLX-4bit

The same pointed pixel is given to three methods (region, outline v1,
outline v2); the scene is rebuilt for each so every method gets a fresh try.
"""
import os
import random
import re
import statistics
import sys
import time

import mujoco
import numpy as np
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desk_sim as sim
import grasp_point
import test_depth
import test_grasp_point
import test_side_view

runs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
view = sys.argv[2] if len(sys.argv) > 2 else "upright, 20 deg down"
model_dir = sys.argv[3] if len(sys.argv) > 3 else "models/mac/LFM3-VL-2B-MLX-4bit"
PROMPT = ('Point to {query}. Answer with JSON only: [{{"point_2d": [x, y], "label": "name"}}], '
          'with x and y from 0 to 1000. If it is not in the image, answer [].')
sim.set_camera(**dict(test_side_view.VIEWS)[view])
vlm, processor = load(model_dir)
METHODS = {"region": lambda cam, data, pic, depth, u, v: cam.object_top_centre(data, depth, u, v),
           "outline v1": lambda *a: grasp_point.outline(*a)[0],
           "outline v2": lambda *a: grasp_point.outline_v2(*a)[0]}


def scene(objects):
    model, data = sim.build(objects)
    for _ in range(100):
        mujoco.mj_step(model, data)
    return model, data, sim.Camera(model)


rng, noise = random.Random(7), np.random.default_rng(3)
wins = {m: 0 for m in METHODS}
errors = {m: [] for m in METHODS}
on_object, hidden, seconds = 0, 0, []
for n in range(runs):
    objects = sim.random_objects(rng)
    model, data, camera = scene(objects)
    target = objects[0]
    rest = data.body(target["name"]).xpos.copy()
    path = os.path.join(sim.BUILD, f"side-loop-{n:02d}.png")
    Image.fromarray(camera.colour(data)).save(path)
    true_depth = camera.depth(data)
    tu, tv = camera.world_to_pixel(data, rest)
    visible = (0 <= tu < sim.CAM_W and 0 <= tv < sim.CAM_H and np.linalg.norm(
        camera.pixel_to_world(data, tu, tv, true_depth[int(tv), int(tu)]) - rest) < 0.035)
    hidden += not visible
    start = time.time()
    prompt = apply_chat_template(processor, vlm.config, PROMPT.format(query=target["words"]),
                                 num_images=1, enable_thinking=False)
    text = generate(vlm, processor, prompt, image=[path], max_tokens=60, temperature=0.0, verbose=False).text
    seconds.append(time.time() - start)
    found = re.search(r"point_2d\W+(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", text)
    line = f"run {n:2d} {target['words']:20} {'' if visible else '(hidden) '}"
    if not found:
        print(line + f"no point: {text[:40]!r}", flush=True)
        continue
    u, v = float(found[1]) / 1000 * sim.CAM_W, float(found[2]) / 1000 * sim.CAM_H
    ui, vi = int(np.clip(u, 0, sim.CAM_W - 1)), int(np.clip(v, 0, sim.CAM_H - 1))
    hit = np.linalg.norm(camera.pixel_to_world(data, u, v, true_depth[vi, ui]) - rest) < 0.035
    on_object += bool(hit)
    line += f"point {'on the block' if hit else 'OFF the block'}  "
    depth = test_grasp_point.smear(test_depth.spoil(true_depth, (256, 192), 2, noise))
    for name, method in METHODS.items():
        model, data, camera = scene(objects)
        centre = method(camera, data, camera.colour(data), depth, u, v)
        ok = False
        if centre is not None:
            errors[name].append(1000 * np.hypot(centre[0] - rest[0], centre[1] - rest[1]))
            ok = bool(sim.pick(model, data, centre[0], centre[1])
                      and data.body(target["name"]).xpos[2] - rest[2] > 0.03)
        wins[name] += ok
        line += f"{name}: {errors[name][-1] if centre is not None else float('nan'):6.1f} mm {'OK  ' if ok else 'FAIL'}  "
    print(line, flush=True)

print(f"\nview {view}   model {os.path.basename(model_dir)}   depth 256x192 + 2 mm + smear")
print(f"targets hidden from the camera: {hidden}/{runs};  points on the right block: {on_object}/{runs}")
for name in METHODS:
    e = sorted(errors[name]) or [float("nan")]
    print(f"{name:11} picks {wins[name]}/{runs}   position error median {e[len(e) // 2]:.1f} mm, max {e[-1]:.1f} mm")
print(f"model time per point: median {statistics.median(seconds):.2f} s (this Mac)")
