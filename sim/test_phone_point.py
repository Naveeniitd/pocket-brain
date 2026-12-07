#!/usr/bin/env python3
"""Can the model ON THE PHONE point at an object in the simulator's picture?

  .venv/bin/python sim/test_phone_point.py [scenes] [phone model folder] [pick]
      defaults: 5, fastvlm-1.5b-int8
      pick: also let the simulated arm pick at the phone's answer (closed loop:
      the phone's point -> simulator pixel -> depth region -> 3D -> arm)

For each scene: the head-camera picture is shown
full-screen, the phone is asked to point at one block, its answer is mapped
back to a pixel of the simulator's picture and compared with the truth.
hit = within 40 px of the block's top centre (the block is about 50 px wide).
"""
import json
import os
import random
import re
import sys

import mujoco
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "screen"))
import desk_sim as sim
import phone_view

scenes = int(sys.argv[1]) if len(sys.argv) > 1 else 5
phone_model = sys.argv[2] if len(sys.argv) > 2 else "fastvlm-1.5b-int8"
do_pick = len(sys.argv) > 3 and sys.argv[3] == "pick"
if phone_model.startswith("fastvlm"):
    PROMPT = ("Point to {query}. Answer with only two numbers from 0 to 1000: its x position "
              "(left to right) and y position (top to bottom) in the image.")
else:
    PROMPT = ('Point to {query}. Answer with JSON only: [{{"point_2d": [x, y], "label": "name"}}], '
              'with x and y from 0 to 1000. If it is not in the image, answer [].')
rng = random.Random(11)
rows = []
for n in range(scenes):
    objects = sim.random_objects(rng)
    model, data = sim.build(objects)
    for _ in range(100):
        mujoco.mj_step(model, data)
    camera = sim.Camera(model)
    path = os.path.join(sim.BUILD, f"phone{'-room' if sim.ROOM else ''}-{n:02d}.png")
    Image.fromarray(camera.colour(data)).save(path)
    target = objects[0]
    top = data.body(target["name"]).xpos + [0, 0, target["height"] / 2]
    true_u, true_v = camera.world_to_pixel(data, top)
    events, frame = phone_view.look(phone_view.with_marks(path), {"BRAIN_MODEL": phone_model, "BRAIN_MAX_TOKENS": "40",
                                           "BRAIN_PROMPT": PROMPT.format(query=target["words"])})
    H, marks = phone_view.line_up(frame) if frame else (None, "no frame saved")
    if H is None:
        print(f"scene {n}: cannot line up the phone frame: {marks}")
        continue
    rows.append({"scene": n, "query": target["words"], "frame": frame, "truth": [true_u, true_v],
                 "H": H.tolist(), "kind": "frame"})
    answers = [e for e in events if e["event"] == "generate"][1:]       # first run is warm-up
    for e in answers:
        text = e["output"]
        if "point_2d" in text:
            text = text.split("point_2d", 1)[1].split("label")[0]
        numbers = re.findall(r"\d+(?:\.\d+)?", text)
        row = {"scene": n, "query": target["words"], "raw": e["output"][:60],
               "total_ms": e["total_ms"], "ttft_ms": e["ttft_ms"], "thermal": e["thermal"],
               "frame": frame}
        if len(numbers) >= 2:
            u, v = phone_view.to_shown(H, float(numbers[0]) / 1000, float(numbers[1]) / 1000)
            row["error_px"] = float(np.hypot(u - true_u, v - true_v))
            row["hit"] = row["error_px"] < 40
            if do_pick and e is answers[0]:
                rest = {o["name"]: data.body(o["name"]).xpos.copy() for o in objects}
                depth = camera.depth(data)
                centre = camera.object_top_centre(data, depth, u, v)
                if centre is None:
                    row["pick"] = "point is on the bare desk"
                else:
                    reachable = sim.pick(model, data, centre[0], centre[1])
                    rise = {k: data.body(k).xpos[2] - rest[k][2] for k in rest}
                    row["pick_ok"] = bool(reachable and rise[target["name"]] > 0.03)
                    row["pick"] = ("lifted" if row["pick_ok"] else "unreachable" if not reachable
                                   else "wrong object" if max(rise.values()) > 0.03 else "missed")
        rows.append(row)
        print(f"scene {n} {row['query']:20} answer {row['raw']!r:40} "
              f"error {row.get('error_px', float('nan')):7.1f} px  {'HIT' if row.get('hit') else 'miss'}"
              f"  {row.get('pick', '')}  {row['total_ms']} ms {row['thermal']}",
              flush=True)
answers = [r for r in rows if r.get("kind") != "frame"]
print(f"\nphone model {phone_model}: hits {sum(bool(r.get('hit')) for r in answers)}/{len(answers)}")
if do_pick:
    picks = [r for r in answers if "pick" in r]
    print(f"closed-loop picks with the phone pointing: {sum(bool(r.get('pick_ok')) for r in picks)}/{scenes}")
times = [r["total_ms"] for r in answers]
if times:
    print(f"phone time per answer: median {sorted(times)[len(times) // 2]} ms")
errors = sorted(r["error_px"] for r in answers if "error_px" in r)
if errors:
    print(f"error: median {errors[len(errors) // 2]:.1f} px, worst {errors[-1]:.1f} px, {len(errors)} answers with a point")
scene = "-room" if sim.ROOM else ""
json.dump(rows, open(os.path.join(ROOT, "logs", f"phone-point-{phone_model}{'-pick' if do_pick else ''}{scene}.json"), "w"), indent=1)
