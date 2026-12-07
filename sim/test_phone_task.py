#!/usr/bin/env python3
"""Whole chain, phone in the loop: a typed command -> the phone chooses the
action and the target (text model) -> the phone points at the target (vision
model) -> the simulated arm does it.

  .venv/bin/python sim/test_phone_task.py [tasks] [phone model folder]
      defaults: 10, LFM3-VL-2B-MLX-4bit

Each task is two commands on a desk with two blocks and a coloured pad:
  1. "Pick up the red block."   (wording varies)   -> arm must lift that block
  2. "Put it on the blue pad."                     -> block must end on the pad
The arm does whatever action the phone chose, at the point the phone gave.
The phone looks at the simulator's head-camera picture on the Mac screen.
Takes about 1 minute per task. Phone: plugged in, unlocked, facing the screen.
"""
import json
import os
import random
import re
import sys
import time

import mujoco
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "screen"))
import desk_sim as sim
import phone_view

tasks = int(sys.argv[1]) if len(sys.argv) > 1 else 10
phone_model = sys.argv[2] if len(sys.argv) > 2 else "LFM3-VL-2B-MLX-4bit"
PICK_WORDS = ["Pick up {t}.", "Grab {t}.", "Take {t}.", "Lift {t}.", "Get {t}."]
PLACE_WORDS = ["Put it on {t}.", "Set it down on {t}.", "Place it on {t}.", "Drop it on {t}.",
               "Leave it on {t}."]


def ask_phone(camera, data, command, name):
    """Show the camera picture, give the phone the command. Returns the plan
    event, the pointed pixel in the simulator picture (or None) and timings."""
    path = os.path.join(sim.BUILD, name)
    Image.fromarray(camera.colour(data)).save(path)
    events, frame = phone_view.look(
        phone_view.with_marks(path),
        {"BRAIN_MODEL": phone_model, "BRAIN_MAX_TOKENS": "40", "BRAIN_COMMAND": command})
    plan = next((e for e in events if e["event"] == "plan"), None)
    answers = [e for e in events if e["event"] == "generate"]
    out = {"command": command, "plan": plan and {k: plan[k] for k in ("action", "target", "ms")},
           "pixel": None, "note": ""}
    if not plan or not answers or not frame:
        out["note"] = "no plan, answer or frame from the phone"
        return out
    last = answers[-1]                     # the saved frame belongs to the last answer
    out.update(raw=last["output"][:60], point_ms=last["total_ms"], thermal=last["thermal"])
    H, marks = phone_view.line_up(frame)
    if H is None:
        out["note"] = f"cannot line up the phone frame: {marks}"
        return out
    found = re.search(r"point_2d\W+(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)", last["output"])
    if not found:
        out["note"] = "the phone gave no point"
        return out
    out["pixel"] = phone_view.to_shown(H, float(found[1]) / 1000, float(found[2]) / 1000)
    return out


def on_pad(data, block, pad):
    p = data.body(block["name"]).xpos
    return bool(abs(p[0] - pad["pos"][0]) < pad["half"] and abs(p[1] - pad["pos"][1]) < pad["half"]
                and p[2] < 0.04)


rng = random.Random(21)
rows = []
for n in range(tasks):
    items = sim.random_task(rng)
    pad, block, other = items
    model, data = sim.build(items)
    for _ in range(100):
        mujoco.mj_step(model, data)
    camera = sim.Camera(model)
    row = {"task": n, "block": block["words"], "pad": pad["words"], "result": ""}
    rows.append(row)

    # Command 1: pick.
    a = ask_phone(camera, data, PICK_WORDS[n % 5].format(t=block["words"]), f"task-{n:02d}-a.png")
    row["pick"] = a
    row["plan1_ok"] = bool(a["plan"] and a["plan"]["action"] == "pick"
                           and block["colour"] in a["plan"]["target"])
    lifted = False
    if a["pixel"] is not None and a["plan"]["action"] == "pick":
        rest = {o["name"]: data.body(o["name"]).xpos.copy() for o in (block, other)}
        centre = camera.object_top_centre(data, camera.depth(data), *a["pixel"])
        if centre is None:
            a["note"] = "point is on the bare desk"
        elif not sim.pick(model, data, centre[0], centre[1]):
            a["note"] = "arm cannot reach"
        else:
            sim.carry_to_look_pose(model, data)
            lifted = data.body(block["name"]).xpos[2] - rest[block["name"]][2] > 0.03
            a["note"] = "lifted" if lifted else "wrong object or dropped"
    row["pick_ok"] = lifted
    if not lifted:
        row["result"] = "FAILED at pick: " + (a["note"] or f"phone chose {a['plan']}")
    else:
        # Command 2: place. The arm holds the block, swung aside.
        b = ask_phone(camera, data, PLACE_WORDS[n % 5].format(t=pad["words"]), f"task-{n:02d}-b.png")
        row["place"] = b
        row["plan2_ok"] = bool(b["plan"] and b["plan"]["action"] == "place"
                               and pad["colour"] in b["plan"]["target"])
        if b["pixel"] is not None and b["plan"]["action"] == "place":
            u = int(np.clip(b["pixel"][0], 0, sim.CAM_W - 1))
            v = int(np.clip(b["pixel"][1], 0, sim.CAM_H - 1))
            spot = camera.pixel_to_world(data, u, v, camera.depth(data)[v, u])
            b["point_error_mm"] = float(1000 * np.hypot(spot[0] - pad["pos"][0], spot[1] - pad["pos"][1]))
            if spot[2] > 0.008:
                b["note"] = "point is not on the desk surface"
            elif not sim.place(model, data, spot[0], spot[1]):
                b["note"] = "arm cannot reach"
            else:
                b["note"] = "on pad" if on_pad(data, block, pad) else "not on pad"
        row["result"] = "DONE" if b["note"] == "on pad" else \
            "FAILED at place: " + (b["note"] or f"phone chose {b['plan']}")
    print(f"task {n}: {row['pick']['command']!r} -> {row['pick']['plan']} | "
          + (f"{row['place']['command']!r} -> {row['place']['plan']} "
             f"point {row['place'].get('point_error_mm', float('nan')):.0f} mm from pad centre | "
             if "place" in row else "") + row["result"], flush=True)

done = sum(r["result"] == "DONE" for r in rows)
print(f"\nwhole tasks done (picked the right block AND put it on the pad): {done}/{tasks}")
print(f"action+target right: pick {sum(r['plan1_ok'] for r in rows)}/{tasks}, "
      f"place {sum(r.get('plan2_ok', False) for r in rows)}/{sum('place' in r for r in rows)}")
print(f"picks lifted: {sum(r['pick_ok'] for r in rows)}/{tasks}")
steps = [r[k] for r in rows for k in ("pick", "place") if k in r and r[k]["plan"]]
if steps:
    med = lambda xs: sorted(xs)[len(xs) // 2]
    print(f"phone time: plan median {med([s['plan']['ms'] for s in steps])} ms, "
          f"point median {med([s['point_ms'] for s in steps if 'point_ms' in s])} ms; "
          f"thermal {sorted({s.get('thermal', '?') for s in steps})}")
json.dump(rows, open(os.path.join(ROOT, "logs", f"phone-task-{time.strftime('%Y%m%d-%H%M%S')}.json"), "w"),
          indent=1, default=float)
