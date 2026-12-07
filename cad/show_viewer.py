#!/usr/bin/env python3
"""The robot as an interactive 3D model in a web page: turn and zoom it, move every joint, show or hide part groups.

    .venv/bin/python cad/show_viewer.py [out folder, default docs/viewer]   -> index.html + robot.json

Parts come from cad/show_assembly.py (the printed frame and bought-part places from cad/frame_parts.py, plus the
stand-in shapes added there), each in its own moving body's frame. The joint tree, joint ranges and named poses come
from the simulator (sim/robot_v3.py), so the page moves the parts exactly as the simulator does. The page loads three.js
from a CDN; open it through a web server (a file:// page cannot fetch robot.json). cad/test_viewer_data.py checks that the
published data still matches the simulator.
"""
import base64
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sim"))
import robot_v3 as bot              # noqa: E402  (mujoco + numpy only; show_assembly, which needs build123d, is imported in main)

JOINTS = [("head_pan", "Head turn"), ("head_nod", "Head nod"), ("arm_pan", "Arm turn"), ("arm_lift", "Shoulder lift"),
          ("arm_elbow", "Elbow"), ("arm_wrist", "Wrist"), ("arm_roll", "Hand roll"), ("grip", "Gripper")]


def mesh(sa, solids):
    """Triangles of one part (mm, its body's frame): float32 positions and uint32 indices, base64."""
    verts, tris = sa.build(solids).tessellate(0.15, 0.25)
    v = np.array([[p.X, p.Y, p.Z] for p in verts], np.float32)
    t = np.array(tris, np.uint32).reshape(-1)
    return base64.b64encode(v.tobytes()).decode(), base64.b64encode(t.tobytes()).decode(), len(tris)


def tree(model):
    out = []
    for b in range(1, model.nbody):
        joints = []
        for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b]):
            if model.jnt_type[j] in (2, 3):                                     # slide, hinge (the base's free joint is left out)
                joints.append({"name": model.joint(j).name, "kind": "slide" if model.jnt_type[j] == 2 else "hinge",
                               "axis": [float(a) for a in model.jnt_axis[j]], "range": [float(r) for r in model.jnt_range[j]]})
        out.append({"name": model.body(b).name, "parent": model.body(model.body_parentid[b]).name,
                    "pos": [float(p) * 1000 for p in model.body_pos[b]], "quat": [float(q) for q in model.body_quat[b]],
                    "joints": joints})
    return out


def pose(arm, nod=0.0, pan=0.0, grip=0.0):
    q = {"head_pan": pan, "head_nod": nod, "grip": grip}
    q.update({n: float(v) for n, v in zip(bot.ARM, arm)})
    return q


def poses():
    """The named poses (joint name -> value, rad or m), computed from the simulator's own arm maths."""
    shoulder_y = bot.SHOULDER[1]
    out = {
        "Parked": pose(bot.FOLD),
        "Reaching out": pose(bot.arm_angles(0.14, -0.09, 0.06), nod=math.radians(20)),
        "Picking up": pose(bot.arm_angles(0.13, shoulder_y, 0.014), nod=math.radians(50), pan=-0.25, grip=0.02),
        "Carrying": pose(bot.arm_angles(*bot.CARRY_AT, 0.09), nod=math.radians(30)),
        "Looking up at you": pose(bot.FOLD, nod=math.radians(-35)),
        "Looking left": pose(bot.FOLD, nod=math.radians(10), pan=math.radians(75)),
    }
    for k, v in out.items():
        if any(x is None for x in v.values()):
            raise SystemExit(f"pose {k}: out of reach")
    return out


def grip_range(model):
    """The gripper slider moves both fingers by the same amount: the simulator's finger joint range (m, each finger)."""
    return [float(r) for r in model.joint("finger_l").range]


def main():
    import show_assembly as sa      # needs build123d
    out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "viewer"))
    os.makedirs(out, exist_ok=True)
    bot.set_parts("prototype")
    model, _ = bot.build()
    parts, n_tri = [], 0
    for name, group, body, solids in sa.pieces():
        v, t, n = mesh(sa, solids)
        n_tri += n
        rgba = [float(c) for c in sa.GROUPS[group][1].split()]
        parts.append({"name": name, "group": group, "body": body, "rgba": rgba, "v": v, "i": t})
    data = {"parts": parts, "tree": tree(model), "poses": poses(), "start": "Parked",
            "joints": [{"name": n, "label": l} for n, l in JOINTS], "grip_range": grip_range(model),
            "groups": [{"key": k, "label": label, "rgba": [float(c) for c in rgba.split()]} for k, (label, rgba) in sa.GROUPS.items()]}
    with open(os.path.join(out, "robot.json"), "w") as f:
        json.dump(data, f, separators=(",", ":"))
    shutil.copy(os.path.join(HERE, "viewer.html"), os.path.join(out, "index.html"))
    print(f"{len(parts)} parts, {n_tri} triangles; robot.json {os.path.getsize(os.path.join(out, 'robot.json')) / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
