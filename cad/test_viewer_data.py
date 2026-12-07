#!/usr/bin/env python3
"""Checks the published 3D viewer (docs/viewer/) against the simulator. Needs mujoco and numpy, not the CAD library.

    python3 cad/test_viewer_data.py

Fails when:
- the body tree, joint axes or ranges, named poses or gripper range in robot.json differ from what sim/robot_v3.py builds
  now (the page was not regenerated after a body change: run cad/show_viewer.py);
- the page's way of placing bodies (frame position and rotation, then its joints, as in viewer.html) puts any body more
  than 0.01 mm or 1e-6 rad away from where MuJoCo puts it, in any named pose;
- a pose value lies outside its joint's range;
- a part hangs on a body that does not exist, uses an unknown group, or has broken triangle data;
- the parked robot does not stand on the floor (lowest point within 1 mm of z = 0);
- docs/viewer/index.html differs from cad/viewer.html.
"""
import base64
import json
import math
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sim"))
import show_viewer as sv            # noqa: E402
bot = sv.bot
OUT = os.path.join(ROOT, "docs", "viewer")


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def qrot(q, v):
    return qmul(qmul(q, np.r_[0.0, v]), q * np.array([1, -1, -1, -1]))[1:]


def axis_angle(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    return np.r_[math.cos(angle / 2), math.sin(angle / 2) * a]


def place(tree, q):
    """Body origins (mm) and rotations (w, x, y, z) in the world, computed the way viewer.html does it."""
    at = {"world": (np.zeros(3), np.array([1.0, 0, 0, 0]))}
    for b in tree:                                         # MuJoCo lists parents before children
        pp, pr = at[b["parent"]]
        p, r = pp + qrot(pr, np.array(b["pos"])), qmul(pr, np.array(b["quat"]))
        slide, turn = np.zeros(3), np.array([1.0, 0, 0, 0])
        for j in b["joints"]:
            v = q.get("grip", 0.0) if j["name"].startswith("finger_") else q.get(j["name"], 0.0)
            if j["kind"] == "hinge":
                turn = qmul(turn, axis_angle(j["axis"], v))
            else:
                slide = slide + np.array(j["axis"]) * v * 1000
        at[b["name"]] = (p + qrot(r, slide), qmul(r, turn))
    return at


def close(a, b, tol):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= tol
    return a == b


def main():
    with open(os.path.join(OUT, "robot.json")) as f:
        d = json.load(f)
    bot.set_parts("prototype")
    model, data = bot.build()
    bad = []
    if not close(d["tree"], sv.tree(model), 1e-6):
        bad.append("body tree differs from the simulator: run cad/show_viewer.py")
    if not close(d["poses"], sv.poses(), 1e-9):
        bad.append("named poses differ from the simulator: run cad/show_viewer.py")
    if not close(d["grip_range"], sv.grip_range(model), 1e-9):
        bad.append("gripper range differs from the simulator")

    ranges = {j["name"]: j["range"] for b in d["tree"] for j in b["joints"]}
    ranges["grip"] = d["grip_range"]
    for name, pose in d["poses"].items():
        for j, v in pose.items():
            lo, hi = ranges[j]
            if not lo - 1e-9 <= v <= hi + 1e-9:
                bad.append(f"pose {name}: {j} = {v:.4f} outside {lo:.4f}..{hi:.4f}")
    if d["start"] not in d["poses"]:
        bad.append("start pose missing")
    if [j["name"] for j in d["joints"] if j["name"] not in ranges]:
        bad.append("a slider names a joint the tree does not have")

    worst_p = worst_r = 0.0
    for name, pose in d["poses"].items():
        mujoco.mj_resetData(model, data)
        for j, v in pose.items():
            for jn in (("finger_l", "finger_r") if j == "grip" else (j,)):
                data.joint(jn).qpos = v
        mujoco.mj_kinematics(model, data)
        at = place(d["tree"], pose)
        for b in d["tree"]:
            p, r = at[b["name"]]
            mp, mr = data.body(b["name"]).xpos * 1000, data.body(b["name"]).xquat
            worst_p = max(worst_p, float(np.linalg.norm(p - mp)))
            worst_r = max(worst_r, 2 * math.acos(min(1.0, abs(float(np.dot(r, mr))))))
    if worst_p > 0.01 or worst_r > 1e-6:
        bad.append(f"page places bodies off the simulator: {worst_p:.4f} mm, {worst_r:.2e} rad")

    bodies, groups = {b["name"] for b in d["tree"]}, {g["key"] for g in d["groups"]}
    at, low, tris = place(d["tree"], d["poses"]["Parked"]), math.inf, 0
    for p in d["parts"]:
        v = np.frombuffer(base64.b64decode(p["v"]), np.float32).reshape(-1, 3)
        i = np.frombuffer(base64.b64decode(p["i"]), np.uint32)
        if p["body"] not in bodies or p["group"] not in groups:
            bad.append(f"part {p['name']}: unknown body {p['body']} or group {p['group']}")
            continue
        if len(i) == 0 or len(i) % 3 or i.max() >= len(v) or not np.isfinite(v).all():
            bad.append(f"part {p['name']}: broken triangle data")
            continue
        bp, br = at[p["body"]]
        low = min(low, min(float((bp + qrot(br, x))[2]) for x in v))
        tris += len(i) // 3
    if abs(low) > 1.0:
        bad.append(f"parked robot's lowest point is {low:.2f} mm from the floor")

    with open(os.path.join(HERE, "viewer.html"), "rb") as a, open(os.path.join(OUT, "index.html"), "rb") as b:
        if a.read() != b.read():
            bad.append("docs/viewer/index.html differs from cad/viewer.html: run cad/show_viewer.py")

    print(f"{len(d['parts'])} parts, {tris} triangles, {len(d['tree'])} bodies, {len(d['poses'])} poses; "
          f"page vs simulator worst {worst_p:.5f} mm, {worst_r:.1e} rad; lowest point {low:.2f} mm")
    for b in bad:
        print("FAIL", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
