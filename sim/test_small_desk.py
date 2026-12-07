#!/usr/bin/env python3
"""A harder job: tidy THREE things in a row on a SMALL, crowded table with edges.

  .venv/bin/python sim/test_small_desk.py [scenes] [case] [seed N] [things N] [gap CM]     (about 1 min per scene)

Table 65 x 50 cm with real edges (a thing or the robot can fall off; floor 72 cm below).
Seven things stand 6 cm or more apart (before: 13 cm), of eleven kinds: pen, marker,
AA battery, eraser, USB stick, small box, glue stick, small bottle, ball, dice, bottle cap,
lip balm. Per scene the robot is told three of them in turn; each must be picked, carried
round the others and put down on its own spot in a row along the table's left side.
Driving: head looks round (phone-like depth) -> map -> planned path (sim/avoid.py); a
new map before every drive, because things have moved. The table's edges are on the map
as a wall 3 cm inside the edge (on the real robot: from ARKit's table plane; not tested).
Positions of the things are TRUE (this tests body + driving, not the vision model).
"case": the phone weighs 234 g (iPhone 16 Pro 199 g + a 35 g MagSafe case) instead of 199 g.
Reported per scene: jobs done of 3, other things pushed over 5 mm / knocked over / fallen
off the table, how far the most-moved other thing went, robot fallen off, least distance of a wheel or caster to an edge.
`ROBOT_PICK_LIFT=0` switches off the straight lift at the start of a pick (sim/objects.py), for the comparison in E24.
"""
import math
import os
import random
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import avoid
import desk_sim as sim
import objects
import robot_v3 as bot
import test_depth
import test_grasp_point

bot.set_parts("prototype")
if "case" in sys.argv:
    bot.MASS["phone"] = 0.234
sim.CAM_W, sim.CAM_H = bot.PHONE_W, bot.PHONE_H
GRID = (192, 256)
args = sys.argv[1:]
scenes = int(args[0]) if args and args[0].isdigit() else 10
SEED = int(args[args.index("seed") + 1]) if "seed" in args else 21
COUNT = int(args[args.index("things") + 1]) if "things" in args else 7       # how many things on the table
GAP = int(args[args.index("gap") + 1]) / 100 if "gap" in args else 0.06      # least distance between them, m
TABLE = (-0.15, 0.50, -0.25, 0.25)                 # x0, x1, y0, y1
EDGE_WALL = 0.03                                   # the map treats the last 3 cm before an edge as a wall
KINDS = ["pen", "marker", "AA battery", "eraser", "USB stick", "small box", "glue stick", "small bottle", "ball", "dice",
         "bottle cap", "lip balm"]
SPOTS = [(0.14, 0.17), (0.24, 0.17), (0.34, 0.17)]  # where the three things go: a row 8 cm from the left edge
noise = np.random.default_rng(3)
HOOK = None                                        # show_small_desk.py sets this to record a video


def table_xml(text):
    x0, x1, y0, y1 = TABLE
    box = (f'<geom name="desk" type="box" pos="{(x0 + x1) / 2} {(y0 + y1) / 2} -0.02" size="{(x1 - x0) / 2} {(y1 - y0) / 2} 0.02" '
           f'material="desk" contype="1" conaffinity="1" friction="1.0 0.01 0.0001"/>\n'
           f'    <geom name="floor" type="plane" pos="0 0 -0.72" size="3 3 0.05" rgba="0.35 0.35 0.38 1" contype="1" conaffinity="1"/>')
    start = text.index('<geom name="desk"')
    return text[:start] + box + text[text.index("/>", start) + 2:]


def build(things):
    orig = bot.xml
    bot.xml = lambda b=(), payload=0.0: table_xml(orig(b, payload))
    try:
        return bot.build(things, nod=math.radians(45))
    finally:
        bot.xml = orig


def scene(rng):
    placed = list(SPOTS)
    things = []
    kinds = rng.sample(KINDS, COUNT)
    for n, kind in enumerate(kinds):
        for _ in range(2000):
            p = (rng.uniform(0.17, 0.44), rng.uniform(-0.20, 0.07))
            if all(math.dist(p, q) > GAP + (0.03 if kind in ("pen", "marker") else 0) for q in placed):
                break
        placed.append(p)
        things.append(objects.thing(kind, p[0], p[1], rng.uniform(0, math.pi), name=f"t{n}"))
    return things


def fresh_map(model, data, camera, pans, near):
    m = avoid.DeskMap()
    x0, x1, y0, y1 = TABLE
    gx = avoid.X0 + (np.arange(m.nx) + 0.5) * avoid.CELL
    gy = avoid.Y0 + (np.arange(m.ny) + 0.5) * avoid.CELL
    off = (gx[:, None] < x0 + EDGE_WALL) | (gx[:, None] > x1 - EDGE_WALL) | (gy[None, :] < y0 + EDGE_WALL) | (gy[None, :] > y1 - EDGE_WALL)
    for pan in pans:
        bot.head(model, data, pan=pan, nod=math.radians(35), seconds=0.5)
        m.add_look(camera, data, test_grasp_point.smear(test_depth.spoil(camera.depth(data), GRID, 2, noise), grid=GRID), near=near)
    m.hits[off] = 99
    return m


def edge_gap(data):
    """Least distance (m) of a wheel or caster touch point to the table's edge; negative = over it."""
    x0, x1, y0, y1 = TABLE
    bx, by, h = bot.base_pose(data)
    c, s = math.cos(h), math.sin(h)
    gap = 9.0
    for px, py in bot.support_points():
        x, y = bx + c * px - s * py, by + s * px + c * py
        gap = min(gap, x - x0, x1 - x, y - y0, y1 - y)
    return gap


def one(things):
    model, data = build(things)
    camera = bot.PhoneCamera(model)
    bot.step(model, data, 0.5)
    start = {t["name"]: data.body(t["name"]).xpos.copy() for t in things}
    out = {"jobs": [], "pushed": 0, "fell": 0, "off": 0, "robot_off": False, "edge": 9.0, "moved": 0.0}

    def hook(m, d):
        out["edge"] = min(out["edge"], edge_gap(d))
        if HOOK:
            HOOK(m, d)
    bot.STEP_HOOK = hook
    t0 = data.time
    try:
        for job, (spec, goal) in enumerate(zip(things[:3], SPOTS)):
            if HOOK:
                HOOK.caption = f"Job {job + 1}/3: the {spec['kind']} to its spot"
            bot.say(f"job {job + 1}/3: the {spec['kind']} to its spot")
            body = data.body(spec["name"])
            why = ""
            if body.xpos[2] < -0.1:
                why = "it fell off the table earlier"
            elif objects.grasp_plan(spec)[0] is None:
                why = "too wide"
            if not why:
                at = body.xpos.copy()
                m = fresh_map(model, data, camera, [bot.head_pan_towards(data, at[0], at[1]) + a for a in np.radians((0, -40, 40))], 0.15)
                avoid.forget(m, at[0], at[1], 0.04)
                if avoid.go(model, data, m, at[0], at[1]) is None:
                    why = "no free way to the thing"
            if not why:
                ok, w = objects.pick_thing(model, data, spec)
                if ok:
                    objects.carry_pose(model, data, spec)
                    bot.step(model, data, 0.3)
                if not (ok and body.xpos[2] - at[2] > 0.02):
                    why = w or "not lifted"
                    bot.grip(model, data, bot.TRAVEL_OPEN, 0.3)
                    bot.move_arm(model, data, bot.FOLD, 0.9)
            if not why:
                m = fresh_map(model, data, camera, [bot.head_pan_towards(data, goal[0], goal[1]) + a for a in np.radians((0, -40, 40))], 0.25)
                if avoid.go(model, data, m, goal[0], goal[1]) is None:
                    why = "no free way to its spot (still holding it)"
                elif not objects.put_down(model, data, spec, goal[0], goal[1]):
                    why = "spot out of reach"
                else:
                    bot.park(model, data)
                    bot.step(model, data, 0.6)
                    offset = math.hypot(body.xpos[0] - goal[0], body.xpos[1] - goal[1])
                    if body.xpos[2] < -0.1:
                        why = "dropped off the table"
                    elif offset > 0.03:
                        why = f"put down {offset * 1000:.0f} mm off"
                    elif spec["shape"] == "cyl" and not spec.get("lying") and abs(body.xpos[2] - at[2]) > 0.004:
                        why = "put down but fell over"
                if "holding" in why or "reach" in why:              # set it down where the robot stands, to go on
                    bx, by, h = bot.base_pose(data)
                    objects.put_down(model, data, spec, bx + bot.REACH[0] * math.cos(h) + bot.REACH[1] * math.sin(h), by + bot.REACH[0] * math.sin(h) - bot.REACH[1] * math.cos(h))
                    bot.move_arm(model, data, bot.FOLD, 0.9)
            out["jobs"].append(why)
            if data.body("base").xpos[2] < -0.05 or bot.base_tilt_deg(data) > 25:
                out["robot_off"] = True
                break
    finally:
        bot.STEP_HOOK = None
    out["time"] = data.time - t0
    for t in things[3:]:
        p = data.body(t["name"]).xpos
        off = p[2] < -0.1
        out["off"] += bool(off)
        moved = math.hypot(p[0] - start[t["name"]][0], p[1] - start[t["name"]][1])
        out["pushed"] += bool(not off and moved > 0.005)
        out["moved"] = max(out["moved"], 0.0 if off else moved)
        out["fell"] += bool(not off and abs(p[2] - start[t["name"]][2]) > 0.004)
    return out


if __name__ == "__main__":
    rng = random.Random(SEED)
    done = total = 0
    rows = []
    whys = {}
    for n in range(scenes):
        things = scene(rng)
        r = one(things)
        rows.append(r)
        ok = sum(1 for w in r["jobs"] if not w)
        done, total = done + ok, total + 3
        for spec, w in zip(things, r["jobs"]):
            if w:
                whys.setdefault(w if "mm off" not in w else "put down more than 30 mm off", []).append(spec["kind"])
        print(f"scene {n:2d} | " + " | ".join(f"{t['kind']:12} {'ok' if not w else 'FAIL: ' + w}" for t, w in zip(things, r["jobs"]))
              + f" | others pushed {r['pushed']} over {r['fell']} off-table {r['off']} most moved {r['moved'] * 1000:4.1f} mm | edge {r['edge'] * 1000:4.0f} mm | {r['time']:3.0f} s"
              + (" | ROBOT FELL" if r["robot_off"] else ""), flush=True)
    print(f"\nphone {bot.MASS['phone'] * 1000:.0f} g; table {100 * (TABLE[1] - TABLE[0]):.0f} x {100 * (TABLE[3] - TABLE[2]):.0f} cm; {COUNT} things {GAP * 100:.0f} cm or more apart")
    print(f"jobs done {done}/{total}; scenes with all three done {sum(1 for r in rows if len(r['jobs']) == 3 and not any(r['jobs']))}/{scenes}")
    print(f"other things: pushed {sum(r['pushed'] for r in rows)}, knocked over {sum(r['fell'] for r in rows)}, fell off the table {sum(r['off'] for r in rows)} "
          f"(of {(COUNT - 3) * scenes}); most moved {max(r['moved'] for r in rows) * 1000:.1f} mm; robot fell {sum(r['robot_off'] for r in rows)}/{scenes}")
    print(f"closest a wheel or caster came to an edge: {min(r['edge'] for r in rows) * 1000:.0f} mm; time per scene mean {np.mean([r['time'] for r in rows]):.0f} s")
    for w, kinds in sorted(whys.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(kinds)} x {w}: {', '.join(kinds)}")
