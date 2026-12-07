#!/usr/bin/env python3
"""Can the robot pick up everyday desk things, carry them and put them down
without tipping? Gravity, weights, friction and motor strengths are simulated.

  .venv/bin/python sim/test_objects.py [runs per thing] [weights]

Per thing (sim/objects.py), `runs` random places and turns, 30-55 cm away:
  drive there -> pick from above (true position; fingers turned across the
  thing) -> lift -> carry while turning and driving 32-45 cm -> put down.
Reported: picked (off the desk after the lift), carried (still held after the
drive), put down within 3 cm of the goal and not fallen over, the most the
base leaned, and the most the lift / elbow / wrist motors had to push.
"weights": the small bottle made heavier step by step, to find the weight at
which the pick, the carry or the balance fails.
Not simulated: soft or bendy things, the vision (true positions are used),
finger pads' real friction (1.5 assumed), grip force is 3 N per finger.
"""
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import objects
import robot_v3 as bot

bot.set_parts("prototype")
args = sys.argv[1:]
runs = int(args[0]) if args and args[0].isdigit() else 5
MOTORS = ("arm_lift", "arm_elbow", "arm_wrist")
LIMIT = {"arm_lift": 1.91, "arm_elbow": 1.91, "arm_wrist": 0.23}        # stall torque of the bought servos, N.m


def one(spec, goal, seed_note=""):
    """One whole task. Returns dict."""
    model, data = bot.build([spec], nod=math.radians(50))
    out = {"picked": False, "carried": False, "placed": False, "why": "", "lean": 0.0, **{m: 0.0 for m in MOTORS}}
    body = data.body(spec["name"])

    def hook(m, d):
        out["lean"] = max(out["lean"], bot.base_tilt_deg(d))
        for name in MOTORS:
            out[name] = max(out[name], abs(float(d.actuator(name).force[0])))
    bot.STEP_HOOK = hook
    try:
        bot.step(model, data, 0.5)
        plan, why = objects.grasp_plan(spec)
        if plan is None:
            out["why"] = why
            return out
        grip_z = plan[1]
        start = body.xpos.copy()
        bot.go_near(model, data, start[0], start[1])
        ok, why = objects.pick_thing(model, data, spec)
        if not ok:
            out["why"] = why
            return out
        carry = bot.arm_angles(*bot.CARRY_AT, grip_z + 0.05)
        roll = data.actuator("arm_roll").ctrl[0]
        carry[4] = carry[0] + (roll - data.actuator("arm_pan").ctrl[0])          # keep the fingers' turn
        bot.move_arm(model, data, carry, 0.9)
        bot.step(model, data, 0.5)
        out["picked"] = bool(body.xpos[2] - start[2] > 0.02)
        if not out["picked"]:
            out["why"] = "slipped out or pushed away at the pick"
            return out
        bot.go_near(model, data, goal[0], goal[1])
        bot.step(model, data, 0.3)
        out["carried"] = bool(body.xpos[2] - start[2] > 0.02 and np.linalg.norm(body.xpos - data.site("grip").xpos) < 0.08)
        if not out["carried"]:
            out["why"] = "dropped while driving"
            return out
        bx, by = bot.to_base_frame(data, goal[0], goal[1])
        high, low = bot.arm_angles(bx, by, grip_z + 0.04), bot.arm_angles(bx, by, grip_z + 0.003)
        if high is None or low is None:
            out["why"] = "put-down spot out of reach"
            return out
        for q, seconds in ((high, 1.0), (low, 0.8)):
            q[4] = q[0] + (roll - data.actuator("arm_pan").ctrl[0])
            bot.move_arm(model, data, q, seconds)
        bot.grip(model, data, bot.TRAVEL_OPEN, 0.5)
        high[4] = low[4]
        bot.move_arm(model, data, high, 0.8)
        bot.step(model, data, 1.0)
        off = math.hypot(body.xpos[0] - goal[0], body.xpos[1] - goal[1])
        upright = abs(body.xpos[2] - start[2]) < 0.004                           # same height as at the start = not fallen over
        out["placed"] = bool(off < 0.03 and upright)
        if not out["placed"]:
            out["why"] = f"put down {off * 1000:.0f} mm off" + ("" if upright else ", fell over")
        return out
    finally:
        bot.STEP_HOOK = None


def scene(rng):
    dist, ang = rng.uniform(0.30, 0.55), rng.uniform(-0.8, 0.8)
    x, y = dist * math.cos(ang), dist * math.sin(ang)
    away, turn = rng.uniform(0.32, 0.45), rng.uniform(1.2, 2.6) * rng.choice((-1, 1))     # put-down spot: 32-45 cm on, off to a side or back
    # (a goal nearer than the robot's own standing distance makes bot.go_near circle on the spot: a known limit of that helper)
    return x, y, rng.uniform(0, math.pi), (x + away * math.cos(ang + turn), y + away * math.sin(ang + turn))


def table(rows):
    print(f"{'thing':16} {'weight':>7} {'picked':>7} {'carried':>8} {'put down':>9} {'lean max':>9} {'lift':>6} {'elbow':>6} {'wrist':>6}   notes")
    for label, grams, rs, note in rows:
        n = len(rs)
        if rs and rs[0]["why"] and not any(r["picked"] for r in rs) and "wide" in rs[0]["why"]:
            print(f"{label:16} {grams:5.0f} g {'CANNOT:':>7} {rs[0]['why']}")
            continue
        peak = {m: max(r[m] for r in rs) for m in MOTORS}
        whys = sorted({r["why"] for r in rs if r["why"]})
        print(f"{label:16} {grams:5.0f} g {sum(r['picked'] for r in rs):>4}/{n} {sum(r['carried'] for r in rs):>5}/{n} {sum(r['placed'] for r in rs):>6}/{n} "
              f"{max(r['lean'] for r in rs):7.1f} d {peak['arm_lift']:6.2f} {peak['arm_elbow']:6.2f} {peak['arm_wrist']:6.2f}   {note}{'; '.join(whys)}")


if "weights" in args:
    print("small bottle (30 mm wide, 80 mm tall) made heavier; motor columns in N.m (servo stall: lift/elbow 1.91, wrist 0.23)")
    rows = []
    for grams in (45, 80, 120, 160, 200, 250, 300, 400):
        rng = random.Random(5)
        rs = []
        for n in range(runs):
            x, y, yaw, goal = scene(rng)
            spec = dict(objects.thing("small bottle", x, y, yaw), mass=grams / 1000)
            rs.append(one(spec, goal))
        rows.append((f"bottle {grams} g", grams, rs, ""))
    table(rows)
else:
    rows = []
    for kind in objects.THINGS:
        rng = random.Random(11)
        rs = []
        for n in range(runs):
            x, y, yaw, goal = scene(rng)
            rs.append(one(objects.thing(kind, x, y, yaw), goal))
        rows.append((kind, objects.THINGS[kind]["mass"] * 1000, rs, ""))
    print(f"{runs} runs per thing; motor columns = most torque needed, N.m (servo stall: lift and elbow 1.91, wrist 0.23)")
    table(rows)
    done = [r for _, _, rs, _ in rows for r in rs if "wide" not in r["why"]]
    print(f"\nall things the gripper can span: picked {sum(r['picked'] for r in done)}/{len(done)}, carried {sum(r['carried'] for r in done)}/{len(done)}, "
          f"put down {sum(r['placed'] for r in done)}/{len(done)}; most lean {max(r['lean'] for r in done):.1f} deg")
