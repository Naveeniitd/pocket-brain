#!/usr/bin/env python3
"""Does anything on the robot run into anything else? Checked on the frame's
real shapes (cad/frame_parts.py) carried by the simulated robot.

  .venv/bin/python sim/test_frame_clear.py

Every pair of different parts is measured, except pairs that are meant to
touch (a servo and the part that holds it, a wheel and its plate notch...).
Four sweeps:
  still      everything at rest (parts fixed to the same body)
  head       every head turn, nods in use (0..60 any turn; back to -63 only
             when turned round), arm parked
  arm        how far lift and elbow can travel before the arm's own parts meet
  work       the arm at pick poses 8-22 cm ahead (low and 6 cm up),
             head looking at the spot (nod 55, and the front-camera look)
Holes are not modelled, so a part passing through a hole in a part it is not
mated to would show as a hit. Worse than -0.1 mm counts as a hit.
"""
import itertools
import math
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_v3 as bot

bot.set_parts("prototype")
import frame_parts

model, data = bot.build()
bot.step(model, data, 0.3)
names = {v: k for k, v in bot.FRAME_NAMES.items()}
EXTRA = {"phone": "phone", "p_mount": "mount", "wheel_l": "wheel_l", "wheel_r": "wheel_r", "caster_f": "caster", "caster_b": "caster",
         "finger_l": "hand", "finger_r": "hand", "p_servo_roll": "hand", "p_servo_grip": "hand", "p_regulator": "regulator", "p_buzzer": "buzzer"}
mates = {frozenset(p) for p in (("phone", "head_cradle"), ("mount", "head_cradle"), ("mount", "phone"), ("wheel_l", "plate_low"),
                                ("wheel_r", "plate_low"), ("caster", "plate_low"), ("wheel_l", "motor_l"), ("wheel_r", "motor_r"),
                                ("regulator", "plate_low"), ("buzzer", "plate_low"), ("hand", "servo_wrist"), ("hand", "forearm"))}
for name, spec in frame_parts.bought().items():
    for other in spec["mates"]:
        mates.add(frozenset((name, other)))
part_of = {}
for g in range(model.ngeom):
    n = model.geom(g).name
    part = names.get(n) or EXTRA.get(n) or (n[2:n.rindex("_")] if n.startswith("f_") else None)
    if part:
        part_of[g] = part
geoms = sorted(part_of)
body_of = {g: model.geom_bodyid[g] for g in geoms}
pairs_all = [(a, b) for a, b in itertools.combinations(geoms, 2)
             if part_of[a] != part_of[b] and frozenset((part_of[a], part_of[b])) not in mates]
moving = [p for p in pairs_all if body_of[p[0]] != body_of[p[1]]]
still = [p for p in pairs_all if body_of[p[0]] == body_of[p[1]]]
q = {n: model.joint(n).qposadr[0] for n in ("head_pan", "head_nod", *bot.ARM)}
worst = {}


def pose(head=None, arm=None):
    if head is not None:
        data.qpos[q["head_pan"]], data.qpos[q["head_nod"]] = head
    if arm is not None:
        for n, v in zip(bot.ARM, arm):
            data.qpos[q[n]] = v
    mujoco.mj_kinematics(model, data)


def measure(sweep, pairs, label):
    for a, b in pairs:
        d = mujoco.mj_geomDistance(model, data, a, b, 0.004, None)
        if d < 0.004:
            key = (sweep, *sorted((part_of[a], part_of[b])))
            if key not in worst or d < worst[key][0]:
                worst[key] = (d, label)


pose((0, 0), bot.FOLD)
measure("still", still, "at rest")
head_poses = [(math.radians(p), math.radians(n)) for p in range(-189, 190, 9) for n in range(-63, 61, 7)
              if n >= 0 or abs(p) >= 126]
for pan, nod in head_poses:
    pose((pan, nod), bot.FOLD)
    measure("head", moving, f"head turn {math.degrees(pan):+.0f}, nod {math.degrees(nod):+.0f}, arm parked")
# how far can lift and elbow go before the arm's own parts meet? (one joint at a time)
chain = [p for p in moving if not ({part_of[p[0]], part_of[p[1]]} & {"phone", "mount", "head_yoke", "head_cradle", "servo_nod"})]
def free_until(joint, values, others):
    last = None
    for v in values:
        arm = dict(others); arm[joint] = v
        pose((0, 0), [arm[n] for n in bot.ARM])
        hit = [(mujoco.mj_geomDistance(model, data, a, b, 0.004, None), part_of[a], part_of[b]) for a, b in chain]
        bad = min(hit)
        if bad[0] < -0.0001:
            return last, f"{bad[1]} meets {bad[2]}"
        last = v
    return last, "free to the end"
rest = {"arm_pan": 0.0, "arm_lift": -0.6, "arm_elbow": 0.6, "arm_wrist": 0.9, "arm_roll": 0.0}
limits = []
for apan in (-1.5, -0.75, 0.0, 0.75):
    r = dict(rest, arm_pan=apan)
    limits.append((f"arm turn {apan:+.2f}: lift down", *free_until("arm_lift", np.arange(-0.6, bot.LIMITS["arm_lift"][1] + 0.01, 0.05), r)))
    limits.append((f"arm turn {apan:+.2f}: lift up/back", *free_until("arm_lift", np.arange(-0.6, bot.LIMITS["arm_lift"][0] - 0.01, -0.05), r)))
limits.append(("elbow fold (lift -1.0)", *free_until("arm_elbow", np.arange(0.0, bot.LIMITS["arm_elbow"][1] + 0.01, 0.05), dict(rest, arm_lift=-1.0))))
reach, used, spots = 0, {"lift": [9, -9], "elbow": [9, -9], "turn": [9, -9]}, {}
XS, YS = np.arange(0.08, 0.221, 0.02), np.arange(-0.18, 0.061, 0.02)
for x in XS:
    for y in YS:
        for z in (0.014, 0.074):
            angles = bot.arm_angles(x, y, z)
            if angles is None:
                continue
            reach += 1
            for k, v in (("turn", angles[0]), ("lift", angles[1]), ("elbow", angles[2])):
                used[k] = [min(used[k][0], v), max(used[k][1], v)]
            toward = math.atan2(y - bot.HEAD_AT[1], x - bot.HEAD_AT[0])
            for tag, head in (("B", (toward, math.radians(55))), ("F", (toward + math.pi, math.radians(-55))), ("U", (0.0, 0.0))):
                pose(head, angles)
                before = {k: v[0] for k, v in worst.items()}
                measure("work", moving, f"pick spot {x * 100:.0f} cm ahead, {-y * 100:.0f} right, {z * 1000:.0f} mm up, head {math.degrees(head[0]):+.0f}/{math.degrees(head[1]):+.0f}")
                gap = min(mujoco.mj_geomDistance(model, data, a, b, 0.004, None) for a, b in moving)
                spots.setdefault((round(float(x), 2), round(float(y), 2)), set())
                if gap < -0.0001:
                    spots[(round(float(x), 2), round(float(y), 2))].add(tag)
print("pick spots, robot seen from above (front of the robot is up; columns: left ... right, cm):")
print("  ahead  " + " ".join(f"{-y * 100:+4.0f}" for y in YS[::-1]))
for x in XS[::-1]:
    row = []
    for y in YS[::-1]:
        hit = spots.get((round(float(x), 2), round(float(y), 2)))
        row.append("  . " if hit is None else "  ok" if not hit else f"{''.join(sorted(hit)):>4}")
    print(f"  {x * 100:4.0f}   " + " ".join(row))
print("  ok = clear with every head pose tried; B = hit with the back-camera look, F = with the front-camera look, U = with the head upright; . = out of reach")
print("joint travel before the arm's own parts meet:")
for label, value, why in limits:
    print(f"  {label}: {value:+.2f} rad ({why})")
print("joint angles the pick poses use (rad): " + ", ".join(f"{k} {v[0]:+.2f}..{v[1]:+.2f}" for k, v in used.items()))
print(f"{len(pairs_all)} pairs of solids; {len(head_poses)} head poses; {reach} reachable pick poses x 3 head poses")
hits = sorted((v[0], k, v[1]) for k, v in worst.items() if v[0] < -0.0001)
near = sorted((v[0], k, v[1]) for k, v in worst.items() if -0.0001 <= v[0] < 0.002)
print(f"\nHITS: {len(hits)}")
for d, (sweep, a, b), label in hits:
    print(f"  [{sweep:5}] {a} into {b}: {-d * 1000:.1f} mm   at {label}")
print(f"\nclose (under 2 mm): {len(near)}")
for d, (sweep, a, b), label in near:
    print(f"  [{sweep:5}] {a} / {b}: {d * 1000:.1f} mm   at {label}")
