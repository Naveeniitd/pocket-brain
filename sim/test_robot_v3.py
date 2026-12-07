#!/usr/bin/env python3
"""Measurements on the moving concept-v3 robot (sim/robot_v3.py).

  .venv/bin/python sim/test_robot_v3.py [part ...]     parts: reach torque tip view drive pick
                                                        (no part = all)

All positions given to the robot are TRUE positions from the simulator: this
tests the body (reach, strength, balance, view), not perception.
"""
import math
import os
import random
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_v3 as bot

parts = sys.argv[1:] or ["reach", "torque", "tip", "view", "drive", "pick"]
GRASP_Z, ABOVE = 0.014, 0.06
BODY_CLEAR = 0.064 + 0.028          # base radius + half the open gripper + a little
# Small servos that fit this arm (stall / rated torque in N.m, from seller pages)
SERVOS = {"SCS0009 (2.3 kg.cm)": (0.226, 0.074), "STS3032 (4.5 kg.cm)": (0.441, 0.147),
          "STS3215 at 7.4 V (19.5 kg.cm)": (1.91, 0.64)}


def reachable(x, y):
    """Can the arm grasp at desk point (x, y) in the base frame, and lift it?"""
    if math.hypot(x, y) < BODY_CLEAR:
        return None
    low, high = bot.arm_angles(x, y, GRASP_Z), bot.arm_angles(x, y, ABOVE)
    return low if low is not None and high is not None else None


GRID = [(round(x, 3), round(y, 3)) for x in np.arange(-0.12, 0.30, 0.01) for y in np.arange(-0.30, 0.18, 0.01)]
REACH = [p for p in GRID if reachable(*p) is not None]
FRONT = [p for p in REACH if p[0] > 0.02]
ROW = min({p[1] for p in REACH}, key=lambda y: abs(y - bot.SHOULDER[1]))      # grid row nearest the shoulder's line

if "reach" in parts:
    print("== REACH (grasp 14 mm above the desk, hand pointing down) ==")
    xs, ys = [p[0] for p in REACH], [p[1] for p in REACH]
    print(f"area the arm can pick from: {len(REACH)} cm2 in total, {len(FRONT)} cm2 in front of the robot")
    print(f"  forwards: x from {min(xs) * 100:.0f} to {max(xs) * 100:.0f} cm from the robot's centre; "
          f"sideways: y from {min(ys) * 100:.0f} to {max(ys) * 100:.0f} cm (arm is on the right, y = {bot.SHOULDER[1] * 100:.1f})")
    line = sorted(p[0] for p in REACH if abs(p[1] - ROW) < 1e-6 and p[0] > 0)
    print(f"  straight ahead of the shoulder (row y = {ROW * 100:.0f} cm): {line[0] * 100:.0f} to {line[-1] * 100:.0f} cm "
          f"= {(line[0] - 0.064) * 100:.0f} to {(line[-1] - 0.064) * 100:.0f} cm beyond the base's front edge")
    mid = sorted(p[0] for p in REACH if p[1] == 0.0 and p[0] > 0)
    print(f"  on the robot's centre line: {mid[0] * 100:.0f} to {mid[-1] * 100:.0f} cm" if mid else "  centre line: none")
    rng = random.Random(1)
    errs = []
    model, data = bot.build()
    bot.step(model, data, 0.5)
    for x, y in rng.sample(FRONT, 20):
        bot.move_arm(model, data, bot.arm_angles(x, y, ABOVE), 0.8, 0.1)
        bot.move_arm(model, data, bot.arm_angles(x, y, GRASP_Z), 0.6, 0.5)
        bx, by = bot.to_base_frame(data, *data.site("grip").xpos[:2])
        errs.append(1000 * math.dist((bx, by, data.site("grip").xpos[2]), (x, y, GRASP_Z)))
    print(f"  moving there in physics, 20 random spots: error median {np.median(errs):.1f} mm, worst {max(errs):.1f} mm "
          f"(the arm sags a little under its own weight)")

if "torque" in parts:
    print("\n== MOTOR STRENGTH NEEDED (holding still; N.m) ==")
    for payload in (0.0, 0.030, 0.060):
        peak = np.zeros(5)
        model, data = bot.build(payload=payload)
        bot.step(model, data, 0.3)
        for x, y in FRONT[::6]:
            for z in (GRASP_Z, ABOVE):
                bot.move_arm(model, data, bot.arm_angles(x, y, z), 0.5, 0.4)
                peak = np.maximum(peak, np.abs(data.actuator_force[4:9]))
        bot.move_arm(model, data, [0, 0, 0, 0, 0], 0.6, 0.6)             # stretched straight out, level
        flat = np.abs(data.actuator_force[4:9])
        print(f"holding {payload * 1000:.0f} g: over the pick area  lift {peak[1]:.3f}  elbow {peak[2]:.3f}  wrist {peak[3]:.3f}"
              f"   | arm straight out: lift {flat[1]:.3f}  elbow {flat[2]:.3f}  wrist {flat[3]:.3f}")
    for name, (stall, rated) in SERVOS.items():
        print(f"  {name}: stall {stall:.2f}, rated {rated:.2f}")
    print(f"head nod (phone 199 g, hinge at the phone's {bot.DESIGN['hinge']}):")
    model, data = bot.build()
    bot.step(model, data, 0.3)
    for deg in (0, 25, 45, 60, 75):
        bot.head(model, data, nod=math.radians(deg), seconds=0.5, settle=0.5)
        print(f"  nod {deg:2d} deg: {abs(data.actuator_force[3]):.3f} N.m")

DESIGNS = [("as drawn: hinge at the phone's foot, wheels at the sides", "foot", "middle"),
           ("hinge through the phone's middle, wheels at the sides", "middle", "middle"),
           ("hinge through the phone's middle, wheels at the back", "middle", "back")]
FAR = max((p for p in FRONT if abs(p[1] - ROW) < 1e-6), key=lambda p: p[0])
SIDE = min((p for p in REACH if abs(p[0]) < 0.005), key=lambda p: p[1])
POSES = [("arm folded", bot.FOLD), ("carrying, 13 cm ahead", bot.arm_angles(bot.REACH[0], -bot.REACH[1], ABOVE)),
         ("reaching farthest ahead", bot.arm_angles(*FAR, ABOVE)),
         ("reaching farthest right", bot.arm_angles(*SIDE, ABOVE)),
         ("arm straight out ahead, level", np.zeros(5))]

if "tip" in parts:
    print("\n== BALANCE (from the model's weights; standing still) ==")
    print("margin = how far the centre of weight is inside the edge of the wheels-and-casters outline;")
    print("load = weight in the gripper that would tip the robot")
    for label, hinge, wheel_place in DESIGNS:
        bot.set_design(hinge, wheel_place)
        print(f"-- {label}")
        for nod_deg in (0, 55):
            row = []
            for pose, q in POSES:
                model, data = bot.build(arm=np.array(q, float), nod=math.radians(nod_deg))
                grip_at = bot.to_base_frame(data, *data.site("grip").xpos[:2])
                margin, load = bot.balance(model, data, grip_at)
                row.append(f"{pose}: {margin:.0f} mm" + ("" if load is None else f", tips at {load:.0f} g"))
            print(f"   head nodded {nod_deg:2d} deg | " + " | ".join(row))
    bot.set_design("middle", "back")

    print("check in moving physics (hinge middle, wheels back), reaching farthest ahead, head nodded 55 deg:")
    model, data = bot.build(arm=np.array(POSES[2][1]), nod=math.radians(55))
    predicted = bot.balance(model, data, bot.to_base_frame(data, *data.site("grip").xpos[:2]))[1]
    for grams in (predicted * 0.8, predicted * 1.2):
        model, data = bot.build(payload=grams / 1000, arm=np.array(POSES[2][1]), nod=math.radians(55))
        model.actuator_forcerange[4:9] = [-20, 20]                       # arm held rigid for this check
        model.actuator_gainprm[4:9, 0], model.actuator_biasprm[4:9, 1] = 400, -400
        bot.step(model, data, 1.5)
        print(f"  {grams:.0f} g (predicted limit {predicted:.0f} g): leans {bot.base_tilt_deg(data):.1f} deg")

    print("sudden stop from driving (wheels locked at once), head nodded 55 deg:")
    for label, q, payload in (("arm folded", bot.FOLD, 0.0), ("carrying 30 g, 13 cm ahead", POSES[1][1], 0.030)):
        for direction in (1, -1):
            for speed in (0.10, 0.20, 0.30):
                model, data = bot.build(payload=payload, arm=np.array(q, float), nod=math.radians(55))
                bot.step(model, data, 0.5)
                bot.wheels(data, direction * speed / bot.WHEEL_R, direction * speed / bot.WHEEL_R)
                bot.step(model, data, 1.5)
                reached = float(np.linalg.norm(data.body("base").cvel[3:5]))
                bot.wheels(data, 0, 0)
                worst = 0.0
                for _ in range(500):
                    mujoco.mj_step(model, data)
                    worst = max(worst, bot.base_tilt_deg(data))
                print(f"  {label}, {'forwards' if direction > 0 else 'backwards'} at {reached:.2f} m/s: leans at most {worst:.1f} deg"
                      + ("  FELL" if bot.base_tilt_deg(data) > 5 else ""))

if "view" in parts:
    print("\n== WHAT THE PHONE SEES (upright picture 3:4, 69 deg tall) ==")
    half_v = math.radians(bot.FOVY / 2)
    half_h = math.atan(math.tan(half_v) * bot.PHONE_W / bot.PHONE_H)
    renderer = mujoco.Renderer(bot.build()[0], bot.PHONE_H // 4, bot.PHONE_W // 4)
    renderer.enable_segmentation_rendering()

    def robot_share(model, data):
        renderer.update_scene(data, camera="phone")
        seg = renderer.render()[:, :, 0]
        return 100 * np.isin(seg, [g for g in range(model.ngeom) if model.geom_bodyid[g] != 0]).mean()

    def in_view(data, points):
        cam = data.camera("phone")
        pos, rot = cam.xpos, cam.xmat.reshape(3, 3)
        seen = 0
        for x, y in points:
            p = rot.T @ (np.array([x, y, 0.0125]) - pos)             # camera frame: x right, y up, -z forward
            seen += p[2] < 0 and abs(p[0] / -p[2]) < math.tan(half_h) * 0.95 and abs(p[1] / -p[2]) < math.tan(half_v) * 0.95
        return 100 * seen / len(points)

    for label, hinge in (("hinge at the phone's foot (as drawn)", "foot"), ("hinge through the phone's middle", "middle")):
        bot.set_design(hinge, "back")
        print(f"-- {label}; pick area = the {len(FRONT)} cm2 in front that the arm can reach")
        for deg in (25, 40, 55, 70):
            out = []
            for pan_deg in (0, -30):
                model, data = bot.build(nod=math.radians(deg), pan=math.radians(pan_deg))
                out.append(f"{in_view(data, FRONT):.0f}%")
                if pan_deg == 0:
                    pos = data.camera("phone").xpos.copy()
                    down, up = math.radians(deg) + half_v, half_v - math.radians(deg)
                    near = "right below the lens" if down >= math.pi / 2 else f"{(pos[0] + pos[2] / math.tan(down)) * 100:.0f} cm ahead"
                    far_txt = "the horizon" if up >= 0 else f"{(pos[0] + pos[2] / math.tan(-up)) * 100:.0f} cm"
                    own = robot_share(model, data)
            print(f"   nod {deg}: lens {pos[2] * 100:.0f} cm up, {pos[0] * 100:.0f} cm ahead of centre; desk seen from {near} to {far_txt}; "
                  f"pick area in view {out[0]} looking ahead, {out[1]} turned 30 deg to the arm's side; own body fills {own:.0f}%")
    bot.set_design("middle", "back")
    for deg in (45, 55):
        covered = set()
        for pan_deg in range(-90, 61, 15):
            model, data = bot.build(nod=math.radians(deg), pan=math.radians(pan_deg))
            cam = data.camera("phone")
            pos, rot = cam.xpos, cam.xmat.reshape(3, 3)
            for x, y in FRONT:
                p = rot.T @ (np.array([x, y, 0.0125]) - pos)
                if p[2] < 0 and abs(p[0] / -p[2]) < math.tan(half_h) * 0.95 and abs(p[1] / -p[2]) < math.tan(half_v) * 0.95:
                    covered.add((x, y))
        print(f"head turning from 90 deg right to 60 deg left at nod {deg}: {100 * len(covered) / len(FRONT):.0f}% of the pick area seen at some angle")
    for deg in (55, 70):
        model, data = bot.build(arm=bot.arm_angles(bot.REACH[0], -bot.REACH[1], GRASP_Z), nod=math.radians(deg))
        print(f"while the arm is picking 13 cm ahead (nod {deg}): robot + arm fill {robot_share(model, data):.0f}% of the picture")

if "drive" in parts:
    print("\n== DRIVING (true pose used for steering) ==")
    model, data = bot.build(nod=math.radians(45))
    bot.step(model, data, 0.5)
    bot.wheels(data, 0.12 / bot.WHEEL_R, 0.12 / bot.WHEEL_R)
    bot.step(model, data, 2.5)
    x0 = bot.base_pose(data)[0]
    bot.step(model, data, 1.0)
    x, y, heading = bot.base_pose(data)
    print(f"asked for 0.12 m/s straight: got {(x - x0):.3f} m/s; after 3.5 s drifted {abs(y) * 1000:.1f} mm sideways, "
          f"{abs(math.degrees(heading)):.2f} deg off; wheel motor torque {abs(data.actuator_force[0]):.4f} N.m")
    bot.wheels(data, 0, 0)
    bot.step(model, data, 0.5)
    errs = []
    for gx, gy in ((0.6, 0.2), (0.3, -0.3), (0.0, 0.0)):
        ok = bot.drive_to(model, data, gx, gy)
        px, py, _ = bot.axle_pose(data)
        errs.append(1000 * math.hypot(px - gx, py - gy))
    print(f"drive to three points in turn: stopped {', '.join(f'{e:.1f}' for e in errs)} mm from each; lean at the end {bot.base_tilt_deg(data):.2f} deg")
    bot.turn_to(model, data, math.pi / 2)
    print(f"turn on the spot to 90 deg: at {math.degrees(bot.base_pose(data)[2]):.1f} deg")

if "pick" in parts:
    print("\n== PICKING (true block position) ==")
    rng = random.Random(2)
    wins = 0
    for n in range(20):
        x, y = rng.choice(FRONT)
        model, data = bot.build([{"name": "block", "colour": "red", "x": x, "y": y}])
        bot.step(model, data, 0.4)
        z0 = data.body("block").xpos[2]
        bot.pick(model, data, x, y)
        bot.step(model, data, 1.0)
        lifted = data.body("block").xpos[2] - z0
        wins += lifted > 0.03
        if lifted <= 0.03:
            print(f"  run {n}: block at ({x * 100:.0f}, {y * 100:.0f}) cm lifted only {lifted * 1000:.0f} mm")
    print(f"standing still, block somewhere in the front pick area: {wins}/20 lifted")

    wins = moved = 0
    for n in range(20):
        dist, ang = rng.uniform(0.30, 0.60), rng.uniform(-1.0, 1.0)
        x, y = dist * math.cos(ang), dist * math.sin(ang)
        tx, ty = rng.uniform(-0.2, 0.2), rng.uniform(-0.45, -0.25)          # where to put it down
        model, data = bot.build([{"name": "block", "colour": "blue", "x": x, "y": y}], nod=math.radians(50))
        bot.step(model, data, 0.4)
        ok, held = True, False
        for goal, act in (((x, y), "pick"), ((tx, ty), "place")):
            bx, by, _ = bot.axle_pose(data)
            gap = math.hypot(goal[0] - bx, goal[1] - by)
            ahead = bot.REACH[0] + (bot.WHEEL_BACK if bot.DESIGN["wheels"] == "back" else 0.0)
            stand = math.hypot(ahead, bot.REACH[1])                 # block ends REACH from the centre: 13 cm ahead, in front of the shoulder
            bot.drive_to(model, data, bx + (goal[0] - bx) * (gap - stand) / gap, by + (goal[1] - by) * (gap - stand) / gap)
            bx, by, _ = bot.axle_pose(data)
            bot.turn_to(model, data, math.atan2(goal[1] - by, goal[0] - bx) + math.atan2(bot.REACH[1], ahead))
            if act == "pick":
                z0 = data.body("block").xpos[2]
                ok = bot.pick(model, data, x, y)
                bot.move_arm(model, data, bot.arm_angles(bot.CARRY_AT[0] - 0.01, bot.CARRY_AT[1], 0.07), 0.8)       # carry close to the body
                held = data.body("block").xpos[2] - z0 > 0.03
            else:
                ok = ok and bot.place(model, data, *goal)
        bot.step(model, data, 0.8)
        bp = data.body("block").xpos
        off = 1000 * math.hypot(bp[0] - tx, bp[1] - ty)
        wins += held
        moved += held and off < 20 and bp[2] < 0.02
        if not (held and off < 20):
            print(f"  run {n}: held={held} reach_ok={ok} ended {off:.0f} mm from the goal, lean {bot.base_tilt_deg(data):.1f} deg")
    print(f"drive 30-60 cm to a block, pick, carry, drive and put down: picked {wins}/20, put down within 2 cm {moved}/20")
