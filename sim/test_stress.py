#!/usr/bin/env python3
"""Edge conditions for the robot body: what breaks first, and at what number.

  .venv/bin/python sim/test_stress.py [part ...]      parts: brake slope bump edge shove pick
                                                      (no part = all; about 6 min)

Bought-part weights, CAD frame. All positions are TRUE (this tests the body).
  brake   full speed, then stop / reverse, arm parked and arm out with 45 g: most lean, stopping distance
  slope   desk tilted 3-15 deg in four directions: does it tip or slide (standing, arm out with 45 g)
  bump    drive over a cable (round, 2-6 mm) and up a step (paper pile, 1-5 mm)
  edge    desk ends: with a look-down sensor d mm ahead of the casters, does the robot stop in time
  shove   a push on the phone (someone bumps it): force that tips the robot
          (STRESS_GRIP_MM=60 in the environment tries a wider gripper)
  pick    20 standing picks under each fault: position error, joint zero error, slippery fingers,
          heavier block, tilted desk
A picture of each case's worst moment goes to docs/sim-stress.png.
NOT simulated: cables pulling on the robot, gear backlash under load, motor heating, wheel slip
on dust, bending of printed parts.
"""
import math
import os
import random
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_v3 as bot

bot.set_parts("prototype")
if os.environ.get("STRESS_GRIP_MM"):              # try another gripper opening (mm between the fingers)
    bot.GRIP_OPEN = float(os.environ["STRESS_GRIP_MM"]) / 2000
parts = sys.argv[1:] or ["brake", "slope", "bump", "edge", "shove", "pick"]
SHOTS = []                                    # (caption, picture)
FULL = 12.0                                   # wheel speed limit, rad/s = 0.26 m/s
CARRY = bot.arm_angles(*bot.CARRY_AT, 0.09)
def farthest(points):
    for x, y in points:
        q = bot.arm_angles(x, y, 0.06)
        if q is not None:
            return q, (x, y)


FAR, FAR_AT = farthest([(x / 100, bot.SHOULDER[1]) for x in range(30, 8, -1)])          # farthest ahead of the shoulder
RIGHT, RIGHT_AT = farthest([(0.02, -y / 100) for y in range(34, 8, -1)]) or (None, (0, 0))   # body B cannot reach sideways      # farthest to the right (weakest side)


def make(blocks=(), edit=None, **kw):
    """bot.build with a change to the scene's XML text."""
    orig = bot.xml
    if edit:
        bot.xml = lambda b=(), payload=0.0: edit(orig(b, payload))
    try:
        return bot.build(blocks, **kw)
    finally:
        bot.xml = orig


def snap(model, data, caption, dist=0.55, az=125, el=-18):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = data.body("base").xpos + np.array([0.03, 0, 0.07])
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    r = mujoco.Renderer(model, 300, 400)
    r.update_scene(data, cam)
    SHOTS.append((caption, r.render().copy()))
    r.close()


def lean_run(model, data, seconds, also=None):
    """Step, return the most lean (deg)."""
    most = 0.0
    for _ in range(int(seconds / 0.01)):
        bot.step(model, data, 0.01)
        most = max(most, bot.base_tilt_deg(data))
        if also:
            also()
    return most


def world_add(text):
    return lambda x: x.replace('<camera name="outside"', text + '<camera name="outside"')


if "brake" in parts:
    print(f"arm 'out ahead' = grip {FAR_AT[0] * 100:.0f} cm ahead of the centre; 'out right' = {-RIGHT_AT[1] * 100:.0f} cm to the right\n")
    print("== BRAKE: full speed 0.26 m/s, then the wheels are told to stop or to reverse ==")
    print(f"{'arm':28} {'move':22} {'most lean':>10} {'stop dist':>10}  result")
    worst = (0, None)
    for arm_name, q, load in (("parked", bot.FOLD, 0.0), ("carrying 45 g close", CARRY, 0.045), ("out ahead + 45 g", FAR, 0.045),
                              ("out right + 45 g", RIGHT, 0.045)):
        if q is None:
            continue
        for move, v0, v1 in (("forward -> stop", FULL, 0), ("back -> stop", -FULL, 0), ("forward -> full back", FULL, -FULL),
                             ("back -> full forward", -FULL, FULL), ("spin -> spin back", None, None)):
            bot.say(f"brake: arm {arm_name}, {move}")
            model, data = bot.build(payload=load, arm=np.array(q, float), nod=math.radians(50))
            bot.step(model, data, 0.3)
            if v0 is None:
                bot.wheels(data, -FULL, FULL)
                lean = lean_run(model, data, 1.0)
                bot.wheels(data, FULL, -FULL)
                x0 = data.body("base").xpos.copy()
                lean = max(lean, lean_run(model, data, 1.0))
            else:
                bot.wheels(data, v0, v0)
                lean = lean_run(model, data, 1.2)
                x0 = data.body("base").xpos.copy()
                bot.wheels(data, v1, v1)
                lean = max(lean, lean_run(model, data, 0.6))
                bot.wheels(data, 0, 0)
                if v1 == 0:
                    lean = max(lean, lean_run(model, data, 0.5))
            stop = np.linalg.norm(data.body("base").xpos[:2] - x0[:2]) * 1000 if v1 == 0 else float("nan")
            fell = bot.base_tilt_deg(data) > 20 or lean > 30
            print(f"{arm_name:28} {move:22} {lean:8.1f} d {stop:8.0f} mm  {'FELL OVER' if fell else 'lifted a wheel or caster' if lean > 3 else 'ok'}")
            if lean > worst[0]:
                worst = (lean, (model, data, f"brake: {arm_name}, {move}: lean {lean:.0f} deg"))
    snap(*worst[1])

if "slope" in parts:
    print("\n== SLOPE: desk tilted, robot standing 3 s (wheels held), head nodded 50 deg ==")
    print(f"{'arm':22} {'downhill is':12} " + " ".join(f"{a:>7d} d" for a in (3, 6, 9, 12, 15)))
    worst = None
    for arm_name, q, load in (("parked", bot.FOLD, 0.0), ("out ahead + 45 g", FAR, 0.045), ("out right + 45 g", RIGHT, 0.045)):
        if q is None:
            continue
        for way, (dx, dy) in (("ahead", (1, 0)), ("behind", (-1, 0)), ("left", (0, 1)), ("right", (0, -1))):
            row = []
            for a in (3, 6, 9, 12, 15):
                model, data = bot.build(payload=load, arm=np.array(q, float), nod=math.radians(50))
                s, c = math.sin(math.radians(a)), math.cos(math.radians(a))
                model.opt.gravity[:] = (9.81 * s * dx, 9.81 * s * dy, -9.81 * c)
                p0 = data.body("base").xpos.copy()
                lean = lean_run(model, data, 3.0)
                slid = np.linalg.norm(data.body("base").xpos[:2] - p0[:2]) * 1000
                word = "TIPS" if lean > 10 else f"slid{slid:3.0f}" if slid > 5 else "ok"
                row.append(f"{word:>9}")
                if word == "TIPS" and worst is None:
                    worst = (model, data, f"slope {a} deg, downhill {way}, arm {arm_name}: tips")
            print(f"{arm_name:22} {way:12} " + " ".join(row))
    if worst:
        snap(*worst)

if "bump" in parts:
    print("\n== BUMP: drive 0.12 m/s over a thing lying across the way (arm carrying 45 g close) ==")
    print(f"{'thing':28} {'crossed':>8} {'most lean':>10}  note")
    shot = None
    for kind, sizes in (("cable (round)", (2, 3, 4, 6)), ("step up (paper pile)", (1, 2, 3, 5)), ("cable, hit at 30 deg", (2, 3, 4))):
        for mm in sizes:
            h = mm / 1000
            if kind.startswith("cable"):
                turn = 0.52 if "30" in kind else 0.0
                thing = (f'<geom type="cylinder" pos="0.16 0 {h / 2}" size="{h / 2} 0.4" euler="1.5708 {turn} 0" '
                         f'contype="1" conaffinity="1" rgba="0.1 0.1 0.1 1" friction="0.8 0.01 0.0001"/>')
            else:
                thing = (f'<geom type="box" pos="0.56 0 {h / 2}" size="0.4 0.4 {h / 2}" contype="1" conaffinity="1" '
                         f'rgba="0.9 0.9 0.85 1" friction="0.6 0.01 0.0001"/>')
            model, data = make(edit=world_add(thing), payload=0.045, arm=np.array(CARRY, float), nod=math.radians(50))
            bot.step(model, data, 0.3)
            bot.wheels(data, 0.12 / bot.WHEEL_R, 0.12 / bot.WHEEL_R)
            lean = lean_run(model, data, 4.0)
            x = data.body("base").xpos[0]
            head = math.degrees(bot.base_pose(data)[2])
            crossed = x > 0.30
            note = ("" if crossed else f"stuck at {x * 100:.0f} cm (casters or wheels stop at it)") + (f" turned {head:+.0f} deg" if abs(head) > 5 else "")
            print(f"{kind + ' ' + str(mm) + ' mm':28} {'yes' if crossed else 'NO':>8} {lean:8.1f} d  {note}")
            if not crossed and shot is None:
                shot = (model, data, f"bump: {kind} {mm} mm stops the robot")
    if shot:
        snap(*shot)

if "edge" in parts:
    print("\n== DESK EDGE: driving straight at the edge; a look-down sensor d mm ahead of the casters stops the wheels ==")
    print("(forward: casters lead; backward: wheels lead, sensor d mm behind the wheels' touch point)")
    desk = lambda x: x.replace('<geom name="desk" type="plane" size="2 2 0.05"', '<geom name="desk" type="box" pos="-0.7 0 -0.05" size="1.0 1.0 0.05"')
    EDGE = 0.30
    shot = None
    for way, lead in (("forward", bot.CASTER_FRONT[0]), ("backward", -bot.WHEEL_BACK)):
        print(f"{way:9} {'speed':>9} " + " ".join(f"d={d:>3} mm" for d in ("none", 5, 10, 20, 30)))
        for speed in (0.06, 0.12, 0.26):
            row = []
            for d in (None, 5, 10, 20, 30):
                model, data = make(edit=desk, payload=0.045, arm=np.array(CARRY, float), nod=math.radians(50))
                if way == "backward":
                    data.joint("base").qpos[3:7] = (0, 0, 0, 1)             # facing away from the edge
                    mujoco.mj_forward(model, data)
                bot.step(model, data, 0.3)
                sign = 1 if way == "forward" else -1
                w = sign * speed / bot.WHEEL_R
                bot.wheels(data, w, w)
                stopped = False
                for _ in range(int(7.0 / 0.004)):
                    bot.step(model, data, 0.004)
                    front = data.body("base").xpos[0] + abs(lead)          # leading touch point, world x (robot drives along +x)
                    if d is not None and not stopped and front + d / 1000 > EDGE:
                        bot.wheels(data, 0, 0)
                        stopped = True
                    if data.body("base").xpos[2] < -0.02:
                        break
                bot.wheels(data, 0, 0)
                bot.step(model, data, 0.5)
                fell = data.body("base").xpos[2] < -0.01 or bot.base_tilt_deg(data) > 10
                left = (EDGE - (data.body("base").xpos[0] + abs(lead))) * 1000
                row.append(f"{'FALLS' if fell else f'{left:+4.0f} mm':>8}")
                if fell and d is None and shot is None:
                    shot = (model, data, f"desk edge, no sensor: falls ({way})")
            print(f"{'':9} {speed:4.2f} m/s " + " ".join(row))
    print("(numbers: how far the leading touch point stopped before the edge; minus = already past it)")
    if shot:
        snap(shot[0], shot[1], shot[2], dist=0.7, el=-8)

if "shove" in parts:
    print("\n== SHOVE: a push on the phone for 0.3 s (head upright, arm parked) ==")
    print(f"{'push towards':14} " + " ".join(f"{f:>5.1f} N" for f in (0.5, 1, 1.5, 2, 3, 4)))
    shot = None
    for way, (fx, fy) in (("behind", (-1, 0)), ("ahead", (1, 0)), ("left", (0, 1)), ("right", (0, -1))):
        row = []
        for f in (0.5, 1, 1.5, 2, 3, 4):
            model, data = bot.build()
            bot.step(model, data, 0.3)
            bid = model.body("head_nod").id
            data.xfrc_applied[bid, :3] = (f * fx, f * fy, 0)
            lean = lean_run(model, data, 0.3)
            data.xfrc_applied[bid, :3] = 0
            lean = max(lean, lean_run(model, data, 1.5))
            fell = bot.base_tilt_deg(data) > 20
            row.append(f"{'FALLS' if fell else f'{lean:4.0f} d':>7}")
            if fell and shot is None:
                shot = (model, data, f"shove {f} N towards {way}: falls")
        print(f"{way:14} " + " ".join(row))
    if shot:
        snap(*shot)

if "pick" in parts:
    print("\n== PICK UNDER FAULTS: 20 standing picks each, block somewhere in the front pick area ==")
    spots = [(round(x, 3), round(y, 3)) for x in np.arange(0.09, 0.22, 0.01) for y in (np.arange(-0.16, 0.03, 0.01) if not hasattr(bot, 'aim') else np.arange(-0.10, 0.11, 0.01))
             if hasattr(bot, 'aim') or (bot.arm_angles(x, y, 0.014) is not None and bot.arm_angles(x, y, 0.06) is not None)]
    real_angles = bot.arm_angles
    shot = None

    def trial(rng, pos_err=0.0, zero_deg=0.0, finger=None, mass=0.020, tilt=0.0, label=""):
        global shot
        bot.say("pick with fault: " + label)
        x, y = rng.choice(spots)
        edit = (lambda t: t.replace('friction="1.5 0.02 0.0001"', f'friction="{finger} 0.02 0.0001"')) if finger else None
        model, data = make([{"name": "block", "colour": "red", "x": x, "y": y, "mass": mass}], edit=edit)
        if tilt:
            a, s = rng.uniform(0, 2 * math.pi), math.sin(math.radians(tilt))
            model.opt.gravity[:] = (9.81 * s * math.cos(a), 9.81 * s * math.sin(a), -9.81 * math.cos(math.radians(tilt)))
        bot.step(model, data, 0.4)
        z0 = data.body("block").xpos[2]
        off = np.zeros(5)
        off[:3] = [rng.choice((-1, 1)) * math.radians(zero_deg) for _ in range(3)]

        def wrong(*a, **k):
            q = real_angles(*a, **k)
            return None if q is None else q + off
        bot.arm_angles = wrong
        try:
            ang = rng.uniform(0, 2 * math.pi)
            bx, by = data.body("block").xpos[:2]
            bot.pick(model, data, bx + pos_err * math.cos(ang), by + pos_err * math.sin(ang))
        finally:
            bot.arm_angles = real_angles
        bot.step(model, data, 1.0)
        ok = data.body("block").xpos[2] - z0 > 0.03
        if not ok and shot is None and label:
            shot = (model, data, f"pick fault: {label}: missed")
        return ok

    CASES = [("no fault", {}), ("told position 3 mm off", {"pos_err": 0.003}), ("told position 6 mm off", {"pos_err": 0.006}),
             ("told position 10 mm off", {"pos_err": 0.010}), ("told position 15 mm off", {"pos_err": 0.015}),
             ("arm joints' zero 1 deg off", {"zero_deg": 1}), ("arm joints' zero 2 deg off", {"zero_deg": 2}),
             ("arm joints' zero 3 deg off", {"zero_deg": 3}),
             ("finger grip 1.0 (was 1.5)", {"finger": 1.0}), ("finger grip 0.6", {"finger": 0.6}), ("finger grip 0.4", {"finger": 0.4}),
             ("finger grip 0.25", {"finger": 0.25}),
             ("block 45 g", {"mass": 0.045}), ("block 80 g", {"mass": 0.080}), ("block 80 g, grip 0.6", {"mass": 0.080, "finger": 0.6}),
             ("desk tilted 3 deg", {"tilt": 3}), ("desk tilted 6 deg", {"tilt": 6}),
             ("6 mm off + 2 deg + grip 0.6", {"pos_err": 0.006, "zero_deg": 2, "finger": 0.6})]
    for label, kw in CASES:
        rng = random.Random(4)
        wins = sum(trial(rng, label=label, **kw) for _ in range(20))
        print(f"  {label:32} {wins:2d}/20")
    if shot:
        snap(*shot)

if SHOTS:
    w, h, pad = 400, 300, 22
    cols = 3
    rows = (len(SHOTS) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * (h + pad)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (caption, pic) in enumerate(SHOTS):
        x, y = (i % cols) * w, (i // cols) * (h + pad)
        sheet.paste(Image.fromarray(pic), (x, y + pad))
        draw.text((x + 6, y + 5), caption[:62], fill="black")
    out = os.path.join(bot.ROOT, "docs", "sim-stress.png")
    sheet.save(out)
    print("\npicture of the worst case of each part:", out)
