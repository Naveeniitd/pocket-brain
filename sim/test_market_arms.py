#!/usr/bin/env python3
"""Ready-made arms from shops, put on our robot body in place of our own arm.

  .venv/bin/python sim/test_market_arms.py

Each arm is modelled ONLY by its link lengths and weights (same shapes, same joints as ours:
turn, lift, elbow, wrist, gripper turn). Lengths of the shop arms are approximate (see
the sellers' pages). Measured: weight of the whole robot, how far the centre of weight is inside
the wheels-and-casters outline and the load that tips it, lean and lift-motor torque while holding
45 g level, and 5 picks of a block at a comfortable distance. Picture: docs/market-arms.png
"""
import math
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_v3 as bot

bot.set_parts("prototype")
OURS = dict(bot.MASS)
#        name                      L1     L2     hand   weights: turn+base, upper, fore, wrist, hand   motor limit  price Rs
ARMS = [("ours (3 big + 3 small servos)", 0.090, 0.090, 0.045, None, 1.0, 10340),
        ("SO-101 follower",               0.116, 0.135, 0.100, (0.250, 0.200, 0.150, 0.100, 0.100), 2.9, 27999),
        ("Waveshare RoArm-M2-S",          0.237, 0.215, 0.065, (0.350, 0.200, 0.150, 0.006, 0.120), 2.9, 20998),
        ("acrylic 4-servo arm (SG90)",    0.080, 0.080, 0.045, (0.035, 0.030, 0.025, 0.015, 0.025), 0.18, 700)]
POSES = (("up", [0, -math.pi / 2, 0, 0, 0]), ("ahead", [0, 0, 0, math.pi / 2, 0]), ("right", [-math.pi / 2, 0, 0, math.pi / 2, 0]))
pictures = []
SHOW = bot.WATCH["speed"]                    # the live window is used for the picks only
for name, l1, l2, hand, weights, limit, price in ARMS:
    bot.L1, bot.L2, bot.HAND = l1, l2, hand
    bot.WATCH["speed"] = 0
    bot.MASS.update(OURS)
    if weights:
        bot.MASS.update(dict(zip(("arm_pan", "upper", "fore", "wrist", "hand"), weights)))
        bot.SMALL_SERVO_TORQUE = limit
    bot.ARM_TORQUE = limit
    arm_g = 1000 * sum(bot.MASS[k] for k in ("arm_pan", "upper", "fore", "wrist", "hand")) + 8
    model, data = bot.build(arm=np.array(POSES[0][1], float))
    total = float(model.body_subtreemass[model.body("base").id])
    print(f"\n== {name}: arm {arm_g:.0f} g, reach {1000 * (l1 + l2 + hand):.0f} mm, whole robot {total:.2f} kg, about Rs {price:,} ==")
    for pose, q in POSES:
        model, data = bot.build(arm=np.array(q, float), nod=math.radians(35))
        margin, load = bot.balance(model, data, bot.to_base_frame(data, *data.site("grip").xpos[:2]))
        model, data = bot.build(payload=0.045, arm=np.array(q, float), nod=math.radians(35))
        peak = 0.0
        for _ in range(1000):
            mujoco.mj_step(model, data)
            peak = max(peak, abs(float(data.actuator("arm_lift").force[0])))
        sag = math.degrees(abs(float(data.joint("arm_lift").qpos[0]) - q[1]))
        lean = bot.base_tilt_deg(data)
        print(f"  arm {pose:5}: centre of weight {margin:4.0f} mm inside" + ("" if load is None else f", tips at {load:4.0f} g")
              + f" | holding 45 g: leans {lean:5.1f} deg{' FELL' if lean > 10 else ''}, lift motor {peak:.2f} N.m, arm sags {sag:.0f} deg")
        if pose == "ahead" and not SHOW:       # an off-screen picture before the window opens stops the window from opening
            r = mujoco.Renderer(model, 360, 480)
            r.update_scene(data, camera="outside")
            pictures.append((name, r.render().copy()))
    ok = 0
    bot.WATCH["speed"] = SHOW
    for n in range(5):
        dist, ang = 0.55 * (l1 + l2) + 0.01 * n, -0.5 + 0.2 * n
        x, y = bot.SHOULDER[0] + dist * math.cos(ang), bot.SHOULDER[1] + dist * math.sin(ang)
        try:
            model, data = bot.build([{"name": "b", "colour": "red", "x": x, "y": y}], arm=np.array(POSES[0][1], float), nod=math.radians(35))
            bot.say(f"{name}: pick {n + 1} of 5")
            bot.step(model, data, 0.3)
            z0 = data.body("b").xpos[2]
            done = bot.pick(model, data, x, y)
            bot.step(model, data, 0.5)
            ok += bool(done and data.body("b").xpos[2] - z0 > 0.03 and bot.base_tilt_deg(data) < 10)
        except Exception as e:
            print("  pick error:", str(e)[:80])
    print(f"  picks of a block {100 * 0.55 * (l1 + l2):.0f}-{100 * 0.55 * (l1 + l2) + 4:.0f} cm from the shoulder: {ok}/5")

if not pictures:
    sys.exit()
from PIL import Image, ImageDraw
sheet = Image.new("RGB", (480 * 2, 360 * 2), "white")
for i, (name, pic) in enumerate(pictures):
    sheet.paste(Image.fromarray(pic), (480 * (i % 2), 360 * (i // 2)))
    ImageDraw.Draw(sheet).text((480 * (i % 2) + 8, 360 * (i // 2) + 6), name, fill="black")
sheet.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "market-arms.png"))
print("\npicture: docs/market-arms.png")
