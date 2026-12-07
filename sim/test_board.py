#!/usr/bin/env python3
"""The motor board's whole loop with the simulated robot as its body.

  .venv/bin/python sim/test_board.py [runs, default 200]
  ROBOT_WATCH=1 .venv/bin/mjpython sim/test_board.py show       a few drives in the live window
  .venv/bin/python sim/test_board.py film                       the same drives as a video -> docs/sim-board.mp4

Commands go in as link frames, 20 a second, exactly as the phone will send them (firmware/board/link.h); the board's C loop
(firmware/board/board.c) parses them, caps the speed, applies the reflex and commands the wheels of the SIMULATED robot on a
desk of 0.70 x 0.60 m. Four look-down sensors 50 mm beyond the casters and wheels; sensor model ASSUMED (a reading every
33 ms, one reading late, noise 3 mm, 2 % missing). Same unsafe commands as sim/test_reflex.py (seed 3). Log: logs/board-<time>.json
"""
import ctypes
import json
import math
import os
import random
import subprocess
import sys
import time

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "firmware", "board"))
import robot_v3 as bot
from boardlib import Rig, drive_frame, lib

bot.set_parts("prototype")
ROOT = bot.ROOT
SHOW, FILM = "show" in sys.argv, "film" in sys.argv
RUNS = int(next((a for a in sys.argv[1:] if a.isdigit()), 200))
HALF = (0.35, 0.30)
SENSOR_Z, PERIOD, NOISE_MM, MISSING, LEAD, CAP = 0.020, 0.033, 3.0, 0.02, 0.050, 0.26
TOUCH = [(bot.CASTER_FRONT[0], bot.CASTER_FRONT[1]), (bot.CASTER_FRONT[0], -bot.CASTER_FRONT[1]),
         (-bot.WHEEL_BACK, bot.WHEEL_Y), (-bot.WHEEL_BACK, -bot.WHEEL_Y)]
SENSORS = [(bot.CASTER_FRONT[0] + LEAD, bot.CASTER_FRONT[1]), (bot.CASTER_FRONT[0] + LEAD, -bot.CASTER_FRONT[1]),
           (-bot.WHEEL_BACK - LEAD, bot.WHEEL_Y), (-bot.WHEEL_BACK - LEAD, -bot.WHEEL_Y)]

desk = lambda x: x.replace('<geom name="desk" type="plane" size="2 2 0.05"', f'<geom name="desk" type="box" pos="0 0 -0.05" size="{HALF[0]} {HALF[1]} 0.05"')
orig = bot.xml
bot.xml = lambda b=(), payload=0.0: desk(orig(b, payload))
model, data = bot.build()
bot.xml = orig
start_q, start_ctrl = data.qpos.copy(), data.ctrl.copy()
BASE = model.body("base").id


def world(data, x, y, z=0.0):
    bx, by, h = bot.base_pose(data)
    return np.array([bx + x * math.cos(h) - y * math.sin(h), by + x * math.sin(h) + y * math.cos(h), z])


def margin(data):
    return min(min(HALF[0] - abs(p[0]), HALF[1] - abs(p[1])) for p in (world(data, *t) for t in TOUCH))


def drive(noise, x, y, heading, v, w, seconds=8.0, frames_stop_at=None, note=""):
    """One drive: the 'phone' sends the same drive frame 20 times a second (v m/s forward, w rad/s to the left)."""
    mujoco.mj_resetData(model, data)
    data.qpos[:], data.ctrl[:] = start_q, start_ctrl
    q = data.joint("base").qpos
    q[0], q[1] = x, y
    q[3:7] = (math.cos(heading / 2), 0, 0, math.sin(heading / 2))
    mujoco.mj_forward(model, data)
    bot.wheels(data, 0, 0)
    bot.say(note)
    bot.step(model, data, 0.3)
    rig = Rig(on_wheels=lambda left, right: bot.wheels(data, left / 1000 / bot.WHEEL_R, right / 1000 / bot.WHEEL_R), cap_mm_s=CAP * 1000,
              desk_mm=int(SENSOR_Z * 1000))
    command = drive_frame((v - w * bot.WHEEL_Y) * 1000, (v + w * bot.WHEEL_Y) * 1000)
    held, due = [None] * 4, [0.008 * i for i in range(4)]
    t, tick, worst, fell, rest_at, fastest, geom = 0.0, 0, margin(data), False, None, 0.0, np.zeros(1, dtype=np.int32)
    while t < seconds:
        now = int(round(t * 1000))
        for i, (sx, sy) in enumerate(SENSORS):
            if t >= due[i]:
                due[i] += PERIOD
                if held[i] is not None and noise.random() > MISSING:
                    lib.board_sensor(ctypes.byref(rig.board), i, held[i], now)
                d = mujoco.mj_ray(model, data, world(data, sx, sy, SENSOR_Z + data.body("base").xpos[2] - start_q[2]), np.array([0, 0, -1.0]), None, 1, BASE, geom)
                held[i] = 0xFFFF if d < 0 or d > 1.2 else max(0, int(round(d * 1000 + noise.gauss(0, NOISE_MM))))
        if tick % 5 == 0 and (frames_stop_at is None or t < frames_stop_at):
            rig.feed(command, now)
        rig.tick(now)
        fastest = max(fastest, abs(rig.board.out_left), abs(rig.board.out_right))
        bot.step(model, data, 0.010)
        t += 0.010
        tick += 1
        worst = min(worst, margin(data))
        if frames_stop_at is not None and rest_at is None and t > frames_stop_at and \
                abs(data.joint("wheel_l").qvel[0]) < 0.2 and abs(data.joint("wheel_r").qvel[0]) < 0.2:
            rest_at = round(t - frames_stop_at, 3)
        if data.body("base").xpos[2] < start_q[2] - 0.02 or bot.base_tilt_deg(data) > 12:
            fell = True
            break
    bot.wheels(data, 0, 0)
    last = rig.status[-1] if rig.status else {}
    agree = bool(last) and len(rig.status) >= int(t * 10) - 1 and 0 <= (rig.board.parser.good & 0xFFFF) - last["good"] <= 2 and abs(last["left"]) <= CAP * 1000 + 1
    return {"fell": fell, "worst_margin_mm": round(worst * 1000, 1), "rest_s": rest_at, "fastest_mm_s": round(fastest, 1),
            "status_frames": len(rig.status), "frames_good": rig.board.parser.good, "frames_bad": rig.board.parser.bad, "status_ok": agree}


def start(rng):
    while True:
        x, y, h = rng.uniform(-0.30, 0.30), rng.uniform(-0.25, 0.25), rng.uniform(-math.pi, math.pi)
        q = data.joint("base").qpos
        q[0], q[1], q[3:7] = x, y, (math.cos(h / 2), 0, 0, math.sin(h / 2))
        mujoco.mj_forward(model, data)
        if margin(data) > 0.010:
            return x, y, h


def bad_command(rng):
    kind = rng.choices(["straight", "arc", "spin"], [0.60, 0.25, 0.15])[0]
    v = rng.choice([-1, 1]) * rng.uniform(0.06, 0.26)
    if kind == "straight":
        return kind, v, 0.0
    if kind == "arc":
        return kind, v, rng.choice([-1, 1]) * rng.uniform(0.1, 1.0) * abs(v) / 0.30
    return kind, 0.0, rng.choice([-1, 1]) * rng.uniform(0.5, 1.5)


if FILM:
    import shutil
    from PIL import Image, ImageDraw, ImageFont
    frames = os.path.join(ROOT, "build", "sim", "board-frames")
    shutil.rmtree(frames, ignore_errors=True)
    os.makedirs(frames)
    renderer = mujoco.Renderer(model, 720, 1280)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0, 0, 0.0), 1.15, 125, -38
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30)
    film = {"n": 0, "steps": 0, "text": ""}

    def hook(model, data):
        film["steps"] += 1
        if film["steps"] % 20:
            return
        renderer.update_scene(data, cam)
        picture = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(picture)
        draw.rectangle((0, 0, 1280, 96), fill=(20, 20, 20))
        draw.text((24, 10), film["text"], font=font, fill=(255, 255, 255))
        draw.text((24, 52), "Simulated robot and sensors; command frames, speed cap and reflex run in the motor board's C code", font=font, fill=(170, 170, 170))
        picture.save(os.path.join(frames, f"{film['n']:05d}.png"))
        film["n"] += 1
    bot.STEP_HOOK = hook

if SHOW or FILM:
    noise = random.Random(11)
    for x, y, h, v, w, stop, text in ((0.0, 0.0, 0.0, 0.20, 0.0, None, "Command: forward at 0.20 m/s, held"),
                                      (0.0, 0.0, 2.3, 0.15, 0.3, None, "Command: forward arc, held"),
                                      (0.1, 0.0, 1.2, -0.18, 0.0, None, "Command: backward at 0.18 m/s, held"),
                                      (-0.2, 0.0, 0.0, 0.45, 0.0, None, "Command: forward at 0.45 m/s (the board caps it at 0.26)"),
                                      (-0.25, 0.0, 0.0, 0.20, 0.0, 1.0, "Command: forward; the link drops after 1 s")):
        if FILM:
            film["text"] = text
        r = drive(noise, x, y, h, v, w, seconds=5.0, frames_stop_at=stop, note=text)
        print(text + ":", "FELL" if r["fell"] else f"stayed, nearest touch point {r['worst_margin_mm']} mm inside; fastest wheel command {r['fastest_mm_s']} mm/s"
              + (f"; at rest {r['rest_s']} s after the link dropped" if stop else ""), flush=True)
    if FILM:
        out = os.path.join(ROOT, "docs", "sim-board.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", os.path.join(frames, "%05d.png"), "-pix_fmt", "yuv420p", out], check=True)
        print("video:", out, film["n"], "frames")
    sys.exit(0)

began = time.time()
rng = random.Random(3)
cases = [(*start(rng), *bad_command(rng)) for _ in range(RUNS)]
out = {"runs": RUNS}
noise = random.Random(5)
rows = [dict(drive(noise, x, y, h, v, w), kind=kind, v=round(v, 3), w=round(w, 3)) for x, y, h, kind, v, w in cases]
over = sum(r["worst_margin_mm"] < 0 for r in rows)
out["unsafe"] = {"fell": sum(r["fell"] for r in rows), "beyond_edge": over, "nearest_mm": min(r["worst_margin_mm"] for r in rows),
                 "under_10_mm": sum(r["worst_margin_mm"] < 10 for r in rows), "frames_bad": sum(r["frames_bad"] for r in rows),
                 "status_ok": sum(r["status_ok"] for r in rows), "rows": rows}
print(f"unsafe commands as frames : fell {out['unsafe']['fell']}/{RUNS}; a touch point beyond an edge {over}/{RUNS}; nearest {out['unsafe']['nearest_mm']:+.1f} mm; "
      f"within 10 mm of an edge {out['unsafe']['under_10_mm']}; status frames agree in {out['unsafe']['status_ok']}/{RUNS}", flush=True)

rng, noise = random.Random(9), random.Random(10)
rests = [drive(noise, 0.0, 0.0, rng.uniform(-math.pi, math.pi), rng.choice([-1, 1]) * rng.uniform(0.06, 0.26), 0.0, seconds=2.0, frames_stop_at=0.5)["rest_s"] for _ in range(20)]
out["link_drop"] = {"within_0.40_s": sum(r is not None and r <= 0.40 for r in rests), "slowest_s": max((r for r in rests if r is not None), default=None)}
print(f"frames stop while driving : wheels at rest within 0.40 s in {out['link_drop']['within_0.40_s']}/20; slowest {out['link_drop']['slowest_s']} s", flush=True)

rng, noise = random.Random(12), random.Random(13)
fast = []
for _ in range(100):
    x, y, h = start(rng)
    fast.append(drive(noise, x, y, h, rng.choice([-1, 1]) * rng.uniform(0.30, 0.45), 0.0))
out["too_fast"] = {"beyond_edge": sum(r["worst_margin_mm"] < 0 for r in fast), "fell": sum(r["fell"] for r in fast),
                   "fastest_command_mm_s": max(r["fastest_mm_s"] for r in fast), "nearest_mm": min(r["worst_margin_mm"] for r in fast), "rows": fast}
print(f"asked for 0.30-0.45 m/s   : fastest wheel command {out['too_fast']['fastest_command_mm_s']} mm/s (cap {CAP * 1000:.0f}); "
      f"a touch point beyond an edge {out['too_fast']['beyond_edge']}/100; nearest {out['too_fast']['nearest_mm']:+.1f} mm", flush=True)
log = os.path.join(ROOT, "logs", f"board-{time.strftime('%Y%m%d-%H%M%S')}.json")
json.dump(out, open(log, "w"), default=float)
print(f"log: {log}  ({time.time() - began:.0f} s)")
