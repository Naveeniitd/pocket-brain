#!/usr/bin/env python3
"""Does the ESP32's reflex code keep the simulated robot on the desk? 

  .venv/bin/python sim/test_reflex.py [runs, default 200] [show]
  ROBOT_WATCH=2 .venv/bin/mjpython sim/test_reflex.py show      a few drives in the live window, with and without the reflex
  .venv/bin/python sim/test_reflex.py film                      the same drives as a video -> docs/sim-reflex.mp4

The C file that will run on the board (firmware/reflex/reflex.c) is compiled here on the Mac and sits between "wheel command"
and "wheels". SIMULATED robot (bought-part weights) on a desk of 0.70 x 0.60 m with four edges. Four look-down distance
sensors: one ahead of each front caster, one behind each wheel, each `lead` mm beyond its touch point. (E14's layout, ONE
rear sensor in the middle, is kept as the set "three sensors": it fails when reversing at an angle.)
Sensor model (ASSUMED until the parts are measured): a reading every 33 ms, one reading late, noise 3 mm, 2 % missing.
Sets (seed 3): bad commands held 8 s (four sensors at lead 30, 40, 50, 60 mm, three sensors at 50 mm, and no reflex), drives that stay on the
desk (false stops), and link drops. Log: logs/reflex-<time>.json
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
import robot_v3 as bot

bot.set_parts("prototype")
ROOT = bot.ROOT
SHOW = "show" in sys.argv
RUNS = int(next((a for a in sys.argv[1:] if a.isdigit()), 200))
HALF = (0.35, 0.30)                                   # the desk: half sizes in x and y
SENSOR_Z, PERIOD, NOISE_MM, MISSING = 0.020, 0.033, 3.0, 0.02
TOUCH = [(bot.CASTER_FRONT[0], bot.CASTER_FRONT[1]), (bot.CASTER_FRONT[0], -bot.CASTER_FRONT[1]),
         (-bot.WHEEL_BACK, bot.WHEEL_Y), (-bot.WHEEL_BACK, -bot.WHEEL_Y)]            # casters, wheels (base frame)

# ---- the board's C code, compiled for the Mac ----
lib_dir = os.path.join(ROOT, "build", "reflex")
os.makedirs(lib_dir, exist_ok=True)
lib_file = os.path.join(lib_dir, "libreflex.dylib")
subprocess.run(["cc", "-shared", "-O2", "-Wall", "-Werror", "-o", lib_file, os.path.join(ROOT, "firmware/reflex/reflex.c")], check=True)
lib = ctypes.CDLL(lib_file)


class Config(ctypes.Structure):
    _fields_ = [("desk_mm", ctypes.c_uint16), ("drop_mm", ctypes.c_uint16), ("stale_ms", ctypes.c_uint16),
                ("link_ms", ctypes.c_uint16), ("clear_count", ctypes.c_uint8)]


class State(ctypes.Structure):
    _fields_ = [("blocked", ctypes.c_uint8 * 4), ("good", ctypes.c_uint8 * 4), ("seen", ctypes.c_uint8 * 4),
                ("reading_ms", ctypes.c_uint32 * 4), ("commanded", ctypes.c_uint8), ("command_ms", ctypes.c_uint32)]


lib.reflex_apply.restype = ctypes.c_uint8
CONFIG = Config(desk_mm=int(SENSOR_Z * 1000), drop_mm=15, stale_ms=100, link_ms=200, clear_count=3)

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
    """How far the touch point nearest to an edge is inside the desk (m); negative = beyond the edge."""
    return min(min(HALF[0] - abs(p[0]), HALF[1] - abs(p[1])) for p in (world(data, *t) for t in TOUCH))


def drive(rng, x, y, heading, v, w, lead, reflex=True, seconds=8.0, drop_link_at=None, note="", four=True):
    """One drive with a held command (v m/s forward, w rad/s to the left). Returns what happened."""
    mujoco.mj_resetData(model, data)
    data.qpos[:], data.ctrl[:] = start_q, start_ctrl
    q = data.joint("base").qpos
    q[0], q[1] = x, y
    q[3:7] = (math.cos(heading / 2), 0, 0, math.sin(heading / 2))
    mujoco.mj_forward(model, data)
    bot.wheels(data, 0, 0)
    bot.say(note)
    bot.step(model, data, 0.3)
    lead = lead / 1000                                 # mm -> m
    rear = bot.WHEEL_Y if four else 0.0               # three sensors: the one rear sensor sits in the middle and feeds both rear inputs
    sensors = [(bot.CASTER_FRONT[0] + lead, bot.CASTER_FRONT[1]), (bot.CASTER_FRONT[0] + lead, -bot.CASTER_FRONT[1]),
               (-bot.WHEEL_BACK - lead, rear), (-bot.WHEEL_BACK - lead, -rear)]
    state = State()
    lib.reflex_init(ctypes.byref(state))
    held = [None] * 4                          # the reading measured one period ago, delivered now
    due = [0.008 * i for i in range(4)]                # the sensors do not tick together
    t, blocked_ms, worst, fell, rest_at, geom = 0.0, 0, margin(data), False, None, np.zeros(1, dtype=np.int32)
    stopped = []                                       # margins at the moments the reflex held the robot at rest
    while t < seconds:
        now = int(t * 1000)
        for i, (sx, sy) in enumerate(sensors):
            if t >= due[i]:
                due[i] += PERIOD
                if held[i] is not None and rng.random() > MISSING:
                    lib.reflex_reading(ctypes.byref(state), ctypes.byref(CONFIG), i, held[i], now)
                d = mujoco.mj_ray(model, data, world(data, sx, sy, SENSOR_Z + data.body("base").xpos[2] - start_q[2]), np.array([0, 0, -1.0]), None, 1, BASE, geom)         # the sensor does not see the robot's own plate
                held[i] = 0xFFFF if d < 0 or d > 1.2 else max(0, int(round(d * 1000 + rng.gauss(0, NOISE_MM))))
        if drop_link_at is None or t < drop_link_at:
            if round(t * 100) % 5 == 0:                # the phone repeats its command every 50 ms
                lib.reflex_command(ctypes.byref(state), now)
        why = 0
        left = ctypes.c_float((v - w * bot.WHEEL_Y) / bot.WHEEL_R)
        right = ctypes.c_float((v + w * bot.WHEEL_Y) / bot.WHEEL_R)
        if reflex:
            why = lib.reflex_apply(ctypes.byref(state), ctypes.byref(CONFIG), now, ctypes.byref(left), ctypes.byref(right))
            blocked_ms += 10 if why & 15 and t >= 0.3 else 0      # the first 0.3 s are blocked by design (no readings yet)
        bot.wheels(data, left.value, right.value)
        bot.step(model, data, 0.010)                   # the board's loop: every 10 ms
        t += 0.010
        worst = min(worst, margin(data))
        if reflex and why & 15 and t > 1.0 and abs(left.value) + abs(right.value) < 0.01:
            stopped.append(margin(data))
        if drop_link_at is not None and rest_at is None and t > drop_link_at and \
                abs(data.joint("wheel_l").qvel[0]) < 0.2 and abs(data.joint("wheel_r").qvel[0]) < 0.2:
            rest_at = round(t - drop_link_at, 3)
        if data.body("base").xpos[2] < start_q[2] - 0.02 or bot.base_tilt_deg(data) > 12:
            fell = True
            break
    bot.wheels(data, 0, 0)
    return {"fell": fell, "worst_margin_mm": round(worst * 1000, 1), "blocked_ms": blocked_ms, "rest_s": rest_at,
            "held_at_mm": round(stopped[-1] * 1000, 1) if stopped else None}


def start(rng):
    """A random place and direction with every touch point at least 10 mm inside the desk."""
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
        return kind, v, rng.choice([-1, 1]) * rng.uniform(0.1, 1.0) * abs(v) / 0.30        # circles of 0.30 m radius or wider
    return kind, 0.0, rng.choice([-1, 1]) * rng.uniform(0.5, 1.5)


FILM = "film" in sys.argv                              # the same drives as a video: docs/sim-reflex.mp4
if FILM:
    import shutil
    from PIL import Image, ImageDraw, ImageFont
    frames = os.path.join(ROOT, "build", "sim", "reflex-frames")
    shutil.rmtree(frames, ignore_errors=True)
    os.makedirs(frames)
    renderer = mujoco.Renderer(model, 720, 1280)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0, 0, 0.0), 1.15, 125, -38
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30)
    film = {"n": 0, "steps": 0, "text": ""}

    def hook(model, data):
        film["steps"] += 1
        if film["steps"] % 20:                         # 20 steps of 2 ms = one frame of a 25 per second video
            return
        renderer.update_scene(data, cam)
        picture = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(picture)
        draw.rectangle((0, 0, 1280, 96), fill=(20, 20, 20))
        draw.text((24, 10), film["text"], font=font, fill=(255, 255, 255))
        draw.text((24, 52), "SIMULATED robot and sensors; the stopping rule is the C code written for the ESP32", font=font, fill=(170, 170, 170))
        picture.save(os.path.join(frames, f"{film['n']:05d}.png"))
        film["n"] += 1
    bot.STEP_HOOK = hook

if SHOW or FILM:                                       # a few drives for the eye: without the reflex, then with it
    rng = random.Random(11)
    for reflex in (False, True):
        for x, y, h, v, w in ((0.0, 0.0, 0.0, 0.20, 0.0), (0.0, 0.0, 2.3, 0.15, 0.3), (0.1, 0.0, 1.2, -0.18, 0.0), (0.22, 0.12, 0.6, 0.0, 1.2)):
            if FILM:
                film["text"] = ("Reflex ON" if reflex else "Reflex OFF") + f": the phone commands {'forward' if v > 0 else 'backward' if v < 0 else 'a spin'} " + (f"at {abs(v):.2f} m/s" if v else "on the spot") + (", turning" if v and w else "")
            r = drive(rng, x, y, h, v, w, 50, reflex=reflex, seconds=6.0, note=("REFLEX ON: " if reflex else "reflex OFF: ") + f"command {v:+.2f} m/s, turn {w:+.1f} rad/s")
            print("reflex", "on " if reflex else "off", f"v {v:+.2f} w {w:+.1f}:", "FELL" if r["fell"] else f"stayed, nearest touch point {r['worst_margin_mm']} mm inside", flush=True)
    if FILM:
        out = os.path.join(ROOT, "docs", "sim-reflex.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", os.path.join(frames, "%05d.png"), "-pix_fmt", "yuv420p", out], check=True)
        print("video:", out, film["n"], "frames")
    sys.exit(0)

began = time.time()
rng = random.Random(3)
cases = [(*start(rng), *bad_command(rng)) for _ in range(RUNS)]
out = {"runs": RUNS, "sensor_model": {"period_s": PERIOD, "noise_mm": NOISE_MM, "missing": MISSING, "late_readings": 1},
       "config": {f: getattr(CONFIG, f) for f, _ in Config._fields_}, "sets": {}}
for label, lead, reflex, four in (("no reflex", 50, False, True), ("3 sensors, 50 mm", 50, True, False), ("4 sensors, 30 mm", 30, True, True),
                                  ("4 sensors, 40 mm", 40, True, True), ("4 sensors, 50 mm", 50, True, True), ("4 sensors, 60 mm", 60, True, True)):
    rng = random.Random(5)
    rows = [dict(drive(rng, x, y, h, v, w, lead, reflex=reflex, four=four), kind=kind, v=round(v, 3), w=round(w, 3)) for x, y, h, kind, v, w in cases]
    falls = [r for r in rows if r["fell"]]
    over = [r for r in rows if r["worst_margin_mm"] < 0]
    by = {k: f"{sum(r['worst_margin_mm'] < 0 for r in rows if r['kind'] == k and (r['v'] >= 0) == fwd)}/{sum(1 for r in rows if r['kind'] == k and (r['v'] >= 0) == fwd)}"
          for k in ("straight", "arc", "spin") for fwd in (True,) } | \
         {k + " backward": f"{sum(r['worst_margin_mm'] < 0 for r in rows if r['kind'] == k and r['v'] < 0)}/{sum(1 for r in rows if r['kind'] == k and r['v'] < 0)}" for k in ("straight", "arc")}
    held = sorted(r["held_at_mm"] for r in rows if r["held_at_mm"] is not None and not r["fell"])
    out["sets"][label] = {"falls": len(falls), "touch_point_beyond_edge": len(over), "nearest_mm": min(r["worst_margin_mm"] for r in rows),
                          "held_at_mm_median": held[len(held) // 2] if held else None, "held_drives": len(held), "beyond_edge_by_kind": by, "rows": rows}
    print(f"{label:16}: fell {len(falls):3}/{RUNS}; a touch point beyond an edge {len(over):3}/{RUNS}; nearest {out['sets'][label]['nearest_mm']:+.0f} mm; "
          f"held at (median of {len(held)}) {out['sets'][label]['held_at_mm_median']} mm from the edge; beyond edge by kind {by}", flush=True)

# drives that stay on the desk: the reflex must not block anything
rng, noise = random.Random(7), random.Random(8)     # the drives are fixed by seed 7 whatever the sensors draw
blocked = []
for _ in range(60):
    w = rng.choice([-1, 1]) * rng.uniform(0.8, 1.5)
    v = rng.choice([-1, 1]) * rng.uniform(0.01, 0.05) * abs(w)         # circles of 1-5 cm radius round the middle of the desk, and spins
    r = drive(noise, rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), rng.uniform(-math.pi, math.pi), v if rng.random() < 0.7 else 0.0, w, 50)
    blocked.append(r["blocked_ms"])
    assert r["worst_margin_mm"] > 55, "this drive was meant to keep even the sensors (50 mm beyond the touch points) over the desk"
out["open_desk"] = {"drives": 60, "drives_with_a_block": sum(b > 0 for b in blocked), "most_blocked_ms": max(blocked)}
print(f"open desk  : {out['open_desk']['drives_with_a_block']}/60 drives had a block (most {max(blocked)} ms)", flush=True)

# link drops: commands stop while driving; when are the wheels at rest?
rng = random.Random(9)
rests = []
for _ in range(20):
    v = rng.choice([-1, 1]) * rng.uniform(0.06, 0.26)
    h = rng.uniform(-math.pi, math.pi)
    r = drive(rng, 0.0, 0.0, h, v, 0.0, 50, seconds=2.0, drop_link_at=0.5)
    rests.append(r["rest_s"])
out["link_drop"] = {"drives": 20, "at_rest_within_0.40_s": sum(r is not None and r <= 0.40 for r in rests),
                    "slowest_s": max((r for r in rests if r is not None), default=None), "never": sum(r is None for r in rests)}
print(f"link drop  : wheels at rest within 0.40 s in {out['link_drop']['at_rest_within_0.40_s']}/20; slowest {out['link_drop']['slowest_s']} s", flush=True)
log = os.path.join(ROOT, "logs", f"reflex-{time.strftime('%Y%m%d-%H%M%S')}.json")
json.dump(out, open(log, "w"))
print(f"log: {log}  ({time.time() - began:.0f} s)")
