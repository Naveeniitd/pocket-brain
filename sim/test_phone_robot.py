#!/usr/bin/env python3
"""Can the robot's brains point at an everyday thing, seen the way THIS robot sees it?

  .venv/bin/python sim/test_phone_robot.py [scenes, default 12] [plain] [scan] [dry]
      plain: the flat classic scene instead of the photographed room      dry: only make the pictures, no phone, no model
      scan:  scanned real things (sim/objects.py SCANS, Google Scanned Objects) instead of plain shapes (experiment E5)

The current robot (wheeled body, arm on the body, phone as the head) stands on the desk in the photographed room. What its phone's
back camera would see (upright 960 x 1280, head nodded down 50 degrees) is put ON the phone as a picture (tools/push-eye.sh), and the
app's robot-eye screen (app/RobotBrain/RobotEye.swift, BRAIN_EYE_SET) lets two brains point at one named thing, as the product will:
  phone : the small vision model on the phone (LFM3-VL-2B)
  mac   : the app sends the picture (long side 896 px) over Wi-Fi to tools/pet/brain_server.py /point; gemma4:12b is asked
          "Locate the points of the <thing>." and answers [y, x] on 0-1000 (the wording that worked on the public benchmark, E2)
The whole set runs in ONE app launch (the model loads once). The phone shows each picture with both points drawn in.
Why the picture is given to the phone instead of filmed off the Mac screen: filmed, the scene filled about a third of the phone's
frame (the rest was keyboard and room), so the brains never got the view the robot's phone will have.
Scoring (as the public pointing benchmarks do): the point must lie ON the thing (its true outline from the simulator, grown by
10 px). Also printed: the strict score (no growing), and whether a miss landed on ANOTHER thing or on the desk. Half of the
scenes hold a look-alike pair (pen + marker, glue stick + lip balm, eraser + USB stick) and ask for one of the two.
SYNTHETIC scenes of our own (plain shapes), not a public dataset. Replaces sim/test_phone_point.py, which shows the old layout
(arm bolted to the desk, camera on a post). Phone: plugged in and unlocked, on the same Wi-Fi as the Mac. About 10 s a scene.
"""
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
args = sys.argv[1:]
PLAIN, DRY, SCAN = "plain" in args, "dry" in args, "scan" in args
os.environ["ROBOT_SCENE"] = "" if PLAIN else "room"
import objects
import robot_v3 as bot

SCENES = int(next((a for a in args if a.isdigit()), 12))
PHONE_MODEL, MAC_MODEL = "LFM3-VL-2B-MLX-4bit", "gemma4:12b"
SMALL = ["pen", "marker", "AA battery", "eraser", "USB stick", "small box", "glue stick", "small bottle", "ball", "dice", "lip balm",
         "sticky notes", "mug"]
PAIRS = [("pen", "marker"), ("glue stick", "lip balm"), ("eraser", "USB stick")]
GROW, NOD = 10, math.radians(50)
SIZE = (bot.PHONE_W, bot.PHONE_H)


_VIEW = {}


def whole_in_view(x, y, r, h):
    """Does a thing of reach r and height h standing at (x, y) lie wholly inside the phone's picture? (its bounding cylinder is tested
    at 16 points; the bottom 8 % of the picture is left out: the robot's own front shows there)."""
    if not _VIEW:
        model, data = bot.build([], nod=NOD)
        mujoco.mj_forward(model, data)
        _VIEW.update(cam=bot.PhoneCamera(model), data=data)
    for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
        for z in (0.0, h):
            px = _VIEW["cam"].world_to_pixel(_VIEW["data"], (x + r * math.cos(a), y + r * math.sin(a), z))
            if px is None or not (0.03 * SIZE[0] < px[0] < 0.97 * SIZE[0] and 0.03 * SIZE[1] < px[1] < 0.92 * SIZE[1]):
                return False
    return True


def scan_scene(rng, n, asked):
    """Four scanned things, none overlapping. Odd scenes hold two of one look-alike group and ask for one of them; even scenes hold
    things of four different groups. A thing already asked for is not asked again while others are left (balanced targets)."""
    groups = {}
    for k, (_, g, _) in objects.SCANS.items():
        groups.setdefault(g, []).append(k)
    while True:
        if n % 2:
            g = rng.choice(sorted(g for g, ks in groups.items() if len(ks) > 1))
            pair = rng.sample(groups[g], 2)
            fresh = [k for k in pair if k not in asked] or pair
            target = rng.choice(fresh)
            kinds = [target] + [k for k in pair if k != target]
            others = [k for k in objects.SCANS if objects.SCANS[k][1] != g]
        else:
            fresh = [k for k in objects.SCANS if k not in asked] or list(objects.SCANS)
            target = rng.choice(fresh)
            kinds, others = [target], [k for k in objects.SCANS if objects.SCANS[k][1] != objects.SCANS[target][1]]
        while len(kinds) < 4:                               # fill with things of groups not yet in the scene
            k = rng.choice(others)
            if objects.SCANS[k][1] not in {objects.SCANS[c][1] for c in kinds}:
                kinds.append(k)
        things = []
        for kind in kinds:
            r, h = objects.scan_size(kind)
            for _ in range(2000):
                x, y = rng.uniform(0.05, 0.65), rng.uniform(-0.30, 0.30)
                if whole_in_view(x, y, r, h) and all(
                        math.hypot(x - t["x"], y - t["y"]) > r + objects.scan_reach(t["kind"]) + 0.01 for t in things):
                    things.append(objects.scan_thing(kind, x, y, rng.uniform(0, 2 * math.pi)))
                    break
        if len(things) < 4:
            continue
        model, data = bot.build(things, nod=NOD)
        for _ in range(300):
            mujoco.mj_step(model, data)
        masks = outlines(model, data, things)
        if all(m.sum() >= 150 for m in masks.values()):
            return things, target, model, data, masks


def scene(rng, n):
    """Four things in front of the robot, inside the phone's picture, at least 7 cm apart. Odd scenes hold a look-alike pair."""
    while True:
        kinds = list(rng.choice(PAIRS)) if n % 2 else []
        kinds += rng.sample([k for k in SMALL if k not in kinds], 4 - len(kinds))
        target = kinds[0] if n % 2 == 0 or rng.random() < 0.5 else kinds[1]
        things = []
        for kind in kinds:
            for _ in range(200):
                x, y = rng.uniform(0.20, 0.52), rng.uniform(-0.17, 0.17)
                if all(math.hypot(x - t["x"], y - t["y"]) > 0.07 for t in things):
                    things.append(objects.thing(kind, x, y, rng.uniform(0, math.pi)))
                    break
        if len(things) < 4:
            continue
        model, data = bot.build(things, nod=NOD)
        for _ in range(300):
            mujoco.mj_step(model, data)
        masks = outlines(model, data, things)
        if all(m.sum() >= 150 for m in masks.values()):         # every thing is really in the picture
            return things, target, model, data, masks


def outlines(model, data, things):
    """True outline of each thing in the phone's picture (from the simulator's own labelled picture)."""
    r = mujoco.Renderer(model, bot.PHONE_H, bot.PHONE_W)
    r.enable_segmentation_rendering()
    r.update_scene(data, camera="phone")
    geom = r.render()[..., 0]
    r.close()
    body_of = model.geom_bodyid
    out = {}
    for t in things:
        body = model.body(t["name"]).id
        out[t["kind"]] = np.isin(geom, [g for g in range(model.ngeom) if body_of[g] == body])
    return out


def grown(mask, px):
    out = mask.copy()
    for _ in range(px):
        m = out.copy()
        m[1:] |= out[:-1]; m[:-1] |= out[1:]; m[:, 1:] |= out[:, :-1]; m[:, :-1] |= out[:, 1:]
        out = m
    return out


def judge(u, v, masks, target):
    """'hit' (on the thing, 10 px tolerance), and what a miss landed on."""
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < SIZE[0] and 0 <= vi < SIZE[1]):
        return {"hit": False, "strict": False, "on": "outside the picture"}
    strict = bool(masks[target][vi, ui])
    hit = bool(grown(masks[target], GROW)[vi, ui])
    on = target if hit else next((k for k, m in masks.items() if k != target and grown(m, GROW)[vi, ui]), "the desk")
    return {"hit": hit, "strict": strict, "on": on}


def mac_brain():
    """Start tools/pet/brain_server.py afresh (so it runs the current code) and return (address, secret) for the app."""
    subprocess.run("pgrep -f 'ollama serve' > /dev/null || (nohup ollama serve > build/ollama.log 2>&1 &)", shell=True, cwd=ROOT)
    subprocess.run(["pkill", "-f", "brain_server.py"], check=False)
    time.sleep(1)
    subprocess.Popen(f"nohup .venv/bin/python tools/pet/brain_server.py {MAC_MODEL} > build/pet-brain.log 2>&1 &", shell=True, cwd=ROOT)
    token_file = os.path.join(ROOT, "build", "pet-brain-token")
    for _ in range(90):
        time.sleep(1)
        if os.path.exists(token_file):
            token = open(token_file).read().strip()
            try:
                urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765/ping", headers={"X-Pet-Token": token}), timeout=2)
                name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True).stdout.strip()
                return f"http://{name}.local:8765", token
            except OSError:
                pass
    sys.exit("the Mac brain did not start: see build/pet-brain.log")


def share(rows):
    return f"{sum(r['hit'] for r in rows)}/{len(rows)}" if rows else "0/0"


kind_name = ("plain" if PLAIN else "room") + ("-scan" if SCAN else "")
rng = random.Random(21)
out_dir = os.path.join(bot.BUILD, "phone-robot")
set_dir = os.path.join(out_dir, f"set-{kind_name}")
shutil.rmtree(set_dir, ignore_errors=True)
os.makedirs(set_dir)
scenes, manifest, asked = {}, [], set()
for n in range(SCENES):
    things, target, model, data, masks = scan_scene(rng, n, asked) if SCAN else scene(rng, n)
    asked.add(target)
    if PLAIN:
        picture = bot.PhoneCamera(model).colour(data)
    else:
        import render_real
        picture = render_real.Real(model).picture(data, "phone", *SIZE)
    key = f"{n:02d}"
    Image.fromarray(picture).save(os.path.join(set_dir, key + ".jpg"), quality=95)
    scenes[key] = {"things": [t["kind"] for t in things], "target": target, "masks": masks, "picture": picture, "pair": n % 2 == 1}
    manifest.append({"id": key, "picture": key + ".jpg", "query": "the " + target})
    print(f"scene {n}: {', '.join(t['kind'] for t in things)}; asked for the {target}{' (look-alike pair)' if n % 2 else ''}; its visible outline {int(masks[target].sum())} px", flush=True)
json.dump(manifest, open(os.path.join(set_dir, "set.json"), "w"))
CHANCE = float(np.mean([grown(sc["masks"][sc["target"]], GROW).mean() for sc in scenes.values()]))
print(f"chance level: a point thrown at random lands on the named thing {CHANCE:.1%} of the time (mean area of the grown outline)", flush=True)
if DRY:
    sys.exit(0)

address, token = mac_brain()
os.chdir(ROOT)
pushed = subprocess.run(["tools/push-eye.sh", set_dir, f"robot-{kind_name}"], capture_output=True, text=True)
print("pictures on the phone:", (pushed.stdout + pushed.stderr).strip().splitlines()[-1], flush=True)
before = set(os.listdir("logs"))
run = subprocess.run(["tools/run.sh", "--no-build", "--seconds", str(90 + 30 * SCENES), "--env", f"BRAIN_EYE_SET=robot-{kind_name}",
                      "--env", f"BRAIN_MODEL={PHONE_MODEL}", "--env", f"BRAIN_PET_MAC={address}", "--env", f"BRAIN_PET_MAC_TOKEN={token}"],
                     capture_output=True, text=True)
new = sorted(f for f in set(os.listdir("logs")) - before if f.startswith("run-"))
if run.returncode != 0 or not new:
    sys.exit("phone run failed: " + run.stderr.strip()[-400:])
events = [json.loads(line[6:]) for line in open(os.path.join("logs", new[-1]), errors="replace") if line.startswith("BRAIN {")]
for e in events:
    if e["event"] in ("eye_start", "error"):
        print({k: v for k, v in e.items() if k not in ("t", "free_mb")}, flush=True)
rows = []
for e in events:
    if e["event"] != "eye" or e["id"] not in scenes:
        continue
    sc = scenes[e["id"]]
    row = {"scene": e["id"], "brain": e["brain"], "target": sc["target"], "pair": sc["pair"], "things": sc["things"], "raw": e["output"][:90],
           "ms": e["ms"], "thermal": e.get("thermal", ""), "hit": False, "strict": False, "on": "no point"}
    if e["found"]:
        row.update(judge(e["x"] * SIZE[0], e["y"] * SIZE[1], sc["masks"], sc["target"]), u=e["x"] * SIZE[0], v=e["y"] * SIZE[1])
    rows.append(row)
    print(f"scene {row['scene']} {row['brain']:5} the {row['target']:13} {'HIT ' if row['hit'] else 'miss'} on {row['on']:14} {row['ms']:5} ms "
          f"{row['thermal']:8} {row['raw'][:60]!r}", flush=True)
# every scene with both answers drawn in, to look at afterwards, and one sheet of all of them
tiles = []
for key, sc in scenes.items():
    drawn = Image.fromarray(sc["picture"]).convert("RGB")
    d = ImageDraw.Draw(drawn)
    for r in rows:
        if r["scene"] == key and "u" in r:
            colour = (255, 50, 50) if r["brain"] == "phone" else (40, 140, 255)
            d.ellipse([r["u"] - 16, r["v"] - 16, r["u"] + 16, r["v"] + 16], outline=colour, width=6)
    d.rectangle([0, 0, SIZE[0], 54], fill=(0, 0, 0))
    d.text((14, 10), f"the {sc['target']}", fill=(255, 255, 255), font_size=32)
    drawn.save(os.path.join(out_dir, f"answer-{kind_name}-{key}.jpg"), quality=85)
    tiles.append(drawn.resize((360, 480)))
cols = 6
sheet = Image.new("RGB", (cols * 364, ((len(tiles) + cols - 1) // cols) * 484), "white")
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % cols) * 364, (i // cols) * 484))
sheet.save(os.path.join(out_dir, f"answers-{kind_name}.jpg"), quality=85)

print(f"\n{kind_name} scene, {SCENES} scenes, seed 21 (SYNTHETIC, our own scenes{', scanned real things' if SCAN else ', plain shapes'}); red = phone model, blue = Mac model in "
      f"build/sim/phone-robot/answers-{kind_name}.jpg")
for brain in ("phone", "mac"):
    mine = [r for r in rows if r["brain"] == brain]
    if not mine:
        print(f"{brain:5}: no answers")
        continue
    times = sorted(r["ms"] for r in mine)
    wrong = [f"{r['on']} (for the {r['target']})" for r in mine if not r["hit"]]
    print(f"{brain:5}: on the named thing {share(mine)} (strict outline {sum(r['strict'] for r in mine)}/{len(mine)}); "
          f"scenes without a look-alike {share([r for r in mine if not r['pair']])}, with one {share([r for r in mine if r['pair']])}; "
          f"time median {times[len(times) // 2]} ms, worst {times[-1]} ms; misses landed on: {', '.join(wrong) or 'none'}")
print(f"chance level {CHANCE:.1%} (random point)")
log = os.path.join(ROOT, "logs", f"phone-robot-{kind_name}-{time.strftime('%Y%m%d-%H%M%S')}.json")
json.dump(rows, open(log, "w"), indent=1)
print("log:", log, "  phone log: logs/" + new[-1])
