#!/usr/bin/env python3
"""Video: the two real brains look at scanned real things through the simulated robot's camera, and the simulated robot acts.

  .venv/bin/python sim/show_brain_scan.py          make the pictures, ask the brains on the phone, film
  .venv/bin/python sim/show_brain_scan.py film     film again with the answers of the last run (build/sim/brain-scan/answers.json)
  -> build/sim/show-brain-scan.mp4 (copy: docs/sim-brain-scan.mp4)

A DEMONSTRATION of 4 chosen scenes, not a test (the test is sim/test_phone_robot.py scan, experiment E5).
What is real: the pictures of each scene (what the robot's phone camera would see, scanned real things from Google Scanned Objects,
photographed room) are put on the REAL iPhone; the app's robot-eye screen asks the phone's own model (LFM3-VL-2B) and, over Wi-Fi,
the Mac's model (gemma4:12b) to point at the named thing. Their points and times in the video are those answers.
What is simulated: the robot, the desk, the things, the camera and the depth picture (a perfect one, not a LiDAR's).
The robot acts on the MAC brain's point: depth turns the point into a desk position, it drives there, looks again
(sim/see_thing.py measures the thing's place, turn and size from one look; if that fails the true values are used and the
caption says so), and picks it up if it fits the 40 mm gripper. Things that are too wide are driven to and touched from above.
The spoken sentence is only a caption: hearing and the choice of the job are not part of this video.
"""
import json
import math
import os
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
os.environ["ROBOT_SCENE"] = "room"
import objects
import render_real
import robot_v3 as bot
import see_thing

bot.set_parts("prototype")
NOD = math.radians(50)
SIZE = (bot.PHONE_W, bot.PHONE_H)
PHONE_MODEL, MAC_MODEL = "LFM3-VL-2B-MLX-4bit", "gemma4:12b"
# target first, then what else stands on the desk (chosen by hand; a demonstration). Places are drawn at random (seed 5) until
# every thing lies wholly inside the first picture and nothing touches, as in sim/test_phone_robot.py.
KINDS = [["toy dog", "brown cup", "green tape", "red scissors"],
         ["crayon box", "toy dog", "purple tape", "brown dinosaur"],
         ["green robot toy", "green tape", "toy dog", "brown cup"],
         ["brown cup", "crayon box", "toy dog", "green tape"]]          # the cup is too wide for the gripper: shown on purpose


def layouts():
    import random
    rng = random.Random(5)
    model, data = bot.build([], nod=NOD)
    mujoco.mj_forward(model, data)
    cam = bot.PhoneCamera(model)

    def in_view(x, y, r, h):
        for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            for z in (0.0, h):
                px = cam.world_to_pixel(data, (x + r * math.cos(a), y + r * math.sin(a), z))
                if px is None or not (0.03 * SIZE[0] < px[0] < 0.97 * SIZE[0] and 0.03 * SIZE[1] < px[1] < 0.92 * SIZE[1]):
                    return False
        return True
    scenes = []
    for kinds in KINDS:
        for restart in range(300):
            placed = []
            for kind in sorted(kinds, key=lambda k: -objects.scan_reach(k)):      # the biggest first: it has the fewest places
                r, h = objects.scan_size(kind)
                for _ in range(3000):
                    x, y = rng.uniform(0.05, 0.65), rng.uniform(-0.30, 0.30)
                    if in_view(x, y, r, h) and all(math.hypot(x - q[1], y - q[2]) > r + objects.scan_reach(q[0]) + 0.015 for q in placed):
                        placed.append((kind, x, y, rng.uniform(0, 2 * math.pi)))
                        break
            if len(placed) == len(kinds):
                scenes.append(sorted(placed, key=lambda q: kinds.index(q[0])))
                break
        else:
            sys.exit(f"these things do not fit into one picture together: {kinds}")
    return scenes


SCENES = layouts()
if "layout" in sys.argv:                      # only show where the things were put
    for s in SCENES:
        print([(k, round(x, 2), round(y, 2)) for k, x, y, _ in s])
    sys.exit(0)
DROP = (0.10, -0.38)
out_dir = os.path.join(bot.BUILD, "brain-scan")
set_dir = os.path.join(out_dir, "set")
answers_file = os.path.join(out_dir, "answers.json")


def build(n):
    things = [objects.scan_thing(k, x, y, yaw) for k, x, y, yaw in SCENES[n]]
    model, data = bot.build(things, nod=NOD)
    for _ in range(400):
        mujoco.mj_step(model, data)
    return things, model, data


# ---- 1. pictures, 2. the brains on the real phone ----
if "film" not in sys.argv:
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(set_dir)
    manifest = []
    for n in range(len(SCENES)):
        things, model, data = build(n)
        Image.fromarray(render_real.Real(model).picture(data, "phone", *SIZE)).save(os.path.join(set_dir, f"{n:02d}.jpg"), quality=95)
        manifest.append({"id": f"{n:02d}", "picture": f"{n:02d}.jpg", "query": "the " + SCENES[n][0][0]})
    json.dump(manifest, open(os.path.join(set_dir, "set.json"), "w"))
    token = open(os.path.join(ROOT, "build", "pet-brain-token")).read().strip()
    try:
        urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765/ping", headers={"X-Pet-Token": token}), timeout=3)
    except OSError:
        sys.exit("the Mac brain is not running: start tools/pet/brain_server.py first")
    name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True).stdout.strip()
    os.chdir(ROOT)
    pushed = subprocess.run(["tools/push-eye.sh", set_dir, "brain-scan"], capture_output=True, text=True)
    print("pictures on the phone:", (pushed.stdout + pushed.stderr).strip().splitlines()[-1], flush=True)
    before = set(os.listdir("logs"))
    subprocess.run(["tools/run.sh", "--no-build", "--seconds", str(90 + 30 * len(SCENES)), "--env", "BRAIN_EYE_SET=brain-scan",
                    "--env", f"BRAIN_MODEL={PHONE_MODEL}", "--env", f"BRAIN_PET_MAC=http://{name}.local:8765",
                    "--env", f"BRAIN_PET_MAC_TOKEN={token}"], capture_output=True, text=True)
    new = sorted(f for f in set(os.listdir("logs")) - before if f.startswith("run-"))
    if not new:
        sys.exit("the phone run made no log: is the phone plugged in and unlocked?")
    events = [json.loads(line[6:]) for line in open(os.path.join("logs", new[-1]), errors="replace") if line.startswith("BRAIN {")]
    answers = [{"scene": int(e["id"]), "brain": e["brain"], "found": e["found"], "x": e.get("x"), "y": e.get("y"), "ms": e["ms"]}
               for e in events if e["event"] == "eye"]
    json.dump({"phone_log": new[-1], "answers": answers}, open(answers_file, "w"), indent=1)
    for a in answers:
        print(a, flush=True)
    if len(answers) < 2 * len(SCENES):
        sys.exit(f"only {len(answers)} of {2 * len(SCENES)} answers came back: see logs/{new[-1]}")

saved = json.load(open(answers_file))
answers = saved["answers"]

# ---- 3. film ----
frames = os.path.join(bot.BUILD, "show-brain-scan-frames")
shutil.rmtree(frames, ignore_errors=True)
os.makedirs(frames)
cam = mujoco.MjvCamera()
state = {"step": 0, "frame": 0, "caption": "", "note": "", "look": np.array([0.3, 0.0, 0.05]), "real": None, "rings": []}
RED, BLUE = (255, 70, 70), (60, 150, 255)


def sheet_of(d, phone_picture=None):
    cam.lookat[:] = state["look"]
    sheet = Image.new("RGB", (1500, 830), (20, 20, 22))
    sheet.paste(Image.fromarray(state["real"].picture(d, cam, 960, 720)), (0, 60))
    small = Image.fromarray(state["real"].picture(d, "phone", 540, 720)) if phone_picture is None else phone_picture.resize((540, 720))
    draw = ImageDraw.Draw(small)
    for u, v, colour in state["rings"]:
        x, y = u * 540, v * 720
        draw.ellipse([x - 14, y - 14, x + 14, y + 14], outline=colour, width=5)
    sheet.paste(small, (960, 60))
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 12), state["caption"], fill=(255, 255, 255), font_size=28)
    draw.text((16, 788), state["note"], fill=(255, 215, 70), font_size=21)
    draw.text((975, 68), "what the robot's phone camera sees", fill=(255, 255, 255), font_size=18)
    return sheet


def record(m, d):
    state["step"] += 1
    if state["step"] % 30:
        return
    state["look"] += 0.08 * (np.array([*d.body("base").xpos[:2], 0.05]) + [0.14, 0.0, 0] - state["look"])
    sheet_of(d).save(os.path.join(frames, f"{state['frame']:05d}.png"))
    state["frame"] += 1


def hold(d, seconds, picture=None):
    """The same picture for a while (the simulation does not run): for reading."""
    sheet = sheet_of(d, picture)
    for _ in range(int(seconds * 25)):
        sheet.save(os.path.join(frames, f"{state['frame']:05d}.png"))
        state["frame"] += 1


def say(caption, note=None):
    state["caption"] = caption
    if note is not None:
        state["note"] = note
    print(caption, "|", state["note"], flush=True)


def true_box(spec):
    """The thing's true long side, short side, height and turn (from its mesh): the fallback when one look cannot measure it."""
    pts = np.array([list(map(float, l.split()[1:4])) for l in open(os.path.join(objects.GSO, spec["scan"], "model.obj")) if l.startswith("v ")])
    xy = pts[:, :2] - pts[:, :2].mean(0)
    axis = np.linalg.eigh(np.cov(xy.T))[1][:, 1]
    side = np.array([-axis[1], axis[0]])
    a, b = xy @ axis, xy @ side
    mid = pts[:, :2].mean(0) + axis * (a.max() + a.min()) / 2 + side * (b.max() + b.min()) / 2
    return (float(a.max() - a.min()), float(b.max() - b.min()), float(pts[:, 2].max())), math.atan2(axis[1], axis[0]), mid


results = []
for n in range(len(SCENES)):
    target = SCENES[n][0][0]
    things, model, data = build(n)
    spec = things[0]
    body = data.body(spec["name"])
    state["real"] = render_real.Real(model)
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 1.05, 150, -30
    state["rings"], state["look"] = [], np.array([0.3, 0.0, 0.05])
    camera = bot.PhoneCamera(model)
    first = Image.open(os.path.join(set_dir, f"{n:02d}.jpg"))
    mine = {a["brain"]: a for a in answers if a["scene"] == n}
    bot.STEP_HOOK = None
    say(f'Scene {n + 1} of {len(SCENES)}.  You: "Bolt, get the {target}."', "This picture is sent to the real iPhone; its model and the Mac's model are asked to point.")
    hold(data, 2.5, first)
    notes = []
    for brain, colour, label in (("phone", RED, "iPhone model (red)"), ("mac", BLUE, "Mac model over Wi-Fi (blue)")):
        a = mine.get(brain)
        if a and a["found"]:
            state["rings"].append((a["x"], a["y"], colour))
            notes.append(f"{label}: {a['ms'] / 1000:.1f} s")
        else:
            notes.append(f"{label}: no point")
    say(f'Both brains point at "the {target}"', "   ".join(notes) + "   (real answers, measured on the phone)")
    hold(data, 3.5, first)
    row = {"scene": n + 1, "target": target, "phone_ms": mine.get("phone", {}).get("ms"), "mac_ms": mine.get("mac", {}).get("ms")}
    a = mine.get("mac")
    if not (a and a["found"]):
        say(f"The Mac brain gave no point for the {target}: the robot does nothing")
        hold(data, 3, first)
        results.append(dict(row, outcome="no point"))
        continue
    # the point becomes a place on the desk
    u, v = a["x"] * SIZE[0], a["y"] * SIZE[1]
    depth = camera.depth(data)
    p = camera.pixel_to_world(data, u, v, float(depth[int(min(v, SIZE[1] - 1)), int(min(u, SIZE[0] - 1))]))
    off = math.hypot(p[0] - body.xpos[0], p[1] - body.xpos[1])
    on_target = off < objects.scan_reach(target) + 0.01
    row.update(point_off_mm=round(off * 1000), on_target=on_target)
    say("Depth at the Mac brain's point gives the place on the desk",
        f"{p[0] * 100:.0f} cm ahead, {abs(p[1]) * 100:.0f} cm to the {'left' if p[1] > 0 else 'right'}; {off * 1000:.0f} mm from the thing's middle"
        + ("" if on_target else "  (NOT on the named thing)"))
    hold(data, 2.5, first)
    state["rings"] = []
    bot.STEP_HOOK = record
    say(f"Driving to the {target}", "simulated robot; the head turns to keep the thing in view")
    bot.go_near(model, data, p[0], p[1])
    bot.head(model, data, pan=bot.head_pan_towards(data, p[0], p[1]), nod=math.radians(55), seconds=0.4, settle=0.2)
    # second look from close by: measure the thing where the first point now shows in the picture
    picture, depth = state["real"].picture(data, "phone", *SIZE), camera.depth(data)
    px = camera.world_to_pixel(data, p)
    seen, why = (None, "the point is out of view") if px is None else see_thing.measure(
        picture, depth, camera.world_points(data, depth), camera.position(data), camera.ray(data), int(px[0]), int(px[1]))
    dims, turn, mid = true_box(spec)
    m = body.xmat.reshape(3, 3)
    byaw = math.atan2(m[1, 0], m[0, 0])
    true_at = body.xpos[:2] + np.array([[math.cos(byaw), -math.sin(byaw)], [math.sin(byaw), math.cos(byaw)]]) @ mid
    if seen and math.hypot(seen["x"] - true_at[0], seen["y"] - true_at[1]) < 0.012 and abs(seen["width"] - dims[1]) < 0.012:
        fake, at, yaw, how = dict(spec, shape="box", dims=(seen["length"], seen["width"], seen["top"])), (seen["x"], seen["y"]), seen["yaw"], "measured from one close look"
    else:
        fake, at, yaw, how = dict(spec, shape="box", dims=dims), (float(true_at[0]), float(true_at[1])), byaw + turn, \
            "TRUE values from the simulator (one look " + (f"was off: {why}" if not seen else "measured it wrongly") + ")"
    row["grip_from"] = "look" if how.startswith("measured") else "true values"
    plan, too = objects.grasp_plan(fake)
    z0 = body.xpos[2]
    if plan is None:
        bx, by = bot.to_base_frame(data, at[0], at[1])
        q = bot.arm_angles(bx, by, fake["dims"][2] + 0.03)
        say(f"The {target} is too wide for the gripper ({too}): " + ("touching it instead" if q is not None else "not picked, and too far to touch from here"),
            f"size and place: {how}")
        if q is not None:
            bot.move_arm(model, data, q, 1.2)
            bot.step(model, data, 1.2)
        bot.move_arm(model, data, bot.FOLD, 0.9)
        results.append(dict(row, outcome="too wide, touched" if q is not None else "too wide, out of reach"))
    else:
        say(f"Picking up the {target}", f"grip place, turn and width: {how}")
        ok, why = objects.pick_thing(model, data, fake, at=at, yaw=yaw)
        bot.step(model, data, 0.4)
        lifted = ok and body.xpos[2] - z0 > 0.02
        if not lifted:
            say(f"The {target} was NOT picked ({why or 'slipped out of the gripper'})")
            bot.step(model, data, 2.0)
            results.append(dict(row, outcome="pick failed"))
        else:
            objects.carry_pose(model, data, fake)
            say(f"Carrying the {target} to the side and putting it down")
            bot.head(model, data, pan=0.0, nod=NOD, seconds=0.3, settle=0.0)
            bot.go_near(model, data, *DROP)
            still = body.xpos[2] - z0 > 0.02
            objects.put_down(model, data, fake, *DROP)
            bot.move_arm(model, data, bot.FOLD, 0.9)
            miss = math.hypot(body.xpos[0] - DROP[0], body.xpos[1] - DROP[1])
            say(f"The {target}: " + (f"put down {miss * 1000:.0f} mm from the chosen spot" if still else "dropped on the way"))
            results.append(dict(row, outcome="picked and put down" if still else "dropped", put_down_off_mm=round(miss * 1000)))
    bot.step(model, data, 1.5)
    bot.STEP_HOOK = None

out = os.path.join(bot.BUILD, "show-brain-scan.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", os.path.join(frames, "%05d.png"),
                "-pix_fmt", "yuv420p", "-vf", "scale=1500:830", out], check=True)
shutil.copy(out, os.path.join(bot.ROOT, "docs", "sim-brain-scan.mp4"))
json.dump({"phone_log": saved["phone_log"], "results": results}, open(os.path.join(out_dir, "results.json"), "w"), indent=1)
for r in results:
    print(r)
print("video:", out, f"{state['frame'] / 25:.0f} s; phone log logs/{saved['phone_log']}")
