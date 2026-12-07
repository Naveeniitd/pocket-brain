#!/usr/bin/env python3
"""End to end in a room copied from a phone scan: a spoken-style command, the real brains, the simulated robot.

    .venv/bin/python sim/show_room_brain.py build/twin/<scan>          run: Mac brain, two rounds on the iPhone, film
    .venv/bin/python sim/show_room_brain.py build/twin/<scan> film     film again from the saved answers
    -> build/twin/<scan>/room-brain/room-brain.mp4 and results.json (kept out of git: scan data)

Per job, from a fresh start in the room (coloured mesh from tools/world/depth_to_mesh.py + room_to_mujoco.py), with scanned
real things (Google Scanned Objects, sim/objects.py) on the open floor:
  1. command  the typed command is sent to the Mac brain (tools/pet/brain_server.py /chat, gemma4:12b), which answers with the
              job, the thing and one spoken line (REAL answer and time)
  2. look 1   what the robot's phone back camera sees (simulated picture of the coloured room) goes to the REAL iPhone; its own
              vision model (LFM3-VL-2B) and, over Wi-Fi, the Mac's gemma4:12b point at the thing (REAL answers and times; all
              jobs in one app launch)
  3. drive    the simulator's depth under the Mac's point (the phone's if the Mac gave none) gives a floor position; the robot
              drives there (true pose: ARKit's place on the real robot)
  4. look 2   a close look goes to the iPhone again (second app launch) and both brains point again
  5. pick     the thing's place comes from the close point and depth; its turn and size from one look (sim/see_thing.py) or,
              when that fails, from the simulator (said in the caption); the robot picks it, carries it back, puts it down
The simulation is deterministic, so the film pass re-runs it and checks that its close-look pictures match the ones the brains
saw. Not part of it: hearing (the command is typed), a real LiDAR (the depth is the simulator's, perfect), real motors.
Before it: phone plugged in and unlocked, on the same Wi-Fi as the Mac; the Mac brain is started here if it is not running.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import objects
import robot_v3 as bot
import see_thing
import show_twin_tasks as tasks
import test_twin_drive as twin

bot.set_parts("prototype")
FILM_ONLY = "film" in sys.argv
ROOM_DIR = Path([a for a in sys.argv[1:] if a != "film"][0])
OUT = ROOM_DIR / "room-brain"
NOD = math.radians(50)
SIZE = (bot.PHONE_W, bot.PHONE_H)
PHONE_MODEL, MAC_MODEL = "LFM3-VL-2B-MLX-4bit", "gemma4:12b"
SERVER = "http://127.0.0.1:8765"
# (command, the thing it names, other things on the floor): chosen by hand, a demonstration
JOBS = [("Bolt, bring me the toy dog.", "toy dog", ["green tape", "brown cup"]),
        ("Can you fetch the crayon box for me?", "crayon box", ["toy dog", "purple tape"]),
        ("Go get the green robot toy, please.", "green robot toy", ["brown cup", "crayon box"])]
ASK = ("You are the brain of a small wheeled pet robot with one gripper. The person said: \"{cmd}\"\n"
       "Answer with JSON only, no other text: {{\"action\": one of \"pick\", \"place\", \"go_to\", \"look\", \"say\", "
       "\"thing\": the thing named, as a short noun phrase, \"reply\": one short friendly sentence the robot says}}")


# ---------- the Mac brain ----------
def token():
    return (ROOT / "build" / "pet-brain-token").read_text().strip()


def server_up():
    try:
        urllib.request.urlopen(urllib.request.Request(SERVER + "/ping", headers={"X-Pet-Token": token()}), timeout=3)
        return True
    except OSError:
        return False


def start_server():
    if (ROOT / "build" / "pet-brain-token").exists() and server_up():
        return
    log = open(ROOT / "build" / "ollama.log", "a")
    subprocess.Popen(["ollama", "serve"], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    time.sleep(3)
    log = open(ROOT / "build" / "pet-brain.log", "a")
    subprocess.Popen([str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "tools" / "pet" / "brain_server.py")], cwd=ROOT,
                     stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    for _ in range(120):
        if server_up():
            return
        time.sleep(1)
    sys.exit("the Mac brain did not start: see build/pet-brain.log")


def mac_command(cmd):
    body = json.dumps({"messages": [{"role": "user", "content": ASK.format(cmd=cmd)}], "predict": 120}).encode()
    t0 = time.time()
    req = urllib.request.Request(SERVER + "/chat", body, {"X-Pet-Token": token(), "Content-Type": "application/json"})
    text = ""
    with urllib.request.urlopen(req, timeout=60) as answer:
        for line in answer:
            line = line.strip()
            if line:
                text += json.loads(line).get("message", {}).get("content", "")
    ms = int((time.time() - t0) * 1000)
    try:
        parsed = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:
        parsed = {}
    return {"command": cmd, "raw": text, "ms": ms, "action": parsed.get("action"), "thing": parsed.get("thing"),
            "reply": parsed.get("reply")}


# ---------- the iPhone ----------
def phone_round(pictures, queries, name):
    """Put the pictures on the phone, run its robot-eye screen once (phone model + Mac model over Wi-Fi); answers by job."""
    folder = OUT / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    manifest = []
    for n, (pic, query) in enumerate(zip(pictures, queries)):
        Image.fromarray(pic).save(folder / f"{n:02d}.jpg", quality=95)
        manifest.append({"id": f"{n:02d}", "picture": f"{n:02d}.jpg", "query": query})
    (folder / "set.json").write_text(json.dumps(manifest))
    os.chdir(ROOT)
    pushed = subprocess.run(["tools/push-eye.sh", str(folder), f"room-{name}"], capture_output=True, text=True)
    print("pictures on the phone:", (pushed.stdout + pushed.stderr).strip().splitlines()[-1:], flush=True)
    host = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True).stdout.strip()
    before = set(os.listdir("logs"))
    ran = subprocess.run(["tools/run.sh", "--no-build", "--seconds", str(90 + 30 * len(pictures)), "--env", f"BRAIN_EYE_SET=room-{name}",
                    "--env", f"BRAIN_MODEL={PHONE_MODEL}", "--env", f"BRAIN_PET_MAC=http://{host}.local:8765",
                    "--env", f"BRAIN_PET_MAC_TOKEN={token()}"], capture_output=True, text=True)
    new = sorted(f for f in set(os.listdir("logs")) - before if f.startswith("run-"))
    if not new:
        tail = [l for l in (ran.stdout + ran.stderr).splitlines() if "TOKEN" not in l.upper()][-8:]
        sys.exit("the phone run made no log: is the phone plugged in and unlocked?\n" + "\n".join(tail))
    events = [json.loads(l[6:]) for l in open(Path("logs") / new[-1], errors="replace") if l.startswith("BRAIN {")]
    answers = {}
    for e in events:
        if e["event"] == "eye":
            answers.setdefault(int(e["id"]), {})[e["brain"]] = {"found": e["found"], "x": e.get("x"), "y": e.get("y"), "ms": e["ms"]}
    if sum(len(a) for a in answers.values()) < 2 * len(pictures):
        sys.exit(f"only part of the answers came back: see logs/{new[-1]}")
    return {"log": new[-1], "answers": {str(k): v for k, v in answers.items()}}


# ---------- the room and the things ----------
GRID = np.load(ROOM_DIR / "room-grid.npz")
FREE = twin.free_cells(GRID, clear=0.15)
FREE_SET = {tuple(c) for c in FREE}
CELL, ORIGIN = float(GRID["cell"]), GRID["origin"]


def free_at(x, y):
    return tuple(np.floor((np.array([x, y]) - ORIGIN) / CELL).astype(int)) in FREE_SET


def layout(job):
    """Robot start (open spot, heading towards the most free floor) and places for the things, all in the first picture."""
    import random
    rng = random.Random(7 + job)
    (sx, sy), _ = tasks.open_spot(GRID)
    best = max(np.linspace(-math.pi, math.pi, 24, endpoint=False),
               key=lambda h: sum(free_at(sx + r * math.cos(h + a), sy + r * math.sin(h + a))
                                 for r in np.arange(0.3, 0.9, 0.05) for a in (-0.3, 0, 0.3)))
    heading = float(best)
    model, data = start(sx, sy, heading, [])
    cam = bot.PhoneCamera(model)

    def in_view(x, y, r, h):
        for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            for z in (0.0, h):
                px = cam.world_to_pixel(data, (x + r * math.cos(a), y + r * math.sin(a), z))
                if px is None or not (0.05 * SIZE[0] < px[0] < 0.95 * SIZE[0] and 0.05 * SIZE[1] < px[1] < 0.9 * SIZE[1]):
                    return False
        return True
    kinds = [JOBS[job][1]] + JOBS[job][2]
    for _ in range(300):
        placed = []
        for kind in kinds:
            r, h = objects.scan_size(kind)
            for _ in range(2000):
                d, a = rng.uniform(0.25, 0.75), rng.uniform(-0.6, 0.6)
                x, y = sx + d * math.cos(heading + a), sy + d * math.sin(heading + a)
                if free_at(x, y) and in_view(x, y, r, h) and \
                        all(math.hypot(x - q[1], y - q[2]) > r + objects.scan_reach(q[0]) + 0.03 for q in placed):
                    placed.append((kind, x, y, rng.uniform(0, 2 * math.pi)))
                    break
        if len(placed) == len(kinds):
            return (sx, sy, heading), placed
    sys.exit(f"job {job}: the things do not fit into the first picture")


def start(sx, sy, heading, things):
    model, data = twin.scene(ROOM_DIR, things, cutaway=CUT)
    q = data.joint("base").qpos
    q[0], q[1], q[3:7] = sx, sy, (math.cos(heading / 2), 0, 0, math.sin(heading / 2))
    data.joint("head_nod").qpos = data.actuator("head_nod").ctrl = NOD
    mujoco.mj_forward(model, data)
    bot.step(model, data, 0.6)
    return model, data


CUT = tasks.cutaway(ROOM_DIR)
INSIDE = mujoco.MjvOption()
INSIDE.geomgroup[:] = [1, 1, 1, 0, 1, 0]                          # the whole coloured room, as the phone sees it (no cutaway)


class RoomCamera(bot.PhoneCamera):
    """The phone's back camera, drawing the whole room (the plain PhoneCamera draws the default groups only)."""

    def colour(self, data):
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(data, camera=self.name, scene_option=INSIDE)
        return self.renderer.render().copy()

    def depth(self, data):
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera=self.name, scene_option=INSIDE)
        d = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return d


# ---------- one job, up to a stage ----------
class Film:
    """Frames: outside view (room cut away above 45 cm) | the phone's picture with the brains' points; captions."""

    def __init__(self, model, folder, n0):
        self.r = mujoco.Renderer(model, 720, 1080)
        self.eye = mujoco.Renderer(model, 720, 540)
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.3, 0, -45
        self.out = mujoco.MjvOption()
        self.out.geomgroup[:] = [1, 1, 1, 0, 0, 1]
        self.inn = mujoco.MjvOption()
        self.inn.geomgroup[:] = [1, 1, 1, 0, 1, 0]
        self.folder, self.n, self.steps = folder, n0, 0
        self.caption, self.note, self.rings, self.still = "", "", [], None
        self.font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
        self.small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
        self.look = None

    def frame(self, d):
        bx, by, h = bot.base_pose(d)
        target = np.array([bx, by, 0.08])
        self.look = target if self.look is None else self.look + 0.1 * (target - self.look)
        self.cam.lookat[:] = self.look
        self.cam.azimuth = math.degrees(h) + 180 - 35
        self.r.update_scene(d, self.cam, self.out)
        sheet = Image.new("RGB", (1620, 860), (20, 20, 22))
        sheet.paste(Image.fromarray(self.r.render()), (0, 70))
        if self.still is not None:
            phone = Image.fromarray(self.still).resize((540, 720))
        else:
            self.eye.update_scene(d, "phone", self.inn)
            phone = Image.fromarray(self.eye.render())
        draw = ImageDraw.Draw(phone)
        for u, v, colour, label in self.rings:
            x, y = u * 540, v * 720
            draw.ellipse([x - 16, y - 16, x + 16, y + 16], outline=colour, width=5)
            draw.text((x + 20, y - 12), label, fill=colour, font=self.small)
        sheet.paste(phone, (1080, 70))
        draw = ImageDraw.Draw(sheet)
        draw.text((16, 10), self.caption, fill=(255, 255, 255), font=self.font)
        draw.text((16, 44), "Simulated robot in a room copied from one phone scan; the brains' answers are real", fill=(160, 160, 160), font=self.small)
        draw.text((1092, 76), "robot's phone camera" + (" (picture sent to the brains)" if self.still is not None else ""),
                  fill=(255, 255, 255), font=self.small)
        draw.text((16, 800), self.note, fill=(255, 215, 70), font=self.small)
        sheet.save(self.folder / f"{self.n:05d}.png")
        self.n += 1

    def hook(self, m, d):
        self.steps += 1
        if self.steps % 20 == 0:
            self.frame(d)

    def hold(self, d, seconds):
        for _ in range(int(seconds * 25)):
            self.frame(d)


RED, BLUE = (255, 80, 80), (80, 160, 255)


def see_thing_fallback(spec):
    """True long side, short side, height, turn and middle of a scanned thing (the fallback when one look cannot measure it)."""
    pts = np.array([list(map(float, l.split()[1:4])) for l in open(os.path.join(objects.GSO, spec["scan"], "model.obj")) if l.startswith("v ")])
    xy = pts[:, :2] - pts[:, :2].mean(0)
    axis = np.linalg.eigh(np.cov(xy.T))[1][:, 1]
    side = np.array([-axis[1], axis[0]])
    a, b = xy @ axis, xy @ side
    mid = pts[:, :2].mean(0) + axis * (a.max() + a.min()) / 2 + side * (b.max() + b.min()) / 2
    return (float(a.max() - a.min()), float(b.max() - b.min()), float(pts[:, 2].max())), math.atan2(axis[1], axis[0]), mid


def point_of(answers):
    """The point the robot acts on: the Mac's, else the phone's."""
    for brain in ("mac", "phone"):
        a = answers.get(brain)
        if a and a["found"]:
            return brain, a["x"], a["y"]
    return None, None, None


def rings_of(answers):
    out = []
    for brain, colour, label in (("phone", RED, "iPhone"), ("mac", BLUE, "Mac")):
        a = answers.get(brain)
        if a and a["found"]:
            out.append((a["x"], a["y"], colour, label))
    return out


def times(answers):
    return "   ".join(f"{label}: " + (f"{a['ms'] / 1000:.1f} s" if a and a["found"] else "no point")
                      for label, a in (("iPhone model (red)", answers.get("phone")), ("Mac gemma4 over Wi-Fi (blue)", answers.get("mac"))))


def run_job(j, plan, cmd, look1, look2, film):
    """Run job j. Without look1 answers: return the first picture. Without look2: return the close picture. Else finish."""
    (sx, sy, heading), placed = plan
    things = [objects.scan_thing(k, x, y, yaw) for k, x, y, yaw in placed]
    model, data = start(sx, sy, heading, things)
    spec, body = things[0], data.body(things[0]["name"])
    camera = RoomCamera(model)
    first = camera.colour(data)
    if look1 is None:
        return {"picture": first}
    f = Film(model, film[0], film[1]) if film else None
    if f:
        f.caption, f.note = f'You: "{cmd["command"]}"', "typed (hearing is not part of this film)"
        f.hold(data, 2.0)
        f.caption = f'Mac brain: {cmd["action"]} "{cmd["thing"]}"   Robot says: "{cmd["reply"]}"'
        f.note = f"gemma4:12b on the Mac read the command in {cmd['ms'] / 1000:.1f} s (real answer)"
        f.hold(data, 3.0)
        f.still, f.caption, f.note = first, f'Look 1: both brains point at "{cmd["thing"]}"', "this picture is sent to the real iPhone"
        f.hold(data, 1.5)
        f.rings, f.note = rings_of(look1), times(look1) + "   (real answers, timed on the phone)"
        f.hold(data, 3.5)
    row = {"job": j + 1, "thing": spec["kind"], "command": cmd, "look1": look1}
    brain, u, v = point_of(look1)
    if brain is None:
        row["outcome"] = "no point in look 1"
        if f:
            f.caption = "Neither brain gave a point: the robot does nothing"
            f.hold(data, 3)
        return {"row": row, "film_n": f.n if f else 0}
    depth = camera.depth(data)
    px, py = u * SIZE[0], v * SIZE[1]
    p = camera.pixel_to_world(data, px, py, float(depth[int(min(py, SIZE[1] - 1)), int(min(px, SIZE[0] - 1))]))
    off1 = math.hypot(p[0] - body.xpos[0], p[1] - body.xpos[1])
    row.update(look1_brain=brain, look1_off_mm=round(off1 * 1000), look1_on_thing=off1 < objects.scan_reach(spec["kind"]) + 0.01)
    if f:
        f.caption = f"Depth under the {'Mac' if brain == 'mac' else 'iPhone'} point gives the place on the floor"
        f.note = f"{off1 * 1000:.0f} mm from the thing's middle" + ("" if row["look1_on_thing"] else "  (NOT on the named thing)")
        f.hold(data, 2.0)
        f.still, f.rings = None, []
        f.caption, f.note = f'Driving to the {spec["kind"]}', "wheels and pose simulated (ARKit gives the pose on the real robot)"
        bot.STEP_HOOK = f.hook
    bot.go_near(model, data, p[0], p[1])
    bot.head(model, data, pan=bot.head_pan_towards(data, p[0], p[1]), nod=math.radians(55), seconds=0.4, settle=0.2)
    bot.STEP_HOOK = None
    close = camera.colour(data)
    if look2 is None:
        return {"picture": close}
    if f:
        if look2.get("_check") is not None:
            row["close_picture_same"] = bool(np.abs(close.astype(int) - look2["_check"].astype(int)).mean() < 3.0)
        f.still, f.caption, f.note = close, f'Look 2, from close by: both brains point at "{cmd["thing"]}" again', "sent to the real iPhone"
        f.hold(data, 1.5)
        f.rings, f.note = rings_of(look2), times(look2)
        f.hold(data, 3.0)
    look2 = {k: v for k, v in look2.items() if k != "_check"}
    row["look2"] = look2
    brain, u, v = point_of(look2)
    if brain is None:
        row["outcome"] = "no point in look 2"
        return {"row": row, "film_n": f.n if f else 0}
    depth = camera.depth(data)
    px, py = u * SIZE[0], v * SIZE[1]
    p = camera.pixel_to_world(data, px, py, float(depth[int(min(py, SIZE[1] - 1)), int(min(px, SIZE[0] - 1))]))
    off2 = math.hypot(p[0] - body.xpos[0], p[1] - body.xpos[1])
    row.update(look2_brain=brain, look2_off_mm=round(off2 * 1000), look2_on_thing=off2 < objects.scan_reach(spec["kind"]) + 0.01)
    seen, why = see_thing.measure(close, depth, camera.world_points(data, depth), camera.position(data), camera.ray(data),
                                  int(min(px, SIZE[0] - 1)), int(min(py, SIZE[1] - 1)))
    dims, turn, mid = see_thing_fallback(spec)
    m = body.xmat.reshape(3, 3)
    byaw = math.atan2(m[1, 0], m[0, 0])
    true_at = body.xpos[:2] + np.array([[math.cos(byaw), -math.sin(byaw)], [math.sin(byaw), math.cos(byaw)]]) @ mid
    if seen and math.hypot(seen["x"] - true_at[0], seen["y"] - true_at[1]) < 0.012 and abs(seen["width"] - dims[1]) < 0.012:
        fake, at, yaw, how = dict(spec, shape="box", dims=(seen["length"], seen["width"], seen["top"])), (seen["x"], seen["y"]), seen["yaw"], "measured from the close look"
    else:
        fake, at, yaw, how = dict(spec, shape="box", dims=dims), (float(true_at[0]), float(true_at[1])), byaw + turn, \
            "TRUE values from the simulator (the close look " + ("could not measure it" if not seen else "measured it wrongly") + ")"
    row["grip_from"] = "look" if how.startswith("measured") else "true values"
    if f:
        f.still, f.rings = None, []
        f.caption, f.note = f'Picking up the {spec["kind"]}', f"grip place, turn and width: {how}"
        bot.STEP_HOOK = f.hook
    z0 = body.xpos[2]
    plan_ok, too = objects.grasp_plan(fake)
    if plan_ok is None:
        row["outcome"] = f"too wide for the gripper ({too})"
        if f:
            f.caption = f"The {spec['kind']} is too wide for the 40 mm gripper"
            bot.step(model, data, 2.0)
    else:
        ok, why = objects.pick_thing(model, data, fake, at=at, yaw=yaw)
        bot.step(model, data, 0.4)
        if not (ok and body.xpos[2] - z0 > 0.02):
            row["outcome"] = f"pick failed ({why or 'slipped'})"
            if f:
                f.caption = f"The {spec['kind']} was NOT picked ({why or 'it slipped out of the gripper'})"
                bot.step(model, data, 2.0)
        else:
            objects.carry_pose(model, data, fake)
            if f:
                f.caption, f.note = f"Bringing the {spec['kind']} back to where the robot started", ""
            bot.head(model, data, pan=0.0, nod=NOD, seconds=0.3, settle=0.0)
            drop = (sx + 0.05 * math.cos(heading), sy + 0.05 * math.sin(heading))
            bot.go_near(model, data, *drop)
            still = body.xpos[2] - z0 > 0.02
            reached = objects.put_down(model, data, fake, *drop)
            if not reached:                                       # spot out of the arm's reach: come at it again once
                bot.go_near(model, data, *drop)
                reached = objects.put_down(model, data, fake, *drop)
            bot.move_arm(model, data, bot.FOLD, 0.9)
            bot.step(model, data, 0.8)
            miss = math.hypot(body.xpos[0] - drop[0], body.xpos[1] - drop[1])
            on_floor = bool(body.xpos[2] < z0 + 0.01)
            outcome = ("dropped on the way" if not still else "brought and put down" if reached and on_floor
                       else "brought, but not put down (spot out of reach)")
            row.update(outcome=outcome, put_down_off_mm=round(miss * 1000), put_down_reached=bool(reached), on_floor=on_floor)
            if f:
                f.caption = f"The {spec['kind']}: " + (f"put down {miss * 1000:.0f} mm from the spot" if outcome == "brought and put down" else outcome)
    if f:
        bot.step(model, data, 1.2)
        bot.STEP_HOOK = None
        f.hold(data, 1.0)
    return {"row": row, "film_n": f.n if f else 0}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    saved_file = OUT / "answers.json"
    plans = [layout(j) for j in range(len(JOBS))]
    if not FILM_ONLY:
        start_server()
        cmds = []
        for cmd, _, _ in JOBS:
            cmds.append(mac_command(cmd))
            print("command:", cmds[-1], flush=True)
        queries = ["the " + (c["thing"] or k).removeprefix("the ") for c, (_, k, _) in zip(cmds, JOBS)]
        first = [run_job(j, plans[j], cmds[j], None, None, None)["picture"] for j in range(len(JOBS))]
        r1 = phone_round(first, queries, "look1")
        print("look 1:", r1, flush=True)
        close = [run_job(j, plans[j], cmds[j], r1["answers"].get(str(j), {}), None, None).get("picture") for j in range(len(JOBS))]
        todo = [j for j in range(len(JOBS)) if close[j] is not None]
        r2 = phone_round([close[j] for j in todo], [queries[j] for j in todo], "look2")
        r2["answers"] = {str(todo[int(k)]): v for k, v in r2["answers"].items()}
        print("look 2:", r2, flush=True)
        saved_file.write_text(json.dumps({"commands": cmds, "queries": queries, "look1": r1, "look2": r2}, indent=1))
    saved = json.loads(saved_file.read_text())
    frames = OUT / "frames"
    shutil.rmtree(frames, ignore_errors=True)
    frames.mkdir()
    n, rows = 0, []
    for j in range(len(JOBS)):
        look2 = saved["look2"]["answers"].get(str(j))
        if look2 is not None:
            pic = OUT / "look2" / f"{sorted(saved['look2']['answers']).index(str(j)):02d}.jpg"
            look2 = dict(look2, _check=np.asarray(Image.open(pic)) if pic.exists() else None)
        res = run_job(j, plans[j], saved["commands"][j], saved["look1"]["answers"].get(str(j), {}), look2 or {}, (frames, n))
        n = res["film_n"] or n
        rows.append(res["row"])
        print(json.dumps(res["row"], default=str), flush=True)
    video = OUT / "room-brain.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", str(frames / "%05d.png"),
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    (OUT / "results.json").write_text(json.dumps({"phone_logs": [saved["look1"]["log"], saved["look2"]["log"]], "jobs": rows},
                                                 indent=1, default=str))
    print("video:", video, f"{n / 25:.0f} s")


if __name__ == "__main__":
    main()
