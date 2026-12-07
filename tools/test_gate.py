#!/usr/bin/env python3
"""The gate experiment on the screen rig.

  .venv/bin/python tools/test_gate.py measure|gated|always [seed] [events] [--env KEY=VALUE ...]

Shows a grey "desk" full-screen on the Mac and adds, moves and removes things of five sizes at random
moments (the seed fixes the script, so a run can be repeated). The phone faces the screen and runs the
app in gate mode (app/RobotBrain/PetGate.swift). Reports, per change: the gate's peak score, whether it
woke, the delay; and for the still time: the largest score, false wakes, looks at the scene model.
The scenes are SYNTHETIC (coloured boxes): exact ground truth, but not real-world pictures.
Phone: plugged in, unlocked, facing the Mac screen. The Mac brain must run for gated/always
(tools/pet/run_mac_brain.sh starts it; this script passes the address and secret on).
"""
import datetime
import json
import os
import random
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "screen"))
from screen_test import _events, _seconds, build_show

args = [a for a in sys.argv[1:] if not a.startswith("--")]
extra = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--env"]
args = [a for a in args if a not in extra]
mode = args[0] if args else "measure"
seed = int(args[1]) if len(args) > 1 else 1
count = int(args[2]) if len(args) > 2 else 24
DESK = "#8A8A80"
# name: (width, height as shares of the screen, colours). Share of the screen's area in the comment.
THINGS = {"mug": (0.18, 0.30, ["#B02020", "#207040"]),       # 5.4 %
          "book": (0.12, 0.16, ["#204080", "#704010"]),      # 1.9 %
          "pen": (0.14, 0.012, ["#1030C0", "#101010"]),      # 0.17 %
          "coin": (0.02, 0.035, ["#C0A020", "#404040"]),     # 0.07 %
          "dot": (0.008, 0.014, ["#101010"])}                # 0.011 %, reported but not required
rng = random.Random(seed)
on_desk, scenes = {}, [{"label": "start", "seconds": 14, "background": DESK, "objects": []}]


def place(name):
    w, h, colours = THINGS[name]
    return {"x": round(rng.uniform(0.05, 0.95 - w), 3), "y": round(rng.uniform(0.08, 0.92 - h), 3), "w": w, "h": h,
            "color": rng.choice(colours)}


for _ in range(count):
    name = rng.choice(list(THINGS))
    if name in on_desk:
        if rng.random() < 0.5:
            del on_desk[name]
            what = "removed"
        else:
            on_desk[name] = place(name)
            what = "moved"
    else:
        on_desk[name] = place(name)
        what = "added"
    scenes.append({"label": f"{name} {what}", "seconds": round(rng.uniform(6, 14), 1), "background": DESK,
                   "objects": list(on_desk.values())})

os.chdir(ROOT)
show = build_show()
schedule = os.path.join("build", f"gate-schedule-{seed}.json")
json.dump(scenes, open(schedule, "w"))
total = sum(s["seconds"] for s in scenes)
env = {"BRAIN_GATE": mode}
if mode != "measure":
    env["BRAIN_PET_MAC"] = f"http://{subprocess.run(['scutil', '--get', 'LocalHostName'], capture_output=True, text=True).stdout.strip()}.local:8765"
    env["BRAIN_PET_MAC_TOKEN"] = open("build/pet-brain-token").read().strip()
env.update(dict(e.split("=", 1) for e in extra))
before = set(os.listdir("logs"))
command = ["tools/run.sh", "--no-build", "--seconds", str(int(total + 90))]
for k, v in env.items():
    command += ["--env", f"{k}={v}"]
runner = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
log, deadline = None, time.time() + 60
while time.time() < deadline:
    if runner.poll() is not None:
        sys.exit("app launch failed: " + runner.stderr.read().strip()[-300:])
    new = [f for f in set(os.listdir("logs")) - before if f.startswith("run-")]
    if new:
        log = os.path.join("logs", new[0])
        if any(e["event"] == "gate_ready" for e in _events(log)):
            break
    time.sleep(0.5)
else:
    runner.terminate()
    sys.exit("the gate did not get ready within 60 s (phone unlocked? facing the screen?)")
shown = subprocess.run([show, schedule], capture_output=True, text=True)
time.sleep(4)
runner.terminate()
runner.wait()
subprocess.run(["pkill", "-f", "devicectl device process launch"], check=False)
stamp = time.strftime("%Y%m%d-%H%M%S")
final = os.path.join("logs", f"gate-{mode}-s{seed}-{stamp}.log")
os.rename(log, final)
open(final.replace(".log", ".shown.txt"), "w").write(shown.stdout)

shows = []
for line in shown.stdout.splitlines():
    if line.startswith("SHOW "):
        _, when, index, label = line.split(" ", 3)
        shows.append((_seconds(when), int(index), label))
start, end = shows[0][0], shows[-1][0] + scenes[-1]["seconds"]
events = _events(final)
checks = [(_seconds(e["t"]), e) for e in events if e["event"] == "gate" and start + 1 <= _seconds(e["t"]) <= end]
looks = [(_seconds(e["t"]), e) for e in events if e["event"] == "gate_look" and start <= _seconds(e["t"]) <= end + 3]
changes = shows[1:]
AFTER = 2.5          # a change shows in the half-second it happens in or the next ones


def near(t):
    return any(c - 0.6 <= t <= c + AFTER + 1.0 for c, _, _ in changes)


still = [e for t, e in checks if not near(t)]
still_scores = sorted(e["score"] for e in still)
print(f"mode {mode}  seed {seed}  {len(changes)} changes in {end - start:.0f} s  log {final}")
print(f"still half-seconds: {len(still)}  score median {still_scores[len(still_scores) // 2]:.1f}  "
      f"p99 {still_scores[int(len(still_scores) * 0.99) - 1]:.1f}  max {still_scores[-1]:.1f}  "
      f"largest still change {max(e['change'] for e in still):.4f}")
print(f"{'change':14} {'peak score':>10} {'peak change':>11} {'woke after s':>12} {'answer after s':>14}")
missed, below = [], []
for when, index, label in changes:
    here = [(t, e) for t, e in checks if when - 0.6 <= t <= when + AFTER]
    peak = max((e["score"] for _, e in here), default=0)
    change = max((e["change"] for _, e in here), default=0)
    woke = next((t - when for t, e in here if e["woke"]), None)
    answer = next((t - when for t, e in looks if when <= t <= when + 8), None)
    small = label.startswith("dot")
    if peak <= still_scores[-1] and not small:
        below.append(label)
    if mode != "measure" and woke is None and not small:
        missed.append(label)
    print(f"{label:14} {peak:10.1f} {change:11.4f} {('%.2f' % woke) if woke is not None else '-':>12} "
          f"{('%.2f' % answer) if answer is not None else '-':>14}{'   (dot: not required)' if small else ''}")
false_wakes = sum(1 for e in still if e["woke"])
print(f"\nchanges (coin size and up) scoring below the largest still score: {len(below)} {below}")
if mode != "measure":
    print(f"missed changes (no wake): {len(missed)} {missed}   false wakes while still: {false_wakes}")
    times = sorted(e["ms"] for _, e in looks)
    print(f"looks at the scene model: {len(looks)} ({len(looks) / (end - start) * 60:.1f} a minute)"
          + (f"  answer time median {times[len(times) // 2]} ms" if times else ""))
stats = [e for e in events if e["event"] == "gate_stat"]
if stats:
    print(f"battery {stats[0]['battery']:.2f} -> {stats[-1]['battery']:.2f}; heat states seen: {sorted(set(e['thermal'] for e in events))}")
