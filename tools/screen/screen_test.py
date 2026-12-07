"""Shared helper for automated tests that use the Mac screen as the robot's world.

run_screen_test(name, scenes, env) launches RobotBrain on the phone, waits for
the model to load, shows the scenes full-screen (build/show), and returns:
  shows: [(utc_seconds, index, label)]      what was on screen, and when
  runs:  [generate events], each with 'seen_at' (when its frame was captured)
         and 'scene' (index of the scene on screen then, None if unsure)
The phone must be plugged in, unlocked, and facing the Mac screen.
"""
import datetime
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARGIN_S = 1.0  # ignore frames captured this close to a scene change


def _seconds(iso):
    return datetime.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def _events(path):
    out = []
    if os.path.exists(path):
        for line in open(path, errors="replace"):
            if line.startswith("BRAIN {"):
                try:
                    out.append(json.loads(line[6:]))
                except json.JSONDecodeError:
                    pass
    return out


def build_show():
    binary = os.path.join(ROOT, "build", "show")
    source = os.path.join(ROOT, "tools", "screen", "show.swift")
    if not os.path.exists(binary) or os.path.getmtime(binary) < os.path.getmtime(source):
        subprocess.run(["swiftc", "-swift-version", "5", "-O", "-o", binary, source], check=True)
    return binary


def run_screen_test(name, scenes, env, lead_in_s=4):
    os.chdir(ROOT)
    show = build_show()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    schedule = os.path.join("build", f"{name}-schedule.json")
    json.dump(scenes, open(schedule, "w"))
    total = sum(s["seconds"] for s in scenes)

    before = set(os.listdir("logs"))
    command = ["tools/run.sh", "--no-build", "--seconds", str(int(total + lead_in_s + 60))]
    for key, value in env.items():
        command += ["--env", f"{key}={value}"]
    runner = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

    log = None
    deadline = time.time() + 60
    while time.time() < deadline:
        if runner.poll() is not None:
            sys.exit("app launch failed: " + runner.stderr.read().strip())
        new = [f for f in set(os.listdir("logs")) - before if f.startswith("run-")]
        if new:
            log = os.path.join("logs", new[0])
            if any(e["event"] == "model_loaded" for e in _events(log)):
                break
        time.sleep(0.5)
    else:
        runner.terminate()
        sys.exit("model did not load within 60 s")

    time.sleep(lead_in_s)
    shown = subprocess.run([show, schedule], capture_output=True, text=True)
    time.sleep(2)
    runner.terminate()
    runner.wait()
    subprocess.run(["pkill", "-f", "devicectl device process launch"], check=False)

    shows = []
    for line in shown.stdout.splitlines():
        if line.startswith("SHOW "):
            _, when, index, label = line.split(" ", 3)
            shows.append((_seconds(when), int(index), label))
    end = shows[-1][0] + scenes[-1]["seconds"]

    final_log = os.path.join("logs", f"{name}-{stamp}.log")
    os.rename(log, final_log)
    with open(os.path.join("logs", f"{name}-{stamp}.shown.txt"), "w") as handle:
        handle.write(shown.stdout)

    runs = []
    for event in _events(final_log):
        if event["event"] != "generate":
            continue
        seen = _seconds(event["t"]) - event["total_ms"] / 1000
        event["seen_at"] = seen
        event["scene"] = None
        for i, (start, index, _) in enumerate(shows):
            stop = shows[i + 1][0] if i + 1 < len(shows) else end
            if start + MARGIN_S <= seen <= stop - 0.2:
                event["scene"] = index
        if shows[0][0] <= seen <= end:
            runs.append(event)
    return shows, runs, final_log
