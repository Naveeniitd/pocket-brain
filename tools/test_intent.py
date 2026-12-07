#!/usr/bin/env python3
"""Automatic test of the text-only action chooser (Apple's on-device language
model picks look / go_to / pick / place / say from the command text).

  tools/test_intent.py mac      run on this Mac (fast check of the prompt)
  tools/test_intent.py phone    run on the iPhone (the result that counts)

Commands and expected answers: tools/action_commands.json (30 commands; the
same ones FastVLM was scored on). The chooser itself is
app/RobotBrain/ActionChooser.swift. Phone: plugged in and unlocked; needs
Apple Intelligence switched on. No screen scene is needed.
"""
import json
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
where = sys.argv[1] if len(sys.argv) > 1 else "mac"
items = json.load(open("tools/action_commands.json"))
stamp = time.strftime("%Y%m%d-%H%M%S")
answers, note = {}, ""

if where == "mac":
    subprocess.run(["xcrun", "swiftc", "-O", "-o", "build/intent-mac",
                    "app/RobotBrain/ActionChooser.swift", "tools/intent/main.swift"], check=True)
    out = subprocess.run(["build/intent-mac", "tools/action_commands.json"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("AVAILABILITY"):
            note = line
        if line.startswith("ROW "):
            row = json.loads(line[4:])
            answers[row["command"]] = row
else:
    before = set(os.listdir("logs"))
    result = subprocess.run(
        ["tools/run.sh", "--no-build", "--seconds", "240", "--env",
         "BRAIN_INTENT_COMMANDS=" + json.dumps([i["command"] for i in items])]
        + [x for pair in sys.argv[2:] for x in ("--env", pair)],   # e.g. BRAIN_INTENT_MODE=plan
        capture_output=True, text=True)
    new = [f for f in set(os.listdir("logs")) - before if f.startswith("run-")]
    if result.returncode != 0 or not new:
        sys.exit(f"launch failed: {result.stderr.strip()}")
    path = os.path.join("logs", new[0])
    os.rename(path, f"logs/intent-{stamp}.log")
    for line in open(f"logs/intent-{stamp}.log", errors="replace"):
        if not line.startswith("BRAIN {"):
            continue
        e = json.loads(line[6:])
        if e["event"] == "intent_start":
            note = f"AVAILABILITY {e['availability']}  thermal {e['thermal']}"
        if e["event"] == "intent":
            answers[e["command"]] = e
        if e["event"] == "error":
            answers[e.get("command", "?")] = {"error": e["message"]}

print(f"where {where}   {note}")
rows = []
for item in items:
    a = answers.get(item["command"], {})
    row = dict(item, action=a.get("action"), ms=a.get("ms"), error=a.get("error"))
    row["correct"] = row["action"] == item["expected"]
    rows.append(row)
    print(f"{item['set']:5} {item['command']:38} {item['expected']:6} "
          f"{'OK ' if row['correct'] else 'bad'} {row['action'] or row['error'] or 'no answer'}"[:150])
for name in ("first", "new"):
    part = [r for r in rows if r["set"] == name]
    print(f"{name}: correct {sum(r['correct'] for r in part)}/{len(part)}")
print(f"all: correct {sum(r['correct'] for r in rows)}/{len(rows)}")
times = [r["ms"] for r in rows if r["ms"] is not None]
if len(times) > 1:
    print(f"time per answer: first {times[0]} ms, then median "
          f"{statistics.median(times[1:]):.0f} ms, max {max(times[1:])} ms (n={len(times) - 1})")
json.dump(rows, open(f"logs/intent-{where}-{stamp}.json", "w"), indent=1)
