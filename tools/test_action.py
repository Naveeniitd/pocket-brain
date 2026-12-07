#!/usr/bin/env python3
"""Automatic test of step 1c: does the model answer with exactly one action?

  tools/test_action.py [max_tokens] [template] [model] [new]   defaults: 6, list, first model
      new: use the second set of 20 commands, one answer each
      SAVE_FRAMES=1 in the environment saves what the camera saw
      model: a folder name in the phone's Documents/models (BRAIN_MODEL setting)
      templates: list (plain list of actions), reordered (same, list order
      changed, to expose position bias), meanings (list with a
      one-line meaning per action), fewshot (five worked examples)

Shows a fixed scene on the Mac screen (a red box and a blue box on a desk) and
gives the model 10 spoken-style commands, 2 answers each. Scores:
  valid    the answer, lower-cased and stripped of punctuation, is exactly one
           of: look, go_to, pick, place, say
  correct  it is the action expected for that command
Phone: plugged in, unlocked, facing the Mac screen. Takes about 3 minutes.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "screen"))
from screen_test import build_show

ACTIONS = ["look", "go_to", "pick", "place", "say"]
TEMPLATES = {
    "list": ("You control a robot with a camera, an arm and wheels. "
             "Reply with exactly one word from this list: look, go_to, pick, place, say. "
             "Command: {command} Action:"),
    "reordered": ("You control a robot with a camera, an arm and wheels. "
                  "Reply with exactly one word from this list: place, say, pick, look, go_to. "
                  "Command: {command} Action:"),
    "meanings": ("You control a robot with a camera, an arm and wheels. "
                 "Actions: look = turn the camera to see something. "
                 "go_to = drive somewhere. pick = grab or lift an object. "
                 "place = put down or drop the object being held. "
                 "say = speak, greet, or answer a question aloud. "
                 "Reply with only the action word. Command: {command} Action:"),
    "fewshot": ("You control a robot. Answer with one action word. "
                "Command: Take the cup. Action: pick\n"
                "Command: Set it on the shelf. Action: place\n"
                "Command: Move to the kitchen. Action: go_to\n"
                "Command: Check behind you. Action: look\n"
                "Command: Greet the visitor. Action: say\n"
                "Command: {command} Action:"),
}
template_name = sys.argv[2] if len(sys.argv) > 2 else "list"
TEMPLATE = TEMPLATES[template_name]
COMMANDS = [
    ("Pick up the red box.", "pick"),
    ("Grab the blue box.", "pick"),
    ("Put it down on the blue box.", "place"),
    ("Drop it on the desk.", "place"),
    ("Go to the door.", "go_to"),
    ("Drive to the table.", "go_to"),
    ("Look around the room.", "look"),
    ("Look at the red box.", "look"),
    ("Say hello.", "say"),
    ("Tell me what colour the big box is.", "say"),
]
# Second set: 20 commands written before the word mapping below was ever
# scored, 4 per action, none shared with the first set. One answer each (the
# model's answers repeat exactly).
COMMANDS_NEW = [
    ("Take the pen from the desk.", "pick"),
    ("Lift the mug.", "pick"),
    ("Get the coin.", "pick"),
    ("Fetch the small book.", "pick"),
    ("Set the mug on the shelf.", "place"),
    ("Leave the pen in the tray.", "place"),
    ("Release it here.", "place"),
    ("Lay the book on the table.", "place"),
    ("Move to the window.", "go_to"),
    ("Come over to the sofa.", "go_to"),
    ("Head to the kitchen.", "go_to"),
    ("Roll forward to the wall.", "go_to"),
    ("Check what is on the desk.", "look"),
    ("Find the mug.", "look"),
    ("Watch the door.", "look"),
    ("Scan the shelf.", "look"),
    ("Greet the visitor.", "say"),
    ("Answer: what is your name?", "say"),
    ("Announce that you are done.", "say"),
    ("Tell me a joke.", "say"),
]
# Word mapping, fixed before the second set was run: take the first word of the
# answer and accept common verbs for each action.
SYNONYMS = {
    "pick": ["pick", "grab", "take", "lift", "get", "fetch"],
    "place": ["place", "put", "drop", "set", "leave", "release", "lay"],
    "go_to": ["go_to", "go", "goto", "drive", "move", "come", "head", "roll"],
    "look": ["look", "check", "find", "watch", "scan", "see"],
    "say": ["say", "tell", "speak", "greet", "answer", "announce"],
}
WORD_TO_ACTION = {word: action for action, words in SYNONYMS.items() for word in words}


def mapped_action(cleaned):
    words = cleaned.split()
    return WORD_TO_ACTION.get(words[0]) if words else None


PER_COMMAND = 2
max_tokens = sys.argv[1] if len(sys.argv) > 1 else "6"
model = sys.argv[3] if len(sys.argv) > 3 else ""
if len(sys.argv) > 4 and sys.argv[4] == "new":
    COMMANDS, PER_COMMAND = COMMANDS_NEW, 1
save_frames = os.environ.get("SAVE_FRAMES") == "1"

scene = [{"label": "red and blue box", "seconds": 600, "background": "#8A8A80", "objects": [
    {"x": 0.25, "y": 0.35, "w": 0.18, "h": 0.30, "color": "#B02020"},
    {"x": 0.58, "y": 0.40, "w": 0.16, "h": 0.22, "color": "#2040B0"}]}]
json.dump(scene, open("build/action-schedule.json", "w"))
show = subprocess.Popen([build_show(), "build/action-schedule.json"], stdout=subprocess.DEVNULL)
time.sleep(2)

stamp = time.strftime("%Y%m%d-%H%M%S")
rows = []
try:
    for command, expected in COMMANDS:
        before = set(os.listdir("logs"))
        result = subprocess.run(
            ["tools/run.sh", "--no-build", "--seconds", "60",
             "--env", "BRAIN_PROMPT=" + TEMPLATE.format(command=command),
             "--env", "BRAIN_MAX_TOKENS=" + max_tokens,
             "--env", f"BRAIN_MAX_GENERATIONS={PER_COMMAND + 1}"]
            + (["--env", "BRAIN_MODEL=" + model] if model else [])
            + (["--env", "BRAIN_SAVE_FRAMES=1"] if save_frames else []),
            capture_output=True, text=True)
        new = [f for f in set(os.listdir("logs")) - before if f.startswith("run-")]
        if result.returncode != 0 or not new:
            print(f"launch failed for {command!r}: {result.stderr.strip()}")
            continue
        path = os.path.join("logs", new[0])
        events = [json.loads(l[6:]) for l in open(path, errors="replace") if l.startswith("BRAIN {")]
        with open(f"logs/action-{stamp}.log", "a") as combined:
            combined.write(open(path, errors="replace").read())
        os.remove(path)
        loaded = [e["model"] for e in events if e["event"] == "model_loaded"]
        if model and loaded != [model]:
            print(f"skipped {command!r}: wanted model {model}, phone loaded {loaded}")
            continue
        runs = [e for e in events if e["event"] == "generate"][1:]  # first run is warm-up
        for run in runs[:PER_COMMAND]:
            raw = run["output"]
            cleaned = re.sub(r"[^a-z_ ]", "", raw.lower()).strip()
            rows.append({
                "command": command, "expected": expected, "raw": raw,
                "valid": cleaned in ACTIONS, "correct": cleaned == expected,
                "contains": expected in cleaned.split(),
                "mapped": mapped_action(cleaned) == expected,
                "ttft_ms": run["ttft_ms"], "total_ms": run["total_ms"],
                "gen_tokens": run["gen_tokens"], "thermal": run["thermal"]})
finally:
    show.terminate()

print(f"model {model or 'first installed'}   template {template_name}   max_tokens {max_tokens}   log logs/action-{stamp}.log")
print(f"{'command':38} {'expected':8} answers")
for command, expected in COMMANDS:
    answers = [r for r in rows if r["command"] == command]
    shown = " | ".join(
        ("OK  " if r["correct"] else "bad ") + repr(r["raw"][:28]) for r in answers)
    print(f"{command:38} {expected:8} {shown}")
if rows:
    n = len(rows)
    print(f"\nvalid single action: {sum(r['valid'] for r in rows)}/{n}")
    print(f"correct action:      {sum(r['correct'] for r in rows)}/{n}")
    print(f"correct after word mapping (first word + synonyms): {sum(r['mapped'] for r in rows)}/{n}")
    print(f"expected word appears somewhere in the answer: {sum(r['contains'] for r in rows)}/{n}")
    print(f"total time per answer: median {statistics.median(r['total_ms'] for r in rows):.0f} ms, "
          f"max {max(r['total_ms'] for r in rows)} ms; "
          f"TTFT median {statistics.median(r['ttft_ms'] for r in rows):.0f} ms; "
          f"tokens median {statistics.median(r['gen_tokens'] for r in rows):.0f}; "
          f"thermal {sorted({r['thermal'] for r in rows})}")
json.dump(rows, open(f"logs/action-{stamp}.json", "w"), indent=1)
