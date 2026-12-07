#!/usr/bin/env python3
"""Pet conversation test on the phone, without the microphone.

  .venv/bin/python tools/pet/test_talk.py [--apple-voice]

Sends typed lines (tools/pet/talk_lines.json: line, wanted job, words the answer or
target must contain) to the app with BRAIN_PET_SAY, then scores the `pet_turn` events:
job right, target right, fact right; and reports thinking and voice times.
Phone plugged in and unlocked. About 1.5 minutes.
"""
import glob
import json
import os
import subprocess
import sys

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
cases = json.load(open(os.path.join(root, "tools/pet/talk_lines.json")))
env = ["--env", "BRAIN_PET_SAY=" + json.dumps([c["line"] for c in cases]), "--env", "BRAIN_PET_LOOK=0"]
if "--apple-voice" in sys.argv:
    env += ["--env", "BRAIN_PET_TTS=apple"]
subprocess.run([os.path.join(root, "tools/run.sh"), "--seconds", "240", *env], cwd=root, check=True)
log = sorted(glob.glob(os.path.join(root, "logs/run-*.log")))[-1]
turns = [json.loads(l[l.index("{"):]) for l in open(log) if '"pet_turn"' in l]
ok_job = ok_word = n_word = 0
for case, t in zip(cases, turns):
    job = t["job"] == case["job"]
    text = (t["target"] if case["job"] != "chat" else t["say"]).lower()
    word = all(w in text for w in case.get("has", []))
    ok_job += job
    if case.get("has"):
        n_word += 1
        ok_word += word
    mark = ("ok " if job else "JOB") + (" " if word else " WORD")
    print(f'{mark:9} {t["job"]:6} {t["target"][:18]:18} {t["feeling"]:9} {t["think_ms"]:5} ms | {case["line"]} -> {t["say"]}')
think = sorted(t["think_ms"] for t in turns)
first = sorted(t["first_sound_ms"] for t in turns)
print(f"\n{len(turns)}/{len(cases)} lines answered; job right {ok_job}/{len(turns)}; target or fact right {ok_word}/{n_word}")
if turns:
    print(f"thinking median {think[len(think) // 2]} ms (max {think[-1]}); first sound median {first[len(first) // 2]} ms; log {os.path.basename(log)}")
