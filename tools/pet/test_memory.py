#!/usr/bin/env python3
"""Does the pet remember its friend after the app is closed and opened again?

  .venv/bin/python tools/pet/test_memory.py

Run 1 (empty test memory): the friend tells 5 facts among 3 other lines.
Run 2 (app started again): 5 questions about those facts. Scored: answer contains the word.
Uses its own memory file (test-memory.json), not the real one. About 3 minutes.
"""
import glob
import json
import os
import subprocess

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TELL = ["Hi! My name is Kabir.", "I love mango ice cream.", "What is two plus two?", "I have a dog called Bruno.",
        "Go to the keyboard.", "My birthday is in March.", "I am tired today.", "I work as a teacher."]
ASK = [("What is my name?", "kabir"), ("What do I love to eat?", "mango"), ("What is my dog called?", "bruno"),
       ("Which month is my birthday?", "march"), ("What is my job?", "teacher")]


def run(lines, reset):
    env = ["--env", "BRAIN_PET_SAY=" + json.dumps(lines), "--env", "BRAIN_PET_LOOK=0", "--env", "BRAIN_PET_TTS=apple",
           "--env", "BRAIN_PET_MEMORY_FILE=test-memory.json"] + (["--env", "BRAIN_PET_MEMORY_RESET=1"] if reset else [])
    subprocess.run([os.path.join(root, "tools/run.sh"), "--no-build", "--seconds", "200", *env], cwd=root, check=True,
                   stdout=subprocess.DEVNULL)
    log = sorted(glob.glob(os.path.join(root, "logs/run-*.log")))[-1]
    return [json.loads(l[l.index("{"):]) for l in open(log) if "BRAIN {" in l], os.path.basename(log)


events, log1 = run(TELL, True)
notes = [e for e in events if e["event"] == "pet_memory"]
print(f"run 1 ({log1}): {len(notes)} lines checked, facts kept {notes[-1]['facts'] if notes else 0}, name known "
      f"{notes[-1]['has_name'] if notes else False}, memory check {sorted(n['ms'] for n in notes)[len(notes) // 2] if notes else 0} ms (median)")
for line, n in zip(TELL, notes):
    print(f"   {'KEPT' if n['kept'] else '    '}  {line}")
events, log2 = run([q for q, _ in ASK], False)
loaded = [e for e in events if e["event"] == "pet_memory_loaded"]
turns = [e for e in events if e["event"] == "pet_turn"]
right = 0
for (q, word), t in zip(ASK, turns):
    ok = word in t["say"].lower()
    right += ok
    print(f"   {'ok ' if ok else 'NO '} {t['think_ms']:5} ms | {q} -> {t['say']}")
print(f"run 2 ({log2}): loaded {loaded[0]['facts'] if loaded else '?'} facts; remembered {right}/{len(ASK)}")
