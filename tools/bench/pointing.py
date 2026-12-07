#!/usr/bin/env python3
"""Pointing on PUBLIC benchmarks: does the model's 2D point land inside the hand-made mask?

  .venv/bin/python tools/bench/pointing.py <ollama model> [set ...] [--limit N]
  sets: refspatial-location refspatial-placement where2place robospatial-context   (default: all four)

Data (downloaded to datasets/, not in git):
  BAAI/RefSpatial-Bench (Location 100, Placement 100; the Unseen split is NOT used, as its card demands for models not trained on RefSpatial)
  wentao-yuan/where2place (100), chanhee-luke/RoboSpatial-Home "context" split (122, revision main)
Each question is sent exactly as the dataset words it (it asks for a list of (x, y) tuples between 0 and 1), with the picture at its
own size, temperature 0, no forced answer shape. Answers in the Gemma/Gemini [y, x] 0-1000 format are converted (see `points`). Score per question = share of the answered points that lie inside the mask (0 when no
usable point), as in the RoboPoint / RoboRefer evaluation; a set's score = mean over its questions x 100, with a 95 % bootstrap interval.
Every answer is kept in build/bench/pointing-<model>-<set>.jsonl so a result can be re-scored without asking the model again.
"""
import base64
import io
import json
import os
import random
import re
import sys
import time
import urllib.request

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "datasets")
args = sys.argv[1:]
limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
args = [a for i, a in enumerate(args) if a != "--limit" and (i == 0 or args[i - 1] != "--limit")]
# --style gemini: the RefSpatial-Bench card's recipe for Gemini-family models: the question becomes "Locate the points of <object>."
# and the answer is read as {"point": [y, x]} on a 0-1000 scale. Only for the two RefSpatial sets (the others have no object field).
STYLE = "gemini" if "--style" in args and args[args.index("--style") + 1] == "gemini" else "asked"
args = [a for i, a in enumerate(args) if a != "--style" and (i == 0 or args[i - 1] != "--style")]
MODEL = args[0]
SETS = args[1:] or ["refspatial-location", "refspatial-placement", "where2place", "robospatial-context"]


def png(image):
    out = io.BytesIO()
    image.convert("RGB").save(out, "PNG")
    return out.getvalue()


def load(name):
    """-> list of (id, question text, picture bytes, mask as PIL 'L')"""
    items = []
    if name.startswith("refspatial-"):
        folder = os.path.join(DATA, "refspatial-bench", name.split("-")[1].capitalize())
        for q in json.load(open(os.path.join(folder, "question.json"))):
            items.append((q["id"], ("Locate the points of " + q["object"] + ".") if STYLE == "gemini" else q["prompt"] + " " + q["suffix"], open(os.path.join(folder, q["rgb_path"]), "rb").read(),
                          Image.open(os.path.join(folder, q["mask_path"])).convert("L")))
    elif name == "where2place":
        folder = os.path.join(DATA, "where2place")
        for line in open(os.path.join(folder, "point_questions.jsonl")):
            q = json.loads(line)
            items.append((q["question_id"], q["text"], open(os.path.join(folder, "images", q["image"]), "rb").read(),
                          Image.open(os.path.join(folder, "masks", q["image"])).convert("L")))
    elif name == "robospatial-context":
        import pyarrow.parquet as pq
        rows = pq.read_table(os.path.join(DATA, "robospatial-home", "data", "context-00000-of-00001.parquet")).to_pylist()
        for i, r in enumerate(rows):
            items.append((i, r["question"], png(Image.open(io.BytesIO(r["img"]["bytes"]))),
                          Image.open(io.BytesIO(r["mask"]["bytes"])).convert("L")))
    else:
        sys.exit("unknown set " + name)
    return items[:limit] if limit else items


def ask(question, picture):
    body = json.dumps({"model": MODEL, "stream": False, "think": False, "keep_alive": "30m",
                       "messages": [{"role": "user", "content": question, "images": [base64.b64encode(picture).decode()]}],
                       "options": {"temperature": 0, "num_predict": 200}}).encode()
    start = time.time()
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", body, {"Content-Type": "application/json"}),
                                timeout=180) as r:
        return json.loads(r.read())["message"]["content"], time.time() - start


native = 0          # answers given in the model's own [y, x] 0-1000 format


def points(text):
    """Pairs of numbers -> (x, y) between 0 and 1.
    As asked by the question: (x, y) between 0 and 1. Gemma / Gemini models often answer in their own trained format instead,
    {"point": [y, x]} on a 0-1000 scale; the RefSpatial-Bench card gives the conversion for that family (divide by 1000, swap),
    and it is applied here to every pair that has a value above 1. Which reading was used is counted and printed."""
    global native
    found = re.findall(r"[\(\[]\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*[\)\]]", text)
    out, used = [], False
    for a, b in found:
        a, b = float(a), float(b)
        if STYLE == "gemini" or a > 1 or b > 1:
            out.append((b / 1000, a / 1000))
            used = True
        else:
            out.append((a, b))
    native += used
    return out


def inside(mask, x, y):
    if not (0 <= x <= 1 and 0 <= y <= 1):
        return False
    w, h = mask.size
    return mask.getpixel((min(int(x * w), w - 1), min(int(y * h), h - 1))) > 127


def interval(scores, rounds=2000):
    rng = random.Random(0)
    means = sorted(sum(rng.choices(scores, k=len(scores))) / len(scores) for _ in range(rounds))
    return means[int(rounds * 0.025)], means[int(rounds * 0.975)]


for name in SETS:
    items = load(name)
    path = os.path.join(ROOT, "build", "bench", f"pointing-{MODEL.replace(':', '-').replace('/', '-')}-{name}{'-gemini' if STYLE == 'gemini' else ''}.jsonl")
    scores, no_point, out_of_range, times = [], 0, 0, []
    native = 0
    with open(path, "w") as out:
        for ident, question, picture, mask in items:
            try:
                text, seconds = ask(question, picture)
            except Exception as error:                      # a failed call counts as a wrong answer, and is visible in the file
                text, seconds = f"ERROR {error}", 0.0
            pts = points(text)
            good = [inside(mask, x, y) for x, y in pts]
            score = sum(good) / len(good) if good else 0.0
            no_point += not pts
            out_of_range += any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in pts)
            scores.append(score)
            times.append(seconds)
            out.write(json.dumps({"id": ident, "score": score, "points": pts, "seconds": round(seconds, 2), "answer": text}) + "\n")
            out.flush()
    low, high = interval(scores)
    times.sort()
    print(f"{MODEL}  [{STYLE}]  {name}: {sum(scores) / len(scores) * 100:.2f}  (95 % interval {low * 100:.1f}-{high * 100:.1f}, n={len(scores)})  "
          f"no usable point {no_point}, a point outside the picture {out_of_range}, answers in the model's own 0-1000 format {native}, answer time median {times[len(times) // 2]:.1f} s  -> {path}", flush=True)
