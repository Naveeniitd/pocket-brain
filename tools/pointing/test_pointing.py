#!/usr/bin/env python3
"""Score a vision model on pointing, on the Mac.

  .venv/bin/python tools/pointing/test_pointing.py models/mac/<model> [--crop] [--limit N]

For every query in build/pointing/scenes.json the model is asked for a point
(0-1000 grid). Scores:
  hit        the point is inside the object's box
  error_px   distance from the point to the box centre, in image pixels
  absent     for an object that is not in the scene: did it answer "none"?
--crop adds a second pass: crop 400x400 px of the original image around the
first answer, ask again, map the answer back.
Writes logs/pointing-<model>-<time>.json. Scenes come from make_scenes.py.
"""
import json
import math
import os
import re
import statistics
import sys
import time

from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
model_dir = sys.argv[1].rstrip("/")
use_crop = "--crop" in sys.argv
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
PROMPT = ('Point to {query}. Answer with JSON only: [{{"point_2d": [x, y], "label": "name"}}], '
          'with x and y from 0 to 1000. If it is not in the image, answer [].')
CROP = 400

model, processor = load(model_dir)
config = model.config


def ask(image_path, query):
    prompt = apply_chat_template(processor, config, PROMPT.format(query=query), num_images=1,
                                 enable_thinking=False)  # LFM3 thinks by default
    start = time.time()
    result = generate(model, processor, prompt, image=[image_path], max_tokens=60,
                      temperature=0.0, verbose=False)
    text = result.text
    # First "point_2d": [x, y] in the answer; anything else counts as "none".
    found = re.search(r"point_2d\W+(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", text)
    point = (float(found.group(1)), float(found.group(2))) if found else None
    return point, text.strip(), time.time() - start


scenes = json.load(open("build/pointing/scenes.json"))
rows = []
for scene in scenes[:limit]:
    path = os.path.join("build/pointing", scene["image"])
    w, h = scene["width"], scene["height"]
    for target in scene["targets"]:
        point, raw, seconds = ask(path, target["query"])
        row = {"image": scene["image"], "query": target["query"], "present": target["present"],
               "size": target.get("size"), "raw": raw[:120], "seconds": round(seconds, 2)}
        if point:
            x, y = point[0] / 1000 * w, point[1] / 1000 * h
            if use_crop:
                x0 = int(min(max(x - CROP / 2, 0), w - CROP))
                y0 = int(min(max(y - CROP / 2, 0), h - CROP))
                Image.open(path).crop((x0, y0, x0 + CROP, y0 + CROP)).save("build/pointing/crop.png")
                point2, raw2, seconds2 = ask("build/pointing/crop.png", target["query"])
                row.update(raw2=raw2[:120], seconds=round(seconds + seconds2, 2),
                           first_xy=[round(x), round(y)])
                if point2:
                    x, y = x0 + point2[0] / 1000 * CROP, y0 + point2[1] / 1000 * CROP
                else:
                    point = None
        if point:
            row["xy"] = [round(x), round(y)]
        if target["present"] and point:
            b = target["box"]
            row["hit"] = b[0] <= x <= b[2] and b[1] <= y <= b[3]
            row["error_px"] = round(math.hypot(x - (b[0] + b[2]) / 2, y - (b[1] + b[3]) / 2), 1)
        elif target["present"]:
            row["hit"] = False
        else:
            row["absent_correct"] = point is None
        rows.append(row)
        print(json.dumps(row)[:230], flush=True)

name = os.path.basename(model_dir) + ("-crop" if use_crop else "")
print(f"\nmodel {name}   queries {len(rows)}")
present = [r for r in rows if r["present"]]
for size in ["large", "medium", "small", "tiny", "speck"]:
    part = [r for r in present if r["size"] == size]
    errors = [r["error_px"] for r in part if "error_px" in r]
    med = f"{statistics.median(errors):.0f}" if errors else "-"
    print(f"{size:7} hit {sum(r['hit'] for r in part)}/{len(part)}   median error {med} px")
print(f"all present: hit {sum(r['hit'] for r in present)}/{len(present)}")
absent = [r for r in rows if not r["present"]]
print(f"absent objects answered 'none': {sum(r['absent_correct'] for r in absent)}/{len(absent)}")
print(f"time per query: median {statistics.median(r['seconds'] for r in rows):.2f} s (this Mac)")
os.makedirs("logs", exist_ok=True)
json.dump(rows, open(f"logs/pointing-{name}-{time.strftime('%Y%m%d-%H%M%S')}.json", "w"), indent=1)
