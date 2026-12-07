#!/usr/bin/env python3
"""Object map v0: things with a place in the room, from the keyframes of one walk.

  .venv/bin/python tools/world/object_map.py [folder, default the newest logs/phone/**/world-*] [--no-test]
      [--v0] [--no-describe] [--no-place] [--no-blur]
  v1 (default, experiment E13): descriptions of 3 to 6 words, rows joined by place, blurred keyframes skipped.
  --v0 = the method of E12 (class words, joined by equal name within 0.30 m, every keyframe); the --no-... options switch one
  v1 change off each.

Each keyframe (turned upright) goes to the Mac model (gemma4:12b in Ollama), which lists things as [{"point": [y, x], "label"}].
LiDAR depth at the point + the phone's position turn each point into a place in the room. Things with the same label within
0.30 m become one row. Then the "found again" test: is a row's thing found at the same place from another keyframe?
Output in build/world/objmap-<folder>/: rows.json, map.png (rows seen more than once, from above), labels-1.jpg / labels-2.jpg
(30 rows with the point drawn in, for judging the labels by eye), found.json. Numbers: logs/objmap-<time>.json.
The model's answers are kept in answers.json so a second run does not ask again.
"""
import base64
import glob
import hashlib
import io
import json
import os
import random
import re
import statistics
import sys
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
folder = args[0] if args else sorted(glob.glob(os.path.join(ROOT, "logs/phone/**/world-*"), recursive=True))[-1]
V0 = "--v0" in sys.argv
DESCRIBE, PLACE, BLUR = (not V0 and f"--no-{w}" not in sys.argv for w in ("describe", "place", "blur"))
TAG = "v0" if V0 else "v1" + "".join(f"-no{w}" for w, on in (("describe", DESCRIBE), ("place", PLACE), ("blur", BLUR)) if not on)
out = os.path.join(ROOT, "build", "world", f"objmap-{os.path.basename(folder)}-{TAG}")
os.makedirs(out, exist_ok=True)
MODEL = "gemma4:12b"
LIST = ('List the separate things in this picture (furniture, objects, not walls or floor). Answer as JSON: '
        '[{"point": [y, x], "label": "short name"}] with y and x from 0 to 1000. At most 8 things.')
DESCRIBED = ('List the separate things in this picture (furniture, objects, not walls, floor or people). Answer as JSON: '
             '[{"point": [y, x], "label": "what it is in 3 to 6 words, with its colour or material, so that it cannot be mixed up with other '
             'things in the room"}] with y and x from 0 to 1000. At most 8 things.')
# keyframes of the development walk that were used to choose the wordings: not counted in the scores
PROBED = {10, 30, 55} if "144735Z" in folder else set()
JOIN_M, SEEN_M = 0.30, 0.25
cache_file = os.path.join(ROOT, "build", "world", f"answers-{os.path.basename(folder)}.json")
cache = json.load(open(cache_file)) if os.path.exists(cache_file) else {}


class Key:
    def __init__(self, k):
        self.k = k
        base = os.path.join(folder, f"k{k:02d}")
        m = json.load(open(base + "-meta.json"))
        self.fx, self.fy, self.cx, self.cy = m["fx"], m["fy"], m["cx"], m["cy"]
        self.W, self.H = m["image_width"], m["image_height"]
        self.T = np.array(m["camera_transform"]).T                  # saved column by column
        self.Tinv = np.linalg.inv(self.T)
        self.depth = np.fromfile(base + "-depth.bin", dtype=np.float32).reshape(m["depth_height"], m["depth_width"])
        self.conf = np.fromfile(base + "-confidence.bin", dtype=np.uint8).reshape(m["depth_height"], m["depth_width"])
        self.upright = Image.open(base + "-colour.jpg").rotate(-90, expand=True)      # the phone was held upright
        self.sharp = float(cv2.Laplacian(cv2.imread(base + "-colour.jpg", 0), cv2.CV_64F).var())

    def from_upright(self, x, y):
        """Upright picture fraction (x right, y down, 0-1) -> pixel of the camera's own (lying) full picture."""
        return y * self.W, self.H - x * self.H

    def to_upright(self, u, v):
        return (self.H - v) / self.H, u / self.W

    def depth_at(self, u, v):
        """Middle depth of a 5 x 5 patch, or None where the LiDAR is not sure (confidence low) or the pixel is outside."""
        du, dv = int(u * self.depth.shape[1] / self.W), int(v * self.depth.shape[0] / self.H)
        if not (2 <= du < self.depth.shape[1] - 2 and 2 <= dv < self.depth.shape[0] - 2) or self.conf[dv, du] < 1:
            return None
        patch, sure = self.depth[dv - 2:dv + 3, du - 2:du + 3], self.conf[dv - 2:dv + 3, du - 2:du + 3] >= 1
        return float(np.median(patch[sure]))

    def lift(self, u, v):
        d = self.depth_at(u, v)
        if d is None:
            return None
        return (self.T @ np.array([(u - self.cx) / self.fx * d, -(v - self.cy) / self.fy * d, -d, 1.0]))[:3]

    def project(self, p):
        """Room position -> (u, v, distance along the view) or None if behind the camera or outside the picture (5% margin)."""
        local = self.Tinv @ np.array([*p, 1.0])
        if local[2] >= -0.05:
            return None
        d = -local[2]
        u, v = self.cx + self.fx * local[0] / d, self.cy - self.fy * local[1] / d
        if not (0.05 * self.W < u < 0.95 * self.W and 0.05 * self.H < v < 0.95 * self.H):
            return None
        return u, v, d


def ask(key, prompt):
    tag = hashlib.md5(f"{key.k}|{prompt}".encode()).hexdigest()
    if tag in cache:
        return cache[tag]["text"], cache[tag]["s"]
    b = io.BytesIO()
    key.upright.save(b, "JPEG", quality=90)
    body = json.dumps({"model": MODEL, "stream": False, "think": False, "keep_alive": -1,
                       "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(b.getvalue()).decode()]}],
                       "options": {"temperature": 0, "num_predict": 500 if prompt == DESCRIBED else 400, "num_ctx": 8192}}).encode()
    began = time.time()
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", body, {"Content-Type": "application/json"}), timeout=180) as r:
        text = json.loads(r.read())["message"]["content"]
    cache[tag] = {"text": text, "s": round(time.time() - began, 2)}
    json.dump(cache, open(cache_file, "w"))
    return text, cache[tag]["s"]


def points(text):
    """The model's list -> [(x, y, label)] in upright fractions; [] if it is not the asked shape."""
    found = re.search(r"\[.*\]", text, re.S)
    try:
        items = json.loads(found.group(0)) if found else []
    except ValueError:
        items = [json.loads(m) for m in re.findall(r"\{[^{}]*\}", text) if '"point"' in m and m.count('"') % 2 == 0]
    got = []
    for it in items if isinstance(items, list) else []:
        try:
            y, x = it["point"][:2]
            got.append((float(x) / 1000, float(y) / 1000, str(it.get("label", "")).lower().removeprefix("the ").removeprefix("a ").strip()))
        except (KeyError, TypeError, ValueError):
            pass
    return got


keys = [Key(k) for k in range(len(glob.glob(os.path.join(folder, "k*-meta.json"))))]
limit = statistics.median(k.sharp for k in keys) / 2
skipped = {k.k for k in keys if BLUR and k.sharp < limit}
print(f"{os.path.basename(folder)} [{TAG}]: {len(keys)} keyframes, {len(skipped)} skipped as blurred; asking {MODEL} ...", flush=True)


def last_word(label):
    return label.split()[-1] if label.split() else ""


def home_for(label, p):
    """The row a newly seen thing belongs to, or None."""
    def far(r):
        return float(np.linalg.norm(np.array(r["p"]) - p))
    if not PLACE:
        near = [r for r in rows if r["label"] == label and far(r) < JOIN_M]
    else:
        near = [r for r in rows if far(r) < 0.10 or (far(r) < 0.25 and any(last_word(o["label"]) == last_word(label) for o in r["obs"]))]
    return min(near, key=far) if near else None



# ---- build the rows ----
rows, per_key, seconds, lost, bad = [], [], [], 0, 0
for key in keys:
    if key.k in skipped:
        continue
    text, s = ask(key, DESCRIBED if DESCRIBE else LIST)
    seconds.append(s)
    listed = points(text)
    bad += not listed
    n = 0
    for x, y, label in listed:
        u, v = key.from_upright(x, y)
        p = key.lift(u, v)
        if p is None or not label:
            lost += p is None
            continue
        n += 1
        obs = {"k": key.k, "x": x, "y": y, "p": p.tolist(), "label": label}
        r = home_for(label, p)
        if r is not None:
            r["obs"].append(obs)
            r["p"] = np.mean([o["p"] for o in r["obs"]], axis=0).tolist()
            names = [o["label"] for o in r["obs"]]
            r["label"] = max(names, key=names.count)                 # the most frequent name; the first one wins a tie
        else:
            rows.append({"id": len(rows), "label": label, "p": p.tolist(), "obs": [obs]})
    per_key.append(n)
json.dump(rows, open(os.path.join(out, "rows.json"), "w"), indent=1)
again = [r for r in rows if len({o["k"] for o in r["obs"]}) > 1]
numbers = {"folder": os.path.basename(folder), "version": TAG, "keyframes": len(keys), "keyframes_skipped_blurred": len(skipped), "rows": len(rows), "rows_seen_from_2_or_more_keyframes": len(again),
           "things_per_keyframe_median": statistics.median(per_key), "seconds_per_keyframe_median": statistics.median(seconds),
           "seconds_per_keyframe_worst": max(seconds), "points_lost_to_low_depth_confidence": lost, "answers_not_readable": bad}
print(json.dumps(numbers, indent=1), flush=True)

# ---- labels sheet: 30 rows, the point drawn into a cut-out of the picture ----
rng = random.Random(7)
countable = [r for r in rows if r["obs"][0]["k"] not in PROBED]
sample = rng.sample(countable, min(30, len(countable)))
for part in range(2):
    sheet = Image.new("RGB", (5 * 300, 3 * 330), "white")
    for i, r in enumerate(sample[part * 15:(part + 1) * 15]):
        o = r["obs"][0]
        im = keys[o["k"]].upright
        x, y = o["x"] * im.width, o["y"] * im.height
        box = [int(min(max(x - 150, 0), im.width - 300)), int(min(max(y - 150, 0), im.height - 300))]
        tile = im.crop((box[0], box[1], box[0] + 300, box[1] + 300))
        d = ImageDraw.Draw(tile)
        d.ellipse([x - box[0] - 9, y - box[1] - 9, x - box[0] + 9, y - box[1] + 9], outline=(255, 40, 40), width=3)
        sheet.paste(tile, ((i % 5) * 300, (i // 5) * 330))
        ImageDraw.Draw(sheet).text(((i % 5) * 300 + 6, (i // 5) * 330 + 303), f"{part * 15 + i + 1}. {r['label']}", fill="black", font_size=20)
    sheet.save(os.path.join(out, f"labels-{part + 1}.jpg"), quality=88)
json.dump([{"n": i + 1, "row": r["id"], "label": r["label"], "keyframe": r["obs"][0]["k"]} for i, r in enumerate(sample)],
          open(os.path.join(out, "labels.json"), "w"), indent=1)

# ---- map from above: rows seen from two or more keyframes ----
mesh = np.fromfile(os.path.join(folder, "mesh-vertices.bin"), dtype=np.float32).reshape(-1, 3)
path = np.fromfile(os.path.join(folder, "path.bin"), dtype=np.float32).reshape(-1, 4)[:, 1:]
lo, hi = mesh[:, [0, 2]].min(0), mesh[:, [0, 2]].max(0)
S = 1500 / max(hi - lo)
picture = Image.new("RGB", (int((hi[0] - lo[0]) * S) + 80, int((hi[1] - lo[1]) * S) + 80), "white")
px = picture.load()
for x, z in ((mesh[::3, [0, 2]] - lo) * S + 40).astype(int):
    px[int(x), int(z)] = (200, 200, 205)
d = ImageDraw.Draw(picture)
d.line([tuple(q) for q in ((path[::10][:, [0, 2]] - lo) * S + 40)], fill=(120, 160, 255), width=2)
for r in again:
    x, z = (np.array(r["p"])[[0, 2]] - lo) * S + 40
    d.ellipse([x - 4, z - 4, x + 4, z + 4], fill=(220, 60, 40))
    d.text((x + 6, z - 7), f"{r['label']} x{len(r['obs'])}", fill="black", font_size=13)
picture.save(os.path.join(out, "map.png"))

# ---- found again ----
if "--no-test" not in sys.argv:
    pairs = []
    for r in countable:
        fed = {o["k"] for o in r["obs"]}
        for key in keys:
            if key.k in PROBED or key.k in skipped or min(abs(key.k - k) for k in fed) < 5:
                continue
            at = key.project(r["p"])
            if at is None:
                continue
            seen = key.depth_at(at[0], at[1])
            if seen is not None and abs(seen - at[2]) < SEEN_M:
                pairs.append((r, key))
    rng = random.Random(7)
    chosen = rng.sample(pairs, min(40, len(pairs)))
    found = []
    for r, key in chosen:
        text, s = ask(key, f"Locate the points of the {r['label']}.")
        got = points(text)
        p = key.lift(*key.from_upright(got[0][0], got[0][1])) if got else None
        for _ in range(50):                                    # the baseline: a random pixel of the same keyframe, lifted the same way
            q = key.lift(*key.from_upright(rng.random(), rng.random()))
            if q is not None:
                break
        found.append({"row": r["id"], "label": r["label"], "keyframe": key.k, "fed_by": sorted({o["k"] for o in r["obs"]}),
                      "answer": "point" if p is not None else ("no depth" if got else "no point"),
                      "distance_m": None if p is None else round(float(np.linalg.norm(p - np.array(r["p"]))), 3),
                      "random_m": None if q is None else round(float(np.linalg.norm(q - np.array(r["p"]))), 3)})
    json.dump(found, open(os.path.join(out, "found.json"), "w"), indent=1)
    dist = sorted(f["distance_m"] for f in found if f["distance_m"] is not None)
    rand = sorted(f["random_m"] for f in found if f["random_m"] is not None)
    numbers.update({"found_again_pairs_possible": len(pairs), "found_again_asked": len(found), "found_again_with_a_lifted_point": len(dist),
                    "found_again_median_m": statistics.median(dist) if dist else None,
                    "found_again_within_0.30_m": f"{sum(x <= 0.30 for x in dist)}/{len(found)}",
                    "found_again_worst_m": dist[-1] if dist else None, "random_point_median_m": statistics.median(rand) if rand else None})
    print(json.dumps({k: v for k, v in numbers.items() if "found" in k or "random" in k}, indent=1))
log = os.path.join(ROOT, "logs", f"objmap-{TAG}-{os.path.basename(folder)[-7:]}-{time.strftime('%Y%m%d-%H%M%S')}.json")
json.dump(numbers, open(log, "w"), indent=1)
print("log:", log, " pictures:", out)
