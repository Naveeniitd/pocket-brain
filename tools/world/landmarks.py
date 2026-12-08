#!/usr/bin/env python3
"""Named places in a scanned room: the big fixed things (bed, desk, door, window, ...) with their place on the floor plan.

    .venv/bin/python tools/world/landmarks.py <scan folder> [room folder, default build/twin/<scan name>] [--photos 60] [--join 1.0] [--seen 3]

The scan folder is a world-mode walk (logs/phone/world-*, BRAIN_WORLD_SCAN=1 or 2: kNNN-colour.jpg, -depth.bin,
-confidence.bin, -meta.json). Photos spread over the walk (farthest apart in place and heading) go to the Mac model
(gemma4:12b in Ollama), which lists the large fixed things it sees with a point each. LiDAR depth under the point and the
phone's pose give the thing's place in the room; places with the same last word ("wooden desk" -> desk) within JOIN_M are one
landmark (big furniture spans a metre or more). Landmarks seen in fewer than SEEN_MIN photos are dropped; a second thing with
the same name is named by its nearest other landmark ("bed by the window").

Output in the room folder (same frame as room.xml: x, y on the floor, z up, floor at 0):
  landmarks.json   [{"name", "x", "y", "z", "seen", "labels"}], plus the photos used and the model's time per photo
  landmarks.png    room-top.png with each landmark drawn, for checking by eye
The model's answers are cached in landmarks-answers.json, so a second run does not ask again.
"""
import base64
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "world"))
import room_to_mujoco as r2m

MODEL = "gemma4:12b"
ASK = ('List the large fixed things in this photo of a room that a person could stand next to: furniture (bed, desk, table, '
       'chair, sofa, wardrobe, shelf, cabinet, dresser), the door, the window, a radiator, a TV, a mirror, a curtain, a fan. '
       'Not small objects, not walls, floor or ceiling, not people. Answer as JSON: [{"point": [y, x], "label": "short name, '
       '1 to 3 words"}] with y and x from 0 to 1000. At most 6 things.')
JOIN_M = float(sys.argv[sys.argv.index("--join") + 1]) if "--join" in sys.argv else 1.0
SEEN_MIN = int(sys.argv[sys.argv.index("--seen") + 1]) if "--seen" in sys.argv else 3


class Photo:
    def __init__(self, base):
        m = json.loads(Path(f"{base}-meta.json").read_text())
        self.name = Path(base).name
        self.fx, self.fy, self.cx, self.cy = m["fx"], m["fy"], m["cx"], m["cy"]
        self.W, self.H = m["image_width"], m["image_height"]
        self.T = np.array(m["camera_transform"]).T                    # saved column by column
        self.depth = np.fromfile(f"{base}-depth.bin", dtype=np.float32).reshape(m["depth_height"], m["depth_width"])
        self.conf = np.fromfile(f"{base}-confidence.bin", dtype=np.uint8).reshape(m["depth_height"], m["depth_width"])
        self.colour = f"{base}-colour.jpg"
        fwd = -self.T[:3, 2]
        self.pos, self.yaw = self.T[:3, 3], float(np.arctan2(fwd[0], -fwd[2]))

    def upright(self, side=1024):
        im = Image.open(self.colour).rotate(-90, expand=True)         # the phone was held upright
        im.thumbnail((side, side))
        return im

    def lift(self, x, y):
        """Upright picture fraction (x right, y down) -> room point (ARKit frame), or None where the LiDAR is not sure."""
        u, v = y * self.W, self.H - x * self.H                         # pixel of the camera's own (lying) picture
        du, dv = int(u * self.depth.shape[1] / self.W), int(v * self.depth.shape[0] / self.H)
        if not (2 <= du < self.depth.shape[1] - 2 and 2 <= dv < self.depth.shape[0] - 2):
            return None
        patch, sure = self.depth[dv - 2:dv + 3, du - 2:du + 3], self.conf[dv - 2:dv + 3, du - 2:du + 3] >= 1
        if sure.sum() < 5:
            return None
        d = float(np.median(patch[sure]))
        return (self.T @ np.array([(u - self.cx) / self.fx * d, -(v - self.cy) / self.fy * d, -d, 1.0]))[:3]


def spread(photos, n):
    """n photos far apart in place (m) and heading (1 rad counts as 1 m)."""
    f = np.array([[p.pos[0], p.pos[2], np.cos(p.yaw), np.sin(p.yaw)] for p in photos])
    pick = [0]
    d = np.linalg.norm(f - f[0], axis=1)
    while len(pick) < min(n, len(photos)):
        pick.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(f - f[pick[-1]], axis=1))
    return [photos[i] for i in sorted(pick)]


def ask(photo, cache, cache_file):
    b = io.BytesIO()
    photo.upright().save(b, "JPEG", quality=88)
    tag = hashlib.md5(f"{photo.name}|{ASK}".encode()).hexdigest()
    if tag in cache:
        return cache[tag]["text"], cache[tag]["s"]
    body = json.dumps({"model": MODEL, "stream": False, "think": False, "keep_alive": -1,
                       "messages": [{"role": "user", "content": ASK, "images": [base64.b64encode(b.getvalue()).decode()]}],
                       "options": {"temperature": 0, "num_predict": 300, "num_ctx": 8192}}).encode()
    began = time.time()
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", body,
                                                       {"Content-Type": "application/json"}), timeout=180) as r:
        text = json.loads(r.read())["message"]["content"]
    cache[tag] = {"text": text, "s": round(time.time() - began, 2)}
    cache_file.write_text(json.dumps(cache))
    return text, cache[tag]["s"]


def listed(text):
    """The model's list -> [(x, y, label)] in upright fractions; [] if it is not the asked shape."""
    found = re.search(r"\[.*\]", text, re.S)
    try:
        items = json.loads(found.group(0)) if found else []
    except ValueError:
        items = [json.loads(m) for m in re.findall(r"\{[^{}]*\}", text) if '"point"' in m and m.count('"') % 2 == 0]
    out = []
    for it in items if isinstance(items, list) else []:
        try:
            y, x = it["point"][:2]
            label = str(it.get("label", "")).lower().removeprefix("the ").removeprefix("a ").strip()
            if label:
                out.append((float(x) / 1000, float(y) / 1000, label))
        except (KeyError, TypeError, ValueError):
            pass
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    scan = Path(args[0])
    room = Path(args[1]) if len(args) > 1 else ROOT / "build" / "twin" / scan.name
    n = int(sys.argv[sys.argv.index("--photos") + 1]) if "--photos" in sys.argv else 60
    info = json.loads((room / "room.json").read_text())
    floor_y = info["floor_arkit_y_m"]
    photos = [Photo(str(m)[:-len("-meta.json")]) for m in sorted(scan.glob("k*-meta.json"))]
    chosen = spread(photos, n)
    cache_file = room / "landmarks-answers.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    obs, seconds = [], []
    print(f"{scan.name}: {len(photos)} photos, asking {MODEL} about {len(chosen)} ...", flush=True)
    for i, p in enumerate(chosen):
        text, s = ask(p, cache, cache_file)
        seconds.append(s)
        for x, y, label in listed(text):
            q = p.lift(x, y)
            if q is None:
                continue
            m = r2m.to_mujoco(q[None, :])[0]
            obs.append({"photo": p.name, "label": label, "x": float(m[0]), "y": float(m[1]), "z": float(m[2] - floor_y)})
        if i % 10 == 9:
            print(f"  {i + 1}/{len(chosen)} photos, {len(obs)} points", flush=True)
    groups = []
    for o in obs:                                                     # join by last word and place
        word = o["label"].split()[-1]
        word = {"tv": "TV", "cupboard": "wardrobe", "almirah": "wardrobe", "bookshelf": "shelf"}.get(word, word)
        near = [g for g in groups if g["word"] == word and np.hypot(g["x"] - o["x"], g["y"] - o["y"]) < JOIN_M]
        if near:
            g = near[0]
            g["obs"].append(o)
            g["x"], g["y"] = (float(np.median([q["x"] for q in g["obs"]])), float(np.median([q["y"] for q in g["obs"]])))
        else:
            groups.append({"word": word, "x": o["x"], "y": o["y"], "obs": [o]})
    marks = []
    for g in groups:
        seen = len({q["photo"] for q in g["obs"]})
        if seen < SEEN_MIN:
            continue
        labels = {}
        for q in g["obs"]:
            labels[q["label"]] = labels.get(q["label"], 0) + 1
        marks.append({"name": g["word"], "x": round(g["x"], 3), "y": round(g["y"], 3),
                      "z": round(float(np.median([q["z"] for q in g["obs"]])), 3), "seen": seen,
                      "labels": dict(sorted(labels.items(), key=lambda kv: -kv[1]))})
    marks.sort(key=lambda m: -m["seen"])
    seen_names = set()
    for m in marks:                                                   # a second bed -> "bed by the window"
        if m["name"] in seen_names:
            others = [o for o in marks if o["name"].split()[0] != m["name"]]
            if others:
                o = min(others, key=lambda o: np.hypot(o["x"] - m["x"], o["y"] - m["y"]))
                m["name"] = f"{m['name']} by the {o['name'].split()[0]}"
        seen_names.add(m["name"].split()[0])
    out = {"scan": str(scan), "model": MODEL, "photos": [p.name for p in chosen], "points": len(obs), "join_m": JOIN_M,
           "seen_min": SEEN_MIN, "model_s_median": float(np.median(seconds)) if seconds else None, "landmarks": marks}
    (room / "landmarks.json").write_text(json.dumps(out, indent=1))
    draw_map(room, marks)
    print(f"{len(marks)} landmarks from {len(obs)} points (model {out['model_s_median']} s per photo, median):")
    for m in marks:
        print(f"  {m['name']:<14} x {m['x']:6.2f}  y {m['y']:6.2f}  z {m['z']:4.2f}  seen in {m['seen']} photos  {m['labels']}")
    print(f"-> {room / 'landmarks.json'}, {room / 'landmarks.png'}")


def draw_map(room, marks):
    grid = np.load(room / "room-grid.npz")
    occ, cell, origin = grid["occupied"], float(grid["cell"]), grid["origin"]
    s = 12
    im = Image.new("RGB", (occ.shape[0] * s, occ.shape[1] * s), "white")
    d = ImageDraw.Draw(im)
    for (i, j) in np.argwhere(grid["floor"]):
        d.rectangle([i * s, (occ.shape[1] - 1 - j) * s, i * s + s - 1, (occ.shape[1] - 1 - j) * s + s - 1], fill=(225, 235, 225))
    for (i, j) in np.argwhere(occ):
        d.rectangle([i * s, (occ.shape[1] - 1 - j) * s, i * s + s - 1, (occ.shape[1] - 1 - j) * s + s - 1], fill=(150, 150, 150))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    for m in marks:
        px = (m["x"] - origin[0]) / cell * s
        py = (occ.shape[1] - (m["y"] - origin[1]) / cell) * s
        d.ellipse([px - 7, py - 7, px + 7, py + 7], fill=(200, 40, 40))
        d.text((px + 9, py - 10), f"{m['name']} ({m['seen']})", fill=(20, 20, 120), font=font)
    im.save(room / "landmarks.png")


if __name__ == "__main__":
    main()
