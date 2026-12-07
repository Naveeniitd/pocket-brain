#!/usr/bin/env python3
"""Picture and numbers of one world-sensing run (app mode BRAIN_WORLD=N, see app/RobotBrain/WorldSense.swift).

  tools/pull-logs.sh                                   (copies the phone's files to logs/phone/)
  .venv/bin/python tools/world/summary.py [folder]     (default: the newest logs/phone/**/world-*)

Draws the room from above and from the side: the mesh corners coloured by ARKit's class (wall, floor, table, seat, ...),
the path the phone took, and where keyframes were saved. Prints sizes measured from the mesh (floor height, ceiling height,
table heights). Output: build/world-<folder>.png
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
folder = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(root, "logs/phone/**/world-*"), recursive=True))[-1]
names = ["none", "wall", "floor", "ceiling", "table", "seat", "window", "door"]
colours = ["#b8b8b8", "#4c72b0", "#8c6d31", "#9aa5b1", "#dd8452", "#55a868", "#64b5cd", "#c44e52"]

points = np.fromfile(os.path.join(folder, "mesh-vertices.bin"), dtype=np.float32).reshape(-1, 3)
classes = np.fromfile(os.path.join(folder, "mesh-classes.bin"), dtype=np.uint8)
path = np.fromfile(os.path.join(folder, "path.bin"), dtype=np.float32).reshape(-1, 4)
keys = []
for meta in sorted(glob.glob(os.path.join(folder, "k*-meta.json"))):
    keys.append(json.load(open(meta))["camera_transform"][3][:3])
keys = np.array(keys).reshape(-1, 3)

print(f"{os.path.basename(folder)}: {len(points)} mesh corners, {len(path)} tracked positions, {len(keys)} keyframes")
if not len(path):
    sys.exit("no tracked positions in this run (tracking was never normal): nothing to draw")
if len(points):
    size = points.max(0) - points.min(0)
    print(f"mapped box: {size[0]:.2f} m x {size[2]:.2f} m, {size[1]:.2f} m high (ARKit frame: y is up, start of the session is 0)")
    for c, name in enumerate(names):
        ys = points[classes == c, 1]
        if len(ys):
            print(f"  {name:8} {len(ys):7} corners, height {np.median(ys):+.2f} m median ({np.percentile(ys, 5):+.2f} to {np.percentile(ys, 95):+.2f})")
    floor, ceiling = points[classes == 2, 1], points[classes == 3, 1]
    if len(floor) and len(ceiling):
        print(f"room height (ceiling median - floor median): {np.median(ceiling) - np.median(floor):.3f} m")
    if len(floor):
        print(f"phone height above the floor: {np.median(path[:, 2]) - np.median(floor):.2f} m median")

for log in sorted(glob.glob(os.path.join(root, "logs/phone/**/brainlog-*.jsonl"), recursive=True), reverse=True)[:40]:
    hit = [json.loads(l) for l in open(log, errors="replace") if '"world_summary"' in l and os.path.basename(folder) in l]
    if hit:
        s = hit[-1]
        print(f"from {os.path.basename(log)}:")
        for k in ("seconds", "frames_per_second", "tracking_normal_share", "tracking_other_frames", "path_m", "top_speed_m_s", "end_to_start_mm",
                  "end_to_start_turn_deg", "planes", "mesh_triangles", "keyframes", "face_share", "most_faces", "saved_map_kb", "saved_map_error", "thermal"):
            if k in s:
                print(f"  {k}: {s[k]}")
        break

rgb = [tuple(int(c[k:k + 2], 16) for k in (1, 3, 5)) for c in colours]
W, H, M = 900, 800, 50
sheet = Image.new("RGB", (2 * W, H + 40), "white")
draw = ImageDraw.Draw(sheet)
everything = np.vstack([points, path[:, 1:]]) if len(points) else path[:, 1:]
for n, (a, b, title) in enumerate(((0, 2, "from above (x right, z down), 1 square = 1 m"), (0, 1, "from the side (x right, height up), 1 square = 1 m"))):
    lo, hi = everything[:, [a, b]].min(0), everything[:, [a, b]].max(0)
    scale = min((W - 2 * M) / max(hi[0] - lo[0], 0.5), (H - 2 * M) / max(hi[1] - lo[1], 0.5))

    def px(q, n=n, a=a, b=b, lo=lo, hi=hi, scale=scale):
        x = n * W + M + (q[..., a] - lo[0]) * scale
        y = M + ((q[..., b] - lo[1]) if b == 2 else (hi[1] - q[..., b])) * scale
        return x, y
    for g in np.arange(np.floor(lo[0]), hi[0] + 1):                 # 1 m grid
        x = n * W + M + (g - lo[0]) * scale
        draw.line([(x, M), (x, H - M)], fill="#e6e6e6")
    for g in np.arange(np.floor(lo[1]), hi[1] + 1):
        y = M + ((g - lo[1]) if b == 2 else (hi[1] - g)) * scale
        draw.line([(n * W + M, y), ((n + 1) * W - M, y)], fill="#e6e6e6")
    for c in range(len(names)):
        sel = points[classes == c]
        if len(sel):
            xs, ys = px(sel)
            for x, y in zip(xs.astype(int), ys.astype(int)):
                sheet.putpixel((min(max(x, 0), 2 * W - 1), min(max(y, 0), H - 1)), rgb[c])
    xs, ys = px(path[:, 1:])
    draw.line(list(zip(xs, ys)), fill="black", width=2)
    if len(keys):
        for x, y in zip(*px(keys)):
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill="yellow", outline="black")
    draw.ellipse([xs[0] - 7, ys[0] - 7, xs[0] + 7, ys[0] + 7], fill="lime", outline="black")
    draw.rectangle([xs[-1] - 6, ys[-1] - 6, xs[-1] + 6, ys[-1] + 6], fill="red", outline="black")
    draw.text((n * W + M, 15), title, fill="black")
x = M
for name, colour in list(zip(names, rgb)) + [("phone path", (0, 0, 0)), ("start", (0, 255, 0)), ("end", (255, 0, 0)), ("keyframe", (255, 255, 0))]:
    draw.rectangle([x, H + 8, x + 14, H + 22], fill=colour, outline="black")
    draw.text((x + 20, H + 9), name, fill="black")
    x += 40 + 8 * len(name)
out = os.path.join(root, "build", f"world-{os.path.basename(folder)}.png")
sheet.save(out)
print("picture:", out)
