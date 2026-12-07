#!/usr/bin/env python3
"""Make pointing test scenes with known object positions.

  .venv/bin/python tools/pointing/make_scenes.py

Writes build/pointing/scene-NN.png (1600x1000, a grey desk with coloured
shapes) and build/pointing/scenes.json. Each scene has 5 objects, one per
size class, each a unique colour+shape, plus one query for an object that is
NOT in the scene. Boxes are in pixels: [x0, y0, x1, y1]. Fixed random seed,
so the scenes are the same on every run.
"""
import json
import os
import random

from PIL import Image, ImageDraw

W, H = 1600, 1000
COLOURS = {"red": "#C02020", "blue": "#2040C0", "green": "#208030", "yellow": "#E0C020",
           "orange": "#E07010", "purple": "#7030A0", "black": "#101010", "white": "#F4F4F4"}
SHAPES = ["square", "circle", "triangle"]
SIZES = {"large": 220, "medium": 120, "small": 60, "tiny": 30, "speck": 16}  # width in px
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "build", "pointing")
os.makedirs(OUT, exist_ok=True)
rng = random.Random(20261205)
scenes = []
for n in range(12):
    image = Image.new("RGB", (W, H), "#8A8A80")
    draw = ImageDraw.Draw(image)
    combos = rng.sample([(c, s) for c in COLOURS for s in SHAPES], 6)
    boxes, targets = [], []
    for (colour, shape), (size_name, size) in zip(combos[:5], SIZES.items()):
        while True:
            x0, y0 = rng.randint(40, W - size - 40), rng.randint(40, H - size - 40)
            box = [x0, y0, x0 + size, y0 + size]
            if all(box[2] + 30 < b[0] or b[2] + 30 < box[0] or box[3] + 30 < b[1]
                   or b[3] + 30 < box[1] for b in boxes):
                break
        boxes.append(box)
        if shape == "square":
            draw.rectangle(box, fill=COLOURS[colour])
        elif shape == "circle":
            draw.ellipse(box, fill=COLOURS[colour])
        else:
            draw.polygon([(x0 + size / 2, y0), (x0, y0 + size), (x0 + size, y0 + size)],
                         fill=COLOURS[colour])
        targets.append({"query": f"the {colour} {shape}", "present": True, "size": size_name,
                        "box": box})
    targets.append({"query": f"the {combos[5][0]} {combos[5][1]}", "present": False})
    name = f"scene-{n:02d}.png"
    image.save(os.path.join(OUT, name))
    scenes.append({"image": name, "width": W, "height": H, "targets": targets})
json.dump(scenes, open(os.path.join(OUT, "scenes.json"), "w"), indent=1)
print(f"{len(scenes)} scenes, {sum(len(s['targets']) for s in scenes)} queries in {OUT}")
