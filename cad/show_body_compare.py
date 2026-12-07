#!/usr/bin/env python3
"""Two body designs side by side, seen from the front at the same scale, with their measured width and height.

    git archive <old commit> cad sim | tar -x -C <old tree>
    .venv/bin/python cad/show_body_compare.py <old tree> [new tree, default this repository] [out, default docs/body-compare.png]

Each design is built by its own sim/robot_v3.py (prototype parts, arm parked, head level) and rendered by MuJoCo with a long
lens (near-orthographic). Width, length and height come from the bodies' own solids, the same way sim/test_room_edges.py
measures them; the arm-mount offset is the shoulder's distance from the centre line in that tree's cad/frame_parts.py.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SPAN, DIST, PX = 0.40, 12.0, 1000              # metres across the picture at the robot's centre plane, camera distance, pixels
LOOK_Z = SPAN / 2 - 0.03

RENDER = r'''
import json, math, os, sys
import mujoco, numpy as np
from PIL import Image
tree, out, SPAN, DIST, PX, LOOK_Z = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
sys.path.insert(0, os.path.join(tree, "cad")); sys.path.insert(0, os.path.join(tree, "sim"))
import robot_v3 as bot
bot.set_parts("prototype")
model, data = bot.build(arm=bot.FOLD, nod=0.0)
mujoco.mj_forward(model, data)
base = model.body("base").id
pts = []
for g in range(model.ngeom):
    if model.geom_bodyid[g] < base or model.geom_group[g] > 2 or model.geom_rgba[g][3] == 0:
        continue
    c, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half + c
    pts.append(corners @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
pts = np.concatenate(pts)
lo, hi = pts.min(0), pts.max(0)
bx, by = (float(v) for v in data.body("base").xpos[:2])
model.vis.global_.fovy = math.degrees(2 * math.atan(SPAN / 2 / DIST))
model.vis.global_.offwidth = model.vis.global_.offheight = PX
desk = model.geom("desk").id
model.geom_matid[desk] = -1
model.geom_rgba[desk] = (0.93, 0.94, 0.95, 1)
r = mujoco.Renderer(model, PX, PX)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = (bx, by, LOOK_Z)
cam.distance, cam.azimuth, cam.elevation = DIST, 180, 0.0
r.update_scene(data, camera=cam)
Image.fromarray(r.render()).save(out + ".png")
json.dump({"lo": lo.tolist(), "hi": hi.tolist(), "base_y": by, "shoulder_y": float(bot.SHOULDER[1]), "shoulder_z": float(bot.SHOULDER[2]),
           "width_mm": round(float(hi[1] - lo[1]) * 1000), "length_mm": round(float(hi[0] - lo[0]) * 1000),
           "height_mm": round(float(hi[2]) * 1000), "mass_g": round(float(model.body_subtreemass[base]) * 1000)}, open(out + ".json", "w"))
'''


def render(tree, out):
    subprocess.run([sys.executable, "-c", RENDER, tree, out, str(SPAN), str(DIST), str(PX), str(LOOK_Z)], check=True,
                   stderr=subprocess.DEVNULL)
    with open(out + ".json") as f:
        return json.load(f)


def main():
    from PIL import Image, ImageDraw
    old_tree = os.path.abspath(sys.argv[1])
    new_tree = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else ROOT
    out = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else os.path.join(ROOT, "docs", "body-compare.png")
    work = os.path.join(ROOT, "build", "body-compare")
    os.makedirs(work, exist_ok=True)
    designs = [("Previous design", render(old_tree, os.path.join(work, "old"))),
               ("Current design", render(new_tree, os.path.join(work, "new")))]
    k = PX / SPAN                                            # pixels per metre
    X = lambda d, y: PX / 2 + (y - d["base_y"]) * k          # camera faces the robot: its left (+y) is the picture's right
    Z = lambda z: PX / 2 - (z - LOOK_Z) * k
    crop = (110, 40, 890, 1000)
    pw, ph = crop[2] - crop[0], crop[3] - crop[1]
    sheet = Image.new("RGB", (2 * pw + 60, ph + 150), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    ink, quiet, accent = (22, 32, 43), (90, 104, 119), (31, 85, 214)
    for i, (title, d) in enumerate(designs):
        ox, oy = 20 + i * (pw + 20), 80
        sheet.paste(Image.open(os.path.join(work, ("old", "new")[i] + ".png")).crop(crop), (ox, oy))
        px = lambda y: ox + X(d, y) - crop[0]
        pz = lambda z: oy + Z(z) - crop[1]
        draw.text((ox, 18), title, fill=ink, font_size=38)
        # centre line and arm-mount offset
        cx = px(d["base_y"])
        for yy in range(int(pz(0.29)), int(pz(0.0)), 14):
            draw.line([(cx, yy), (cx, yy + 7)], fill=quiet, width=2)
        sx, sz = px(d["shoulder_y"]), pz(d["shoulder_z"])
        draw.line([(sx, sz), (cx, sz)], fill=accent, width=4)
        draw.ellipse([sx - 7, sz - 7, sx + 7, sz + 7], fill=accent)
        label, at = f"arm mount {abs(d['shoulder_y'] - d['base_y']) * 1000:.0f} mm from the centre", (min(sx, cx) - 4, sz + 16)
        box = draw.textbbox(at, label, font_size=26)
        draw.rounded_rectangle([box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 6], radius=6, fill=(255, 255, 255), outline=accent, width=2)
        draw.text(at, label, fill=accent, font_size=26)
        # width
        y0 = pz(0.0) + 34
        a, b = px(d["lo"][1]), px(d["hi"][1])
        draw.line([(a, y0), (b, y0)], fill=ink, width=3)
        for e in (a, b):
            draw.line([(e, y0 - 12), (e, y0 + 12)], fill=ink, width=3)
        draw.text(((a + b) / 2 - 80, y0 + 12), f"{d['width_mm']} mm wide", fill=ink, font_size=30)
        # height
        x0 = ox + pw - 46
        t, f = pz(d["hi"][2]), pz(0.0)
        draw.line([(x0, t), (x0, f)], fill=ink, width=3)
        for e in (t, f):
            draw.line([(x0 - 12, e), (x0 + 12, e)], fill=ink, width=3)
        draw.text((x0 - 150, t - 40), f"{d['height_mm']} mm tall", fill=ink, font_size=30)
    draw.text((20, ph + 100), "Front view, same scale, arm parked, head level. Simulated model built from each design's CAD sizes.",
              fill=quiet, font_size=26)
    sheet.save(out)
    print(json.dumps({t: {k2: d[k2] for k2 in ("width_mm", "length_mm", "height_mm", "mass_g")} | {"arm_mount_mm": round(abs(d["shoulder_y"]) * 1000, 1)}
                      for t, d in designs}))
    print(out)


if __name__ == "__main__":
    main()
