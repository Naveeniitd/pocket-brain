#!/usr/bin/env python3
"""Run the outline grasp-position method (sim/grasp_point.py) on a real
LiDAR capture from the phone.

  .venv/bin/python tools/lidar/outline_real.py logs/lidar/<folder> X Y [--gap N]
      X Y: the pointed pixel in the saved colour picture (1920x1440, as saved)

There is no true position to compare with, so this prints what can be checked:
the outline (saved as outline.png in the folder, upright), the object's size
as estimated, how far the position moves between the pictures of the capture,
and the distance the LiDAR itself reads on the object's front.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import grasp_point

SCALE = 0.5                                   # work at half the colour picture's size


def load(folder, n):
    meta = json.load(open(f"{folder}/{n}-meta.json"))
    W, H = int(meta["image_width"] * SCALE), int(meta["image_height"] * SCALE)
    picture = np.asarray(Image.open(f"{folder}/{n}-colour.jpg").convert("RGB").resize((W, H)))
    small = np.fromfile(f"{folder}/{n}-depth.bin", np.float32).reshape(meta["depth_height"], meta["depth_width"])
    depth = np.asarray(Image.fromarray(small, "F").resize((W, H), Image.BILINEAR)).astype(float)
    fx, fy, cx, cy = (meta[k] * SCALE for k in ("fx", "fy", "cx", "cy"))
    T = np.array(meta["camera_transform"]).T          # saved column by column
    # ARKit's camera axes are x right, y up, z towards the viewer; its world
    # has y up. Turn that into a frame with z up, as the method expects.
    to_up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])
    R = to_up @ T[:3, :3]
    cam = to_up @ T[:3, 3]

    def ray(px, py):
        return R @ np.array([(px + 0.5 - cx) / fx, -(py + 0.5 - cy) / fy, -1.0])

    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    local = np.stack([(u - cx) / fx * depth, -(v - cy) / fy * depth, -depth], axis=-1)
    return picture, depth, cam + local @ R.T, cam, ray


if __name__ == "__main__":
    folder = sys.argv[1].rstrip("/")
    u, v = float(sys.argv[2]) * SCALE, float(sys.argv[3]) * SCALE
    gap = int(sys.argv[sys.argv.index("--gap") + 1]) if "--gap" in sys.argv else 45
    centres = []
    for n in sorted(os.path.basename(f)[:2] for f in glob.glob(f"{folder}/*-meta.json")):
        picture, depth, points, cam, ray = load(folder, n)
        if "--v2" in sys.argv:
            centre, info = grasp_point.outline_v2_core(picture, depth, points, cam, ray, u, v, colour_gap=gap)
        else:
            centre, info = grasp_point.outline_core(picture, depth, points, cam, ray, u, v, colour_gap=gap,
                                                    shadow_proof="--shadow-proof" in sys.argv)
        if centre is None:
            print(f"picture {n}: {info}")
            continue
        a, b, c = info["plane"]
        offset = centre[:2] - cam[:2]
        print(f"picture {n}: object centre {1000 * np.linalg.norm(offset):.0f} mm from the camera along the desk, "
              f"front {info['front_mm']:.0f} mm, half-width {info['half_width_mm']:.0f} mm, "
              f"top {info['top_mm']:.0f} mm above the desk, outline {info['pixels']} pixels, "
              f"camera {1000 * (cam[2] - (a * cam[0] + b * cam[1] + c)):.0f} mm above the desk")
        centres.append(centre)
        if n == "00":
            shown = picture.copy()
            mask = info["mask"]
            edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    shown[np.roll(np.roll(edge, dy, 0), dx, 1)] = (255, 0, 255)
            shown[int(v) - 6:int(v) + 6, int(u) - 6:int(u) + 6] = (0, 255, 255)
            Image.fromarray(shown).rotate(-90, expand=True).save(f"{folder}/outline{'-v2' if '--v2' in sys.argv else '-shadow-proof' if '--shadow-proof' in sys.argv else ''}.png")
            # What the LiDAR itself says about the object: nearest readings inside the outline.
            lidar_front = np.percentile(np.linalg.norm(points[mask][:, :2] - cam[:2], axis=1), 2)
            print(f"            LiDAR's own nearest reading on the object: {1000 * lidar_front:.0f} mm along the desk")
    if len(centres) > 1:
        spread = 1000 * np.array(centres)[:, :2].std(axis=0)
        print(f"position spread over {len(centres)} pictures: {np.hypot(*spread):.1f} mm")
    print(f"outline picture: {folder}/outline.png")
