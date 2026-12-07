#!/usr/bin/env python3
"""Measure how good the iPhone's real LiDAR depth is.

  .venv/bin/python tools/lidar/measure.py [frames] [--height MM] [--width MM] [--label NAME]
  .venv/bin/python tools/lidar/measure.py --again logs/lidar/<folder> [...]   re-analyse

Point the phone at a flat surface (desk) with ONE object standing on it near
the middle of the picture. Phone plugged in and unlocked, held still. The app
records depth pictures (BRAIN_LIDAR mode, about 5 s), they are copied to
logs/lidar/, and this prints:
  flat-surface noise   how far depth readings scatter around the fitted surface
  frame-to-frame noise how much one pixel's reading changes between pictures
  object               height and width as the depth picture sees them;
                       give the ruler values with --height / --width (mm) to
                       get the error
Also saves height.png (height above the surface, object outlined) per capture.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def capture(frames):
    before = set(os.listdir("logs"))
    result = subprocess.run(["tools/run.sh", "--no-build", "--seconds", "40",
                             "--env", f"BRAIN_LIDAR={frames}"], capture_output=True, text=True)
    new = [f for f in set(os.listdir("logs")) - before if f.startswith("run-")]
    if result.returncode != 0 or not new:
        sys.exit("phone run failed: " + result.stderr.strip())
    events = [json.loads(l[6:]) for l in open(os.path.join("logs", new[0]), errors="replace")
              if l.startswith("BRAIN {")]
    names = [e["folder"] for e in events if e["event"] == "lidar_frame"]
    if not names:
        sys.exit("the phone saved no depth pictures: "
                 + str([e.get("message") for e in events if e["event"] == "error"]))
    os.makedirs("logs/lidar", exist_ok=True)
    config = dict(l.strip().split("=", 1) for l in subprocess.run(
        ["bash", "-c", "source tools/config.sh; echo DEVICE_ID=$DEVICE_ID; echo BUNDLE_ID=$BUNDLE_ID"],
        capture_output=True, text=True).stdout.splitlines())
    subprocess.run(["xcrun", "devicectl", "device", "copy", "from", "--device", config["DEVICE_ID"],
                    "--domain-type", "appDataContainer", "--domain-identifier", config["BUNDLE_ID"],
                    "--source", f"Documents/logs/{names[0]}", "--destination", f"logs/lidar/{names[0]}"],
                   capture_output=True, text=True)
    return f"logs/lidar/{names[0]}"


def load(folder, n, kind="depth"):
    meta = json.load(open(f"{folder}/{n}-meta.json"))
    w, h = meta["depth_width"], meta["depth_height"]
    depth = np.fromfile(f"{folder}/{n}-{kind}.bin", np.float32).reshape(h, w).astype(float)
    conf = np.fromfile(f"{folder}/{n}-confidence.bin", np.uint8).reshape(h, w)
    s = w / meta["image_width"]
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    points = np.stack([(u - meta["cx"] * s) / (meta["fx"] * s) * depth,
                       (v - meta["cy"] * s) / (meta["fy"] * s) * depth, depth], axis=-1)
    return depth, conf, points, meta


def fit_plane(p, rng):
    """Dominant flat surface: (unit normal pointing at the camera, offset)."""
    best, best_count = None, -1
    for _ in range(300):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        count = (np.abs((p - a) @ n) < 0.005).sum()
        if count > best_count:
            best, best_count = (n, a), count
    n, a = best
    inliers = p[np.abs((p - a) @ n) < 0.005]
    centre = inliers.mean(axis=0)
    n = np.linalg.svd(inliers - centre)[2][-1]
    if n[2] > 0:                       # make "up" point from the surface to the camera
        n = -n
    return n, centre


def blob_at_centre(mask):
    """Connected group of True pixels nearest the middle of the picture,
    ignoring groups that touch the picture's edge or cover more than 15% of it
    (walls and furniture behind the desk, not an object on it)."""
    h, w = mask.shape
    todo = mask.copy()
    best, best_d = None, 1e18
    for r0, c0 in zip(*np.nonzero(mask)):
        if not todo[r0, c0]:
            continue
        region = np.zeros_like(mask)
        stack = [(r0, c0)]
        region[r0, c0] = True
        todo[r0, c0] = False
        while stack:
            r, c = stack.pop()
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= rr < h and 0 <= cc < w and todo[rr, cc]:
                    todo[rr, cc] = False
                    region[rr, cc] = True
                    stack.append((rr, cc))
        ys, xs = np.nonzero(region)
        if (len(ys) < 4 or len(ys) > 0.15 * h * w
                or ys.min() == 0 or xs.min() == 0 or ys.max() == h - 1 or xs.max() == w - 1):
            continue
        d = (ys.mean() - h / 2) ** 2 + (xs.mean() - w / 2) ** 2
        if d < best_d:
            best, best_d = region, d
    return best


def analyse(folder, true_height, true_width, label):
    rng = np.random.default_rng(0)
    frames = sorted(os.path.basename(f)[:2] for f in glob.glob(f"{folder}/*-meta.json"))
    out = {"folder": folder, "label": label, "frames": len(frames)}
    for kind in ("depth", "smooth"):
        if not os.path.exists(f"{folder}/{frames[0]}-{kind}.bin"):
            continue
        stack = np.stack([load(folder, n, kind)[0] for n in frames])
        depth, conf, points, meta = load(folder, frames[0], kind)
        valid = np.isfinite(depth) & (depth > 0)
        normal, centre = fit_plane(points[valid], rng)
        height = (points - centre) @ normal
        flat = valid & (np.abs(height) < 0.004)
        distance = abs(centre @ normal)
        r = {"surface_distance_mm": 1000 * distance,
             "centre_depth_mm": 1000 * depth[depth.shape[0] // 2, depth.shape[1] // 2],
             "surface_share_pct": 100 * flat.mean(),
             "flat_noise_mm": 1000 * height[flat].std(),
             "frame_to_frame_mm": 1000 * float(np.median(stack.std(axis=0)[flat])) if len(frames) > 1 else None,
             "confidence_pct": {name: round(100 * float((conf == i).mean()), 1)
                                for i, name in enumerate(("low", "medium", "high"))}}
        obj = blob_at_centre(valid & (height > 0.008))
        if obj is not None and obj.sum() >= 4:
            hs = 1000 * height[obj]
            on_plane = points[obj] - np.outer(height[obj], normal)
            spread = (on_plane - on_plane.mean(axis=0)) @ np.linalg.svd(on_plane - on_plane.mean(axis=0),
                                                                         full_matrices=False)[2][:2].T
            extent = 1000 * (spread.max(axis=0) - spread.min(axis=0))
            r["object"] = {"depth_pixels": int(obj.sum()), "height_median_mm": float(np.median(hs)),
                           "height_p90_mm": float(np.percentile(hs, 90)), "height_max_mm": float(hs.max()),
                           "footprint_mm": [float(extent[0]), float(extent[1])],
                           "mm_per_depth_pixel": 1000 * distance / (meta["fx"] * depth.shape[1] / meta["image_width"])}
        out[kind] = r
        if kind == "depth":
            shade = np.clip(height / 0.08, 0, 1)
            rgb = np.stack([255 * shade, 255 * (1 - np.abs(shade - 0.5) * 2), 255 * (1 - shade)], -1)
            rgb[~valid] = 0
            if obj is not None:
                edge = obj & ~(np.roll(obj, 1, 0) & np.roll(obj, -1, 0) & np.roll(obj, 1, 1) & np.roll(obj, -1, 1))
                rgb[edge] = 255
            Image.fromarray(rgb.astype(np.uint8)).resize((1024, 768), Image.NEAREST).save(f"{folder}/height.png")
    out["true_height_mm"], out["true_width_mm"] = true_height, true_width
    json.dump(out, open(f"{folder}/result.json", "w"), indent=1)

    print(f"\ncapture {folder}  ({label or 'no label'}, {len(frames)} pictures, 256x192)")
    for kind, name in (("depth", "as measured"), ("smooth", "smoothed by ARKit")):
        if kind not in out:
            continue
        r = out[kind]
        print(f" {name}:")
        print(f"  flat surface {r['surface_distance_mm']:.0f} mm away, {r['surface_share_pct']:.0f}% of the picture; "
              f"confidence {r['confidence_pct']}")
        print(f"  flat-surface noise {r['flat_noise_mm']:.2f} mm (spread around the fitted surface, readings within 4 mm)")
        if r["frame_to_frame_mm"] is not None:
            print(f"  frame-to-frame noise {r['frame_to_frame_mm']:.2f} mm (typical pixel, {len(frames)} pictures)")
        o = r.get("object")
        if not o:
            print("  object: nothing stands more than 8 mm above the surface")
            continue
        print(f"  object: {o['depth_pixels']} depth pixels ({o['mm_per_depth_pixel']:.1f} mm each); height "
              f"median {o['height_median_mm']:.0f}, 90% {o['height_p90_mm']:.0f}, max {o['height_max_mm']:.0f} mm; "
              f"footprint {o['footprint_mm'][0]:.0f} x {o['footprint_mm'][1]:.0f} mm")
        if true_height:
            print(f"  height error vs ruler ({true_height:.0f} mm): median {o['height_median_mm'] - true_height:+.0f}, "
                  f"90% {o['height_p90_mm'] - true_height:+.0f}, max {o['height_max_mm'] - true_height:+.0f} mm")
        if true_width:
            print(f"  width error vs ruler ({true_width:.0f} mm): {min(o['footprint_mm']) - true_width:+.0f} mm (short side)")
    print(f" pictures: {folder}/height.png, {folder}/00-colour.jpg")


if __name__ == "__main__":
    numbers = [a for a in sys.argv[1:] if a.isdigit() and sys.argv[sys.argv.index(a) - 1] not in ("--height", "--width")]
    folder = option("--again") or capture(int(numbers[0]) if numbers else 5)
    analyse(folder.rstrip("/"), float(option("--height", 0)), float(option("--width", 0)), option("--label", ""))
