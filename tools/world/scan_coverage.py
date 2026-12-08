"""Coverage of a room scan, the same measure the phone shows while scanning (app/RobotBrain/ScanCoverage.swift): the floor is cut
into 25 cm cells; at each photo, every 8th LiDAR depth pixel (medium or high confidence, 0.2-4 m) is put into its cell, and the
direction of the view ray in the floor plane is remembered (8 sectors of 45 degrees). A cell counts as covered when it was seen
from at least 3 directions (a wall is visible from its front half only: 4-5 sectors at most).
    .venv/bin/python tools/world/scan_coverage.py <scan folder> [--png out.png]
Prints cells seen, the share covered (>= 3 directions), the shares seen from 1 and 2 directions, and how the share grew over the photos."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan_frames as sf  # noqa: E402

CELL = 0.25
SECTORS = 8


def frame_bits(f, step=8, near=0.2, far=4.0, min_confidence=1):
    """(cell keys N x 2, sector bit N) for one frame, sampled like the phone: rows and columns 4, 12, 20, ..."""
    d, conf = f["depth"], f.get("confidence")
    h, w = d.shape
    v, u = np.mgrid[step // 2:h:step, step // 2:w:step]
    z = d[v, u]
    ok = np.isfinite(z) & (z > near) & (z < far)
    if conf is not None:
        ok &= conf[v, u] >= min_confidence
    u, v, z = u[ok], v[ok], z[ok]
    k = f["width"] / w                                                   # depth pixel -> full picture pixel (as the phone)
    fx, fy, cx, cy = f["fx"] / k, f["fy"] / k, f["cx"] / k, f["cy"] / k
    cam = np.stack([(u - cx) / fx * z, -(v - cy) / fy * z, -z, np.ones_like(z)], axis=1)
    p = (f["pose"] @ cam.T).T[:, :3]
    eye = f["pose"][:3, 3]
    a = np.arctan2(p[:, 2] - eye[2], p[:, 0] - eye[0])
    sector = (((a + np.pi) / (2 * np.pi) * SECTORS).astype(int)) & (SECTORS - 1)
    keys = np.floor(p[:, [0, 2]] / CELL).astype(np.int64)
    return keys, (1 << sector).astype(np.uint16)


def coverage(frames_list):
    """dict cell -> direction bits, and the covered share after each photo."""
    cells, growth = {}, []
    for f in frames_list:
        if "depth" not in f:
            growth.append(growth[-1] if growth else 0.0)
            continue
        keys, bits = frame_bits(f)
        for (x, z), b in zip(map(tuple, keys), bits):
            cells[(x, z)] = cells.get((x, z), 0) | int(b)
        n = np.array([bin(b).count("1") for b in cells.values()])
        growth.append(float((n >= 3).mean()) if len(n) else 0.0)
    return cells, growth


def summary(cells):
    n = np.array([bin(b).count("1") for b in cells.values()])
    return {"cells": int(len(n)), "covered_share": round(float((n >= 3).mean()), 3),
            "share_1_direction": round(float((n == 1).mean()), 3), "share_2_directions": round(float((n == 2).mean()), 3),
            "median_directions": float(np.median(n))}


def picture(cells, out):
    from PIL import Image
    xs = [k[0] for k in cells]; zs = [k[1] for k in cells]
    x0, z0 = min(xs), min(zs)
    img = np.full((max(zs) - z0 + 1, max(xs) - x0 + 1, 3), 30, np.uint8)
    for (x, z), b in cells.items():
        n = bin(b).count("1")
        img[z - z0, x - x0] = (60, 200, 80) if n >= 3 else (230, 200, 40) if n == 2 else (220, 60, 50)   # as on the phone
    Image.fromarray(img).resize((img.shape[1] * 12, img.shape[0] * 12), Image.NEAREST).save(out)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    scan = Path(args[0])
    fs = sf.frames(scan)
    cells, growth = coverage(fs)
    s = summary(cells)
    s["photos"] = len(fs)
    s["covered_share_by_photo"] = {str(i): round(growth[i - 1], 3) for i in (50, 100, 200, 300, 400, 500, len(fs)) if 0 < i <= len(fs)}
    print(json.dumps(s, indent=1))
    if "--png" in args:
        picture(cells, args[args.index("--png") + 1])
