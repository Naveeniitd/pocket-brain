#!/usr/bin/env python3
"""From one camera look at a pointed thing: where it is, which way it lies,
how long, wide and tall it is, so the gripper can be turned and opened for it.

measure(picture, depth, points, cam, ray, u, v) -> (dict, "") or (None, reason)
  picture (H, W, 3) colour; depth (H, W); points (H, W, 3) world position of
  every pixel (z up); cam: camera position; ray(px, py): a pixel's viewing
  direction; (u, v): the pixel the vision model pointed at.
  dict: x, y (middle, on the desk), yaw (direction of the long side, rad),
        length, width, top (m), standing (True: taller than 4 cm), pixels,
        colour (middle red, green, blue of the outline, 0-255)

How: the outline comes from COLOUR (sharp; the phone's depth is coarse and
smeared at edges, and things under 12 mm hardly show in it). Depth is used
for the desk surface and the thing's height only.
  lying / flat thing: every outline pixel's line of sight is cut with a level
      plane half the thing's height above the desk; the smallest rectangle
      round that patch gives turn, length and width (less the part of
      the patch that is the thing's side, seen because the camera looks at a slant).
  standing thing: sim/grasp_point.py outline v2 (front edge + half width).
"""
import math

import numpy as np

import grasp_point

STANDING = 0.040


def measure(picture, depth, points, cam, ray, u, v):
    centre1, d1 = grasp_point.outline_core(picture, depth, points, cam, ray, u, v, shadow_proof=True)
    if centre1 is None:
        return None, d1
    mask = d1["mask"]
    a, b, c = grasp_point.fit_desk(points)
    height = points[..., 2] - (points[..., 0] * a + points[..., 1] * b + c)
    top = float(np.percentile(height[mask], 90))
    if top > STANDING:
        centre2, d2 = grasp_point.outline_v2_core(picture, depth, points, cam, ray, u, v)
        if centre2 is not None:
            return {"x": float(centre2[0]), "y": float(centre2[1]), "yaw": 0.0, "length": d2["half_width_mm"] / 500,
                    "width": d2["half_width_mm"] / 500, "top": d2["top_mm"] / 1000, "standing": True, "pixels": d2["pixels"],
                    "colour": np.median(picture[mask].astype(float), axis=0)}, ""
    top = max(top, 0.006)
    rows, cols = np.nonzero(mask)
    keep = slice(None, None, max(1, len(rows) // 4000))
    dirs = np.array([ray(x, y) for y, x in zip(rows[keep], cols[keep])])
    level = a * cam[0] + b * cam[1] + c + top / 2                 # plane half-way up the thing (desk taken as level)
    t = (level - cam[2]) / dirs[:, 2]
    xy = cam[:2] + dirs[:, :2] * t[:, None]
    mid = xy.mean(axis=0)
    # smallest rectangle round the patch (tried every 1 deg): steadier than the patch's main direction
    # for things that are not much longer than wide
    best = None
    for deg in range(180):
        d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        p1, p2 = (xy - mid) @ d, (xy - mid) @ np.array([-d[1], d[0]])
        e1, e2 = np.percentile(p1, [1, 99]), np.percentile(p2, [1, 99])
        area = (e1[1] - e1[0]) * (e2[1] - e2[0])
        if best is None or area < best[0]:
            best = (area, d, e1, e2)
    _, long_dir, (lo, hi), (lo2, hi2) = best
    if hi2 - lo2 > hi - lo:                                     # make long_dir the longer side
        long_dir, lo, hi, lo2, hi2 = np.array([-long_dir[1], long_dir[0]]), lo2, hi2, -hi, -lo
    mid = mid + long_dir * (lo + hi) / 2 + np.array([-long_dir[1], long_dir[0]]) * (lo2 + hi2) / 2
    # The camera looks down at a slant, so it also sees the thing's side: along the line of sight the
    # patch is longer than the thing by (height x tan of the slant). Take that off each direction's share.
    sight = np.array([mid[0] - cam[0], mid[1] - cam[1]])
    extra = top * np.linalg.norm(sight) / max(cam[2] - level, 1e-6)
    sight /= np.linalg.norm(sight)
    hi -= extra * abs(sight @ long_dir)
    hi2 -= extra * abs(sight @ np.array([-long_dir[1], long_dir[0]]))
    return {"x": float(mid[0]), "y": float(mid[1]), "yaw": math.atan2(long_dir[1], long_dir[0]) % math.pi, "length": float(hi - lo),
            "width": float(hi2 - lo2), "top": top, "standing": False, "pixels": int(mask.sum()),
            "colour": np.median(picture[mask].astype(float), axis=0)}, ""


def as_spec(seen, name):
    """What was measured, in the form sim/objects.py plans a grasp for."""
    if seen["standing"]:
        return {"name": name, "shape": "cyl", "dims": (seen["width"] / 2, seen["top"]), "lying": False}
    return {"name": name, "shape": "box", "dims": (seen["length"], seen["width"], seen["top"])}
