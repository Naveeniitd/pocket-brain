#!/usr/bin/env python3
"""How bad can the depth picture get before picking fails?

  .venv/bin/python sim/test_depth.py [scenes]      default 20

The simulator's depth is perfect; the iPhone's LiDAR is not. This test spoils
the depth picture in steps and, for each step, computes the grasp position two
ways and lets the arm pick. The pointed pixel is the true top centre of the
block (no vision model), so only depth is being tested.

Spoiling steps:
  perfect          1280x960, exact
  256x192          the size ARKit delivers (averaged down, smoothed back up)
  + noise N mm     random error added to each of the 256x192 values
  dots WxH         only a grid of WxH measured points, the rest filled in
                   (the LiDAR measures a few hundred dots; 32x24 is about one
                   dot every 2 cm on the desk at this distance)
Methods:
  region   current method: grow the object's region in the depth picture and
           take the centre of its top face
  colour   depth is used only for the desk surface (a plane fitted to all
           points) and one height number for the object; the object's outline
           comes from the colour picture, which stays sharp

The spoiling levels are estimates, not measurements of the real phone.
"""
import os
import random
import sys

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desk_sim as sim



def resize(a, size, how):
    return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize(size, how))


def spoil(depth, grid, noise_mm, rng, dots=False):
    """grid: (w, h) of the coarse depth picture. dots: take single samples at
    the grid points instead of averaging each cell."""
    if grid is None:
        return depth
    if dots:
        us = ((np.arange(grid[0]) + 0.5) * sim.CAM_W / grid[0]).astype(int)
        vs = ((np.arange(grid[1]) + 0.5) * sim.CAM_H / grid[1]).astype(int)
        small = depth[np.ix_(vs, us)]
    else:
        small = resize(depth, grid, Image.BOX)
    small = small + rng.normal(0, noise_mm / 1000, small.shape)
    return resize(small, (sim.CAM_W, sim.CAM_H), Image.BILINEAR)


def fit_desk(points):
    """The desk surface (see grasp_point.fit_desk). The first version here, a
    trimmed least-squares fit, tilted by 13% in the side view because the wall
    and the arm are in the picture."""
    import grasp_point
    return grasp_point.fit_desk(points)


def colour_region(picture, u, v, tolerance=40):
    """Connected pixels whose colour is close to the colour at (u, v)."""
    close = np.abs(picture.astype(int) - picture[v, u].astype(int)).sum(axis=-1) < tolerance
    region = np.zeros_like(close)
    stack = [(v, u)]
    region[v, u] = True
    while stack:
        r, c = stack.pop()
        for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= rr < sim.CAM_H and 0 <= cc < sim.CAM_W and close[rr, cc] and not region[rr, cc]:
                region[rr, cc] = True
                stack.append((rr, cc))
    return region


def colour_method(camera, data, picture, depth, u, v):
    points = camera.world_points(data, depth)
    a, b, c = fit_desk(points)
    region = colour_region(picture, int(u), int(v))
    height = points[..., 2] - (points[..., 0] * a + points[..., 1] * b + c)
    # One height number from many pixels. HEIGHT_PERCENTILE 50 = the middle
    # reading; higher = trust the highest readings (sparse dots that miss the
    # object pull the filled-in values down, never up).
    h = float(np.percentile(height[region], HEIGHT_PERCENTILE))
    # Where the rays through the region's pixels cross the plane "desk + h".
    cam = data.cam(camera.model.camera("head").id)
    far = camera.world_points(data, np.ones((sim.CAM_H, sim.CAM_W)))[region]      # points 1 m along each ray
    d = far - cam.xpos
    n = np.array([-a, -b, 1.0])
    t = (c + h - cam.xpos @ n) / (d @ n)
    return (cam.xpos + d * t[:, None]).mean(axis=0), h


HEIGHT_PERCENTILE = float(os.environ.get("HEIGHT_PERCENTILE", "50"))
ONLY = os.environ.get("ONLY_METHOD")

LEVELS = [("perfect", None, 0, False), ("256x192", (256, 192), 0, False),
          ("256x192 + noise 2 mm", (256, 192), 2, False),
          ("256x192 + noise 5 mm", (256, 192), 5, False),
          ("256x192 + noise 10 mm", (256, 192), 10, False),
          ("dots 64x48", (64, 48), 0, True), ("dots 32x24", (32, 24), 0, True),
          ("dots 32x24 + noise 5 mm", (32, 24), 5, True),
          ("dots 32x24 + noise 10 mm", (32, 24), 10, True)]

if __name__ == "__main__":
    scenes = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    print(f"{'depth picture':26} {'method':7} {'position error mm':>24} {'picked':>8}  notes")
    for label, grid, noise, dots in LEVELS:
        for method in ([ONLY] if ONLY else ["region", "colour"]):
            rng, noise_rng = random.Random(1), np.random.default_rng(5)
            errors, wins, none, unreachable, heights = [], 0, 0, 0, []
            for n in range(scenes):
                objects = sim.random_objects(rng)
                model, data = sim.build(objects)
                for _ in range(100):
                    mujoco.mj_step(model, data)
                camera = sim.Camera(model)
                target = objects[0]
                rest = data.body(target["name"]).xpos.copy()
                u, v = camera.world_to_pixel(data, rest + [0, 0, target["height"] / 2])
                depth = spoil(camera.depth(data), grid, noise, noise_rng, dots)
                if method == "region":
                    centre = camera.object_top_centre(data, depth, u, v)
                else:
                    centre, h = colour_method(camera, data, camera.colour(data), depth, u, v)
                    heights.append(1000 * h)
                if centre is None:
                    none += 1
                    continue
                errors.append(1000 * np.hypot(centre[0] - rest[0], centre[1] - rest[1]))
                reachable = sim.pick(model, data, centre[0], centre[1])
                unreachable += not reachable
                wins += bool(reachable and data.body(target["name"]).xpos[2] - rest[2] > 0.03)
            e = sorted(errors) or [float("nan")]
            notes = (f"{none} seen as bare desk; " if none else "") + \
                    (f"{unreachable} unreachable; " if unreachable else "") + \
                    (f"height read as {np.median(heights):.0f} mm (true 50)" if heights else "")
            print(f"{label:26} {method:7} median {e[len(e) // 2]:5.1f}  max {e[-1]:5.1f} "
                  f"{wins:5d}/{scenes}  {notes}", flush=True)
