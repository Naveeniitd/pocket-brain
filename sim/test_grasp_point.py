#!/usr/bin/env python3
"""Compare three ways of turning a pointed pixel into a grasp position, from
the planned side view and from above, as the depth picture gets worse.

  .venv/bin/python sim/test_grasp_point.py [scenes]      default 20

Methods: region (depth only), colour (older colour method, test_depth.py),
outline (sim/grasp_point.py). The pointed pixel is the middle of the block as
the camera sees it (true pixel, no vision model). Depth levels:
  256x192 + 2 mm     about what the real phone showed on a flat desk
  + smear            depth trails away behind objects instead of stepping
                     back to the desk (seen behind the real cube; the amount
                     here is an estimate: 10 mm per depth row on top of the desk's own slope)
  dots 32x24 + 5 mm  a pessimistic level
"""
import os
import random
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desk_sim as sim
import grasp_point
import test_depth
import test_side_view


def smear(depth, grid=(256, 192), step=0.010):
    """Going up the picture (away from the camera), the distance may grow by
    at most the desk's own row-to-row change plus `step`. Behind an object the
    true distance jumps; this turns the jump into a ramp."""
    small = test_depth.resize(depth, grid, test_depth.Image.BOX).copy()
    for row in range(small.shape[0] - 2, -1, -1):
        usual = max(float(np.median(small[row] - small[row + 1])), 0.0)
        small[row] = np.minimum(small[row], small[row + 1] + usual + step)
    return test_depth.resize(small, (sim.CAM_W, sim.CAM_H), test_depth.Image.BILINEAR)


LEVELS = [("perfect", lambda d, r: d),
          ("256x192 + 2 mm noise", lambda d, r: test_depth.spoil(d, (256, 192), 2, r)),
          ("256x192 + 2 mm + smear", lambda d, r: smear(test_depth.spoil(d, (256, 192), 2, r))),
          ("256x192 + 5 mm + smear", lambda d, r: smear(test_depth.spoil(d, (256, 192), 5, r))),
          ("dots 32x24 + 5 mm", lambda d, r: test_depth.spoil(d, (32, 24), 5, r, dots=True))]
VIEWS = [v for v in test_side_view.VIEWS if v[0] in ("upright, 20 deg down", "from above (old)")]

if __name__ == "__main__":
    scenes = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    for view_name, view in VIEWS:
        sim.set_camera(**view)
        print(f"\ncamera: {view_name}")
        print(f"{'depth picture':26}" + "".join(f"{m + ': error mm, picks':>34}" for m in ("region", "outline", "outline v2")))
        for label, spoil in LEVELS:
            line = f"{label:26}"
            for method in ("region", "outline", "outline v2"):
                rng, noise_rng = random.Random(1), np.random.default_rng(5)
                errors, wins, targets = [], 0, 0
                for n in range(scenes):
                    objects = sim.random_objects(rng)
                    model, data = sim.build(objects)
                    for _ in range(100):
                        mujoco.mj_step(model, data)
                    camera = sim.Camera(model)
                    true_depth = camera.depth(data)
                    target = objects[0]
                    rest = data.body(target["name"]).xpos.copy()
                    u, v = camera.world_to_pixel(data, rest)
                    if not (2 <= u < sim.CAM_W - 2 and 2 <= v < sim.CAM_H - 2) or np.linalg.norm(
                            camera.pixel_to_world(data, u, v, true_depth[int(v), int(u)]) - rest) > 0.035:
                        continue                                   # hidden: not a depth question
                    targets += 1
                    depth = spoil(true_depth, noise_rng)
                    if method == "region":
                        centre = camera.object_top_centre(data, depth, u, v)
                    elif method == "outline v2":
                        centre, _ = grasp_point.outline_v2(camera, data, camera.colour(data), depth, u, v)
                    else:
                        centre, _ = grasp_point.outline(camera, data, camera.colour(data), depth, u, v)
                    if centre is None:
                        continue
                    errors.append(1000 * np.hypot(centre[0] - rest[0], centre[1] - rest[1]))
                    wins += bool(sim.pick(model, data, centre[0], centre[1])
                                 and data.body(target["name"]).xpos[2] - rest[2] > 0.03)
                e = sorted(errors) or [float("nan")]
                line += f"{f'median {e[len(e) // 2]:5.1f} max {e[-1]:6.1f}, {wins:2d}/{targets}':>34}"
            print(line, flush=True)
