#!/usr/bin/env python3
"""What changes when the phone stands upright on the desk and looks along it
(the planned mounting) instead of looking down from above?

  .venv/bin/python sim/test_side_view.py [scenes]      default 20

For each camera placement, over random scenes of 3 blocks inside the arm's reach:
  in picture   blocks whose centre falls inside the picture
  visible      of those, blocks not hidden behind the arm or another block
  then, for one target block per scene (when visible), pointing at the middle
  of what the camera sees of it (true pixel, no vision model, perfect depth):
  position error and picks for the two grasp-position methods of test_depth.py.
Saves one example picture per placement in build/sim/side-<name>.png.
"""
import os
import random
import sys

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desk_sim as sim
import test_depth

PHONE = dict(width=960, height=1280, fovy=69.0)     # upright phone: tall picture
EYE = np.array([-0.10, 0.10, 0.18])                 # behind the arm base, 18 cm above the desk
AHEAD = np.array([0.22, 0.0])                       # middle of the arm's working area


def tilted(degrees, eye=EYE):
    reach = np.hypot(*(AHEAD - eye[:2]))
    return dict(pos=eye, look_at=[AHEAD[0], AHEAD[1], eye[2] - reach * np.tan(np.radians(degrees))], **PHONE)


VIEWS = [("from above (old)", dict(pos=[-0.04, 0.12, 0.40], look_at=[0.22, 0.02, 0.0],
                                   width=1280, height=960, fovy=55.0)),
         ("upright, level", tilted(0)), ("upright, 20 deg down", tilted(20)),
         ("upright, 35 deg down", tilted(35)),
         ("level, 15 cm further back", tilted(0, EYE + [-0.15, 0, 0])),
         ("level, right of the arm", tilted(0, EYE * [1, -1, 1]))]

if __name__ == "__main__":
    scenes = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    print(f"{'camera':28} {'in picture':>10} {'visible':>8} {'targets':>8}   "
          f"{'region: error mm, picks':>26}   {'colour: error mm, picks':>26}")
    for name, view in VIEWS:
        sim.set_camera(**view)
        counts = {"in": 0, "visible": 0, "all": 0}
        result = {}
        for method in ("region", "colour"):
            rng = random.Random(1)
            errors, wins, targets = [], 0, 0
            for n in range(scenes):
                objects = sim.random_objects(rng)
                model, data = sim.build(objects)
                for _ in range(100):
                    mujoco.mj_step(model, data)
                camera = sim.Camera(model)
                depth = camera.depth(data)
                if n == 0 and method == "region":
                    Image.fromarray(camera.colour(data)).save(
                        os.path.join(sim.BUILD, "side-" + name.replace(" ", "-").replace(",", "") + ".png"))
                seen = {}
                for o in objects:
                    centre = data.body(o["name"]).xpos.copy()
                    u, v = camera.world_to_pixel(data, centre)
                    inside = 2 <= u < sim.CAM_W - 2 and 2 <= v < sim.CAM_H - 2
                    visible = False
                    if inside:
                        hit = camera.pixel_to_world(data, u, v, depth[int(v), int(u)])
                        visible = np.linalg.norm(hit - centre) < 0.035    # the block itself, not something in front
                    seen[o["name"]] = (u, v, visible)
                    if method == "region":
                        counts["all"] += 1
                        counts["in"] += inside
                        counts["visible"] += visible
                target = objects[0]
                u, v, visible = seen[target["name"]]
                if not visible:
                    continue
                targets += 1
                rest = data.body(target["name"]).xpos.copy()
                if method == "region":
                    centre = camera.object_top_centre(data, depth, u, v)
                else:
                    centre, _ = test_depth.colour_method(camera, data, camera.colour(data), depth, u, v)
                if centre is None:
                    continue
                errors.append(1000 * np.hypot(centre[0] - rest[0], centre[1] - rest[1]))
                wins += bool(sim.pick(model, data, centre[0], centre[1])
                             and data.body(target["name"]).xpos[2] - rest[2] > 0.03)
            e = sorted(errors) or [float("nan")]
            result[method] = f"median {e[len(e) // 2]:5.1f} max {e[-1]:5.1f}, {wins:2d}/{targets}"
        print(f"{name:28} {counts['in']:>7}/{counts['all']} {counts['visible']:>5}/{counts['all']} "
              f"{targets:>5}/{scenes}   {result['region']:>26}   {result['colour']:>26}", flush=True)
