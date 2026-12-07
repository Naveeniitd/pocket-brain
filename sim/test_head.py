#!/usr/bin/env python3
"""The rotate-and-tilt phone head in the simulator: does it aim, what can it
see, and can the arm pick what it looks at?

  .venv/bin/python sim/test_head.py [scenes]      default 20

For each place the mast could stand, over random scenes of 3 blocks:
  aim error    after turning to look at a block, how far the block's middle
               is from the middle of the picture (pixels; picture 960x1280)
  visible      blocks the phone can see once it is aimed at them (not hidden
               behind the arm or another block)
  picks        one target per scene: aim at it, take the middle of the block
               as the pointed pixel (no vision model), outline method v1,
               arm picks. Perfect depth.
  torque       largest motor effort of the two head servos during the moves
               (the servo model allows 2.94 N.m)
"""
import os
import random
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desk_sim as sim
import grasp_point

MASTS = [("left of the arm, behind", (-0.10, 0.10)), ("right of the arm, behind", (-0.10, -0.10)),
         ("straight behind the arm", (-0.14, 0.0)), ("left of the arm, level with it", (0.0, 0.16)),
         ("left, further out", (-0.06, 0.20))]

if __name__ == "__main__":
    scenes = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    print(f"{'mast position':32} {'aim error px':>14} {'visible':>8} {'picks':>7} {'pick error mm':>14} {'torque N.m':>11}")
    for name, pos in MASTS:
        sim.set_head(pos=pos)
        rng = random.Random(1)
        aim, visible, total, wins, targets, errors, torque = [], 0, 0, 0, 0, [], 0.0

        def watch(model, data):
            global torque
            torque = max(torque, float(np.abs(data.actuator_force[6:8]).max()))

        for n in range(scenes):
            objects = sim.random_objects(rng)
            model, data = sim.build(objects)
            for _ in range(100):
                mujoco.mj_step(model, data)
            camera = sim.Camera(model)
            sim.STEP_HOOK = watch
            for o in objects:
                centre = data.body(o["name"]).xpos.copy()
                sim.aim_head(model, data, *sim.head_angles_for(model, data, centre))
                u, v = camera.world_to_pixel(data, centre)
                aim.append(np.hypot(u - sim.CAM_W / 2, v - sim.CAM_H / 2))
                depth = camera.depth(data)
                seen = (0 <= u < sim.CAM_W and 0 <= v < sim.CAM_H and np.linalg.norm(
                    camera.pixel_to_world(data, u, v, depth[int(v), int(u)]) - centre) < 0.035)
                total += 1
                visible += bool(seen)
            sim.STEP_HOOK = None
            target = objects[0]
            rest = data.body(target["name"]).xpos.copy()
            sim.aim_head(model, data, *sim.head_angles_for(model, data, rest))
            u, v = camera.world_to_pixel(data, rest)
            depth = camera.depth(data)
            if np.linalg.norm(camera.pixel_to_world(data, u, v, depth[int(v), int(u)]) - rest) > 0.035:
                continue
            targets += 1
            centre, _ = grasp_point.outline(camera, data, camera.colour(data), depth, u, v)
            if centre is None:
                continue
            errors.append(1000 * np.hypot(centre[0] - rest[0], centre[1] - rest[1]))
            wins += bool(sim.pick(model, data, centre[0], centre[1])
                         and data.body(target["name"]).xpos[2] - rest[2] > 0.03)
        e = sorted(errors) or [float("nan")]
        print(f"{name:32} {f'median {np.median(aim):.0f} max {max(aim):.0f}':>14} {visible:>5}/{total} "
              f"{wins:>4}/{targets} {f'median {e[len(e) // 2]:.1f} max {e[-1]:.1f}':>14} {torque:>11.2f}", flush=True)
