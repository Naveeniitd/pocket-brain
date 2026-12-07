#!/usr/bin/env python3
"""Stage S5a, "oracle" pick: the arm is told the object's true position.
Tests the arm maths and the grasp alone, with no camera and no model.

  .venv/bin/python sim/test_pick.py [runs]      default 20

Each run: 3 blocks at random places, pick one. Success = the block is held at
least 3 cm above where it rested, one second after the lift.
"""
import os
import random
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desk_sim as sim

runs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
rng = random.Random(1)
wins = 0
for n in range(runs):
    objects = sim.random_objects(rng)
    model, data = sim.build(objects)
    for _ in range(100):
        mujoco.mj_step(model, data)
    target = objects[0]
    rest = data.body(target["name"]).xpos.copy()
    reachable = sim.pick(model, data, rest[0], rest[1])
    lifted = data.body(target["name"]).xpos[2] - rest[2]
    ok = reachable and lifted > 0.03
    wins += ok
    print(f"run {n:2d} {target['name']:16} at x={rest[0]:.3f} y={rest[1]:+.3f}  "
          f"{'unreachable' if not reachable else f'lifted {lifted * 1000:5.1f} mm'}  {'OK' if ok else 'FAIL'}")
print(f"\noracle pick success: {wins}/{runs}")
