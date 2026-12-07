#!/usr/bin/env python3
"""Stage S4: can the simulated arm put its gripper at a 3D point, pointing down?

  .venv/bin/python sim/test_reach.py

Tries a grid of points over the desk at three heights. For each: solve the
joint angles, drive the motors there, measure the distance between where the
gripper is and where it was asked to go (mm).
"""
import statistics
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desk_sim as sim

model, data = sim.build([])
rows = []
for z in (0.02, 0.06, 0.12):
    for x in np.arange(0.10, 0.381, 0.04):
        for y in np.arange(-0.20, 0.201, 0.05):
            target = np.array([x, y, z])
            q, solve_error = sim.solve_ik(model, target)
            if solve_error > 0.002:
                rows.append((x, y, z, None))
                continue
            sim.set_arm(model, data, sim.LOOK_POSE, sim.GRIP_OPEN)
            sim.move(model, data, q, sim.GRIP_OPEN, seconds=1.0, settle=0.5)
            rows.append((x, y, z, 1000 * np.linalg.norm(sim.gripper_position(model, data) - target)))
reached = [r for r in rows if r[3] is not None]
errors = [r[3] for r in reached]
print(f"points tried {len(rows)}, solvable {len(reached)}")
print(f"error after driving the motors: median {statistics.median(errors):.1f} mm, "
      f"90th percentile {np.percentile(errors, 90):.1f} mm, max {max(errors):.1f} mm")
for z in (0.02, 0.06, 0.12):
    print(f"\nheight {z * 100:.0f} cm   rows: x (forward), columns: y from -0.20 to 0.20   (mm, -- = unreachable)")
    for x in np.arange(0.10, 0.381, 0.04):
        cells = [r[3] for r in rows if abs(r[2] - z) < 1e-6 and abs(r[0] - x) < 1e-6]
        print(f"x={x:.2f}  " + " ".join("  --" if c is None else f"{c:4.1f}" for c in cells))
