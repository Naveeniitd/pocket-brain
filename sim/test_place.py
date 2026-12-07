#!/usr/bin/env python3
"""Oracle pick-then-place: the arm is given true positions (no camera, no
model). Tests carrying and putting down.

  .venv/bin/python sim/test_place.py [runs]      default 20

Each run: 2 blocks and a pad. Pick one block, swing aside, put it on the pad.
Success = the block rests on the desk with its centre over the pad.
"""
import os
import random
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desk_sim as sim


def on_pad(data, block, pad):
    p = data.body(block["name"]).xpos
    return bool(abs(p[0] - pad["pos"][0]) < pad["half"] and abs(p[1] - pad["pos"][1]) < pad["half"]
                and p[2] < 0.04)


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    rng = random.Random(3)
    wins = 0
    for n in range(runs):
        items = sim.random_task(rng)
        pad, block = items[0], items[1]
        model, data = sim.build(items)
        for _ in range(100):
            mujoco.mj_step(model, data)
        rest = data.body(block["name"]).xpos.copy()
        note = "pick unreachable"
        if sim.pick(model, data, rest[0], rest[1]):
            sim.carry_to_look_pose(model, data)
            held = data.body(block["name"]).xpos[2] > 0.04
            note = "dropped while carrying"
            if held:
                note = "place unreachable"
                if sim.place(model, data, pad["pos"][0], pad["pos"][1]):
                    note = "on pad" if on_pad(data, block, pad) else "not on pad"
        wins += note == "on pad"
        p = data.body(block["name"]).xpos
        print(f"run {n:2d} {block['name']:16} -> {pad['name']:11} {note:22} "
              f"block ends {1000 * np.hypot(p[0] - pad['pos'][0], p[1] - pad['pos'][1]):5.1f} mm from pad centre, "
              f"{'upright' if data.body(block['name']).xmat[8] > 0.95 else 'fallen over'}")
    print(f"\noracle pick-and-place success: {wins}/{runs}")
