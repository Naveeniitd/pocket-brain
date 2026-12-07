"""The robot drives in a room copied from a phone scan (E19 claim D).

    .venv/bin/python sim/test_twin_drive.py build/twin/<scan> [drives, default 20] [--seed 0]
    live:  ROBOT_WATCH=2 .venv/bin/mjpython sim/test_twin_drive.py build/twin/<scan> 3

The room comes from tools/world/room_to_mujoco.py (room.xml: look mesh without collision, floor plane, 5 cm collision
boxes; room-grid.npz: occupied cells and floor cells seen from above). Each drive starts at a random floor cell with at
least 0.20 m to anything occupied, heading random, and drives (true pose, robot_v3.drive_to) to another such cell.
Per drive: reached or not, the deepest the robot's body went into a room box (contact distance), whether it stayed upright on
the floor, whether it ended on floor the scan saw. Pass: no drive goes more than 1 cm into a box, and every drive stays
upright on the floor. Reaching the goal is reported, not required (straight drives may meet furniture).
Writes logs/twin-drive-<time>.json.
"""
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import robot_v3 as bot

bot.set_parts("prototype")
CLEAR = 0.20                     # m to the nearest occupied cell, for starts and goals


def scene(room_dir, blocks=(), look="room.obj", cutaway=None, extra="", **build):
    """The robot (robot_v3) standing in the room copy, with loose things `blocks` (see robot_v3._blocks_xml).
    `look`: the mesh file drawn for the room (collisions always come from room.xml's boxes).
    `cutaway`: a second look mesh; then the full room is drawn in geom group 4 and the cutaway in group 5, so each camera
    can pick one (MjvOption.geomgroup). `extra`: more XML put into the world (e.g. a door sill); `build`: passed to
    robot_v3.build (arm, nod, payload, ...)."""
    room = (room_dir / "room.xml").read_text()
    body = room[room.index("<body name=\"room\">"): room.index("</worldbody>")]
    mesh = f'<mesh name="room" file="{(room_dir / look).resolve()}"/>'
    if 'name="room_tex"' in room:                                 # coloured room (room-texture.png from room_to_mujoco.py)
        mesh += (f'<texture name="room_tex" type="2d" file="{(room_dir / "room-texture.png").resolve()}"/>'
                 '<material name="room_mat" texture="room_tex" specular="0" shininess="0"/>')
    if cutaway:
        mesh += f'<mesh name="room_cut" file="{(room_dir / cutaway).resolve()}"/>'
        look_geom = body[body.index('<geom name="room_look"'):].split("/>", 1)[0] + "/>"
        cut_geom = look_geom.replace('name="room_look"', 'name="room_cut"').replace('mesh="room"', 'mesh="room_cut"')
        body = body.replace(look_geom, look_geom.replace('group="1"', 'group="4"') + "\n" + cut_geom.replace('group="1"', 'group="5"'), 1)
    orig = bot.xml

    def patched(blocks=(), payload=0.0):
        text = orig(blocks, payload)
        text = text.replace("</asset>", mesh + "</asset>", 1)
        # the room brings its own floor plane (room_floor): the robot scene's plane must not collide too, or every wheel and
        # caster gets two contacts at the same spot
        desk = '<geom name="desk" type="plane" size="2 2 0.05" material="desk" contype="1" conaffinity="1"'
        assert desk in text, "robot_v3 floor geom changed: update test_twin_drive.scene"
        if 'name="room_tex"' in room:                             # the scan's own floor is drawn: the plane is not shown either
            text = text.replace(desk, '<geom name="desk" type="plane" size="2 2 0.05" rgba="0 0 0 0" contype="0" conaffinity="0"', 1)
        else:
            text = text.replace(desk, '<geom name="desk" type="plane" size="2 2 0.05" material="desk" contype="0" conaffinity="0"', 1)
        return text.replace("<worldbody>", "<worldbody>\n" + body + extra, 1)
    bot.xml = patched
    try:
        return bot.build(blocks, **build)
    finally:
        bot.xml = orig


def free_cells(grid, clear=CLEAR):
    occ, floor, cell = grid["occupied"], grid["floor"], float(grid["cell"])
    r = int(math.ceil(clear / cell))
    near = np.zeros_like(occ)
    padded = np.pad(occ, r)
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                near |= padded[r + dx: r + dx + occ.shape[0], r + dy: r + dy + occ.shape[1]]
    ok = floor & ~near
    return np.argwhere(ok)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    room_dir = Path(args[0])
    drives = int(args[1]) if len(args) > 1 else 20
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
    if "--seed" in sys.argv:
        args = [a for a in args if a != sys.argv[sys.argv.index("--seed") + 1]]
    grid = np.load(room_dir / "room-grid.npz")
    origin, cell = grid["origin"], float(grid["cell"])
    cells = free_cells(grid)
    if len(cells) < 2:
        raise SystemExit("no free floor cells with 0.20 m clearance")
    model, data = scene(room_dir)
    base_q, base_ctrl = data.qpos.copy(), data.ctrl.copy()
    room_geoms = {g for g in range(model.ngeom) if (model.geom(g).name or "").startswith("room_box")}
    robot_bodies = set(range(model.body("base").id, model.nbody))
    rng = np.random.default_rng(seed)
    centre = lambda c: origin + (np.asarray(c) + 0.5) * cell

    runs = []
    for n in range(drives):
        a, b = cells[rng.integers(len(cells))], cells[rng.integers(len(cells))]
        sx, sy = centre(a)
        gx, gy = centre(b)
        h = rng.uniform(-math.pi, math.pi)
        data.qpos[:], data.qvel[:], data.ctrl[:] = base_q, 0, base_ctrl
        q = data.joint("base").qpos
        q[0], q[1], q[3:7] = sx, sy, (math.cos(h / 2), 0, 0, math.sin(h / 2))
        mujoco.mj_forward(model, data)
        bot.step(model, data, 0.3)
        z0 = data.body("base").xpos[2]
        deepest, upright = 0.0, True

        def hook(m, d):
            nonlocal deepest, upright
            for i in range(d.ncon):
                c = d.contact[i]
                if (c.geom1 in room_geoms and m.geom_bodyid[c.geom2] in robot_bodies) or \
                   (c.geom2 in room_geoms and m.geom_bodyid[c.geom1] in robot_bodies):
                    deepest = max(deepest, -c.dist)
            if abs(d.body("base").xpos[2] - z0) > 0.02 or bot.base_tilt_deg(d) > 12:
                upright = False
        bot.STEP_HOOK = hook
        bot.say(f"drive {n + 1}/{drives}")
        reached = bot.drive_to(model, data, gx, gy, speed=0.15, stop_within=0.03, timeout=25.0)
        bot.STEP_HOOK = None
        ex, ey, _ = bot.base_pose(data)
        ec = np.floor((np.array([ex, ey]) - origin) / cell).astype(int)
        on_floor = bool((ec >= 0).all() and (ec < grid["floor"].shape).all() and grid["floor"][ec[0], ec[1]])
        runs.append({"start": [round(sx, 3), round(sy, 3)], "goal": [round(gx, 3), round(gy, 3)],
                     "straight_m": round(math.hypot(gx - sx, gy - sy), 3), "reached": bool(reached),
                     "end_to_goal_m": round(math.hypot(gx - ex, gy - ey), 3), "deepest_into_box_mm": round(deepest * 1000, 2),
                     "upright_on_floor": upright, "ended_on_seen_floor": on_floor})
        print(json.dumps(runs[-1]))

    worst = max(r["deepest_into_box_mm"] for r in runs)
    summary = {"room": str(room_dir), "drives": drives, "seed": seed, "free_cells": int(len(cells)), "clearance_m": CLEAR,
               "reached": sum(r["reached"] for r in runs), "deepest_into_box_mm": worst,
               "drives_over_10mm": sum(r["deepest_into_box_mm"] > 10 for r in runs),
               "not_upright": sum(not r["upright_on_floor"] for r in runs),
               "ended_off_seen_floor": sum(not r["ended_on_seen_floor"] for r in runs)}
    summary["pass"] = summary["drives_over_10mm"] == 0 and summary["not_upright"] == 0
    out = Path("logs") / time.strftime("twin-drive-%Y%m%d-%H%M%S.json")
    out.write_text(json.dumps({"summary": summary, "runs": runs}, indent=1))
    print(json.dumps(summary))
    print("log:", out)


if __name__ == "__main__":
    main()
