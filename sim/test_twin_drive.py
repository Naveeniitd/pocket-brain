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
import re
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
    # inertia="shell": the room is static (no effect on physics), and a clean room's look is a flat floor (no volume)
    mesh = f'<mesh name="room" file="{(room_dir / look).resolve()}" inertia="shell"/>'
    # other things the room brings (e.g. the furniture models of a similar room, tools/world/similar_world.py): copied with
    # their files made absolute, since the robot scene is compiled from a string
    extra_assets = [ln.strip() for ln in room[room.index("<asset>") + 7: room.index("</asset>")].splitlines()
                    if ln.strip() and not any(f'name="{n}"' in ln for n in ("room", "room_tex", "room_mat"))]
    for ln in extra_assets:
        mesh += re.sub(r'file="([^"]+)"', lambda m: f'file="{(room_dir / m.group(1)).resolve()}"', ln)
    if 'name="room_tex"' in room:                                 # coloured room (room-texture.png from room_to_mujoco.py)
        mesh += (f'<texture name="room_tex" type="2d" file="{(room_dir / "room-texture.png").resolve()}"/>'
                 '<material name="room_mat" texture="room_tex" specular="0" shininess="0"/>')
    if cutaway:
        mesh += f'<mesh name="room_cut" file="{(room_dir / cutaway).resolve()}" inertia="shell"/>'
        look_geom = body[body.index('<geom name="room_look"'):].split("/>", 1)[0] + "/>"
        cut_geom = look_geom.replace('name="room_look"', 'name="room_cut"').replace('mesh="room"', 'mesh="room_cut"')
        body = body.replace(look_geom, look_geom.replace('group="1"', 'group="4"') + "\n" + cut_geom.replace('group="1"', 'group="5"'), 1)
        # the furniture models of a similar room are cut the same way (whole in group 4, cut in group 5)
        for ln in extra_assets:
            m = re.match(r'<mesh name="([^"]+)" file="([^"]+)"', ln)
            if not m:
                continue
            name, src = m.group(1), room_dir / m.group(2)
            dst = src.with_name(src.stem + "-cut.obj")
            if not cut_obj(src, dst, CUT_TOP):
                body = re.sub(rf'(<geom name="{name}" [^>]*?)group="1"', r'\1group="4"', body)   # nothing below the cut
                continue
            mesh += ln.replace(f'name="{name}"', f'name="{name}_cut"').replace(f'file="{m.group(2)}"', f'file="{dst.resolve()}"')
            g = re.search(rf'<geom name="{name}" [^>]*?/>', body).group(0)
            cut = g.replace(f'name="{name}"', f'name="{name}_cut"').replace(f'mesh="{name}"', f'mesh="{name}_cut"')
            body = body.replace(g, g.replace('group="1"', 'group="4"') + "\n" + cut.replace('group="1"', 'group="5"'), 1)
        # a clean room's walls, doors and fittings are drawn boxes / cylinders (tools/world/clean_room.py): whole in group 4,
        # and a copy cut at the same height in group 5 that only draws (contype 0)
        for g in re.findall(r'<geom name="[^"]+" type="(?:box|cylinder)" [^>]*?group="1"[^>]*/>', body):
            kind = re.search(r'type="(\w+)"', g).group(1)
            z = float(re.search(r'pos="\S+ \S+ (\S+)"', g).group(1))
            size = [float(x) for x in re.search(r'size="([^"]+)"', g).group(1).split()]
            hz = size[2] if kind == "box" else size[1]
            if z + hz <= CUT_TOP:
                continue
            whole = g.replace('group="1"', 'group="4"')
            if z - hz >= CUT_TOP:
                body = body.replace(g, whole, 1)
                continue
            lo, hi = z - hz, CUT_TOP
            cut = re.sub(r'name="([^"]+)"', r'name="\1_cut"', g, count=1)
            cut = re.sub(r'pos="(\S+) (\S+) \S+"', rf'pos="\1 \2 {(lo + hi) / 2:.4f}"', cut, count=1)
            new_size = size[:2] + [(hi - lo) / 2] if kind == "box" else [size[0], (hi - lo) / 2]
            cut = re.sub(r'size="[^"]+"', 'size="' + " ".join(f"{x:.4f}" for x in new_size) + '"', cut, count=1)
            cut = re.sub(r' contype="0" conaffinity="0"', "", cut).replace('group="1"', 'group="5" contype="0" conaffinity="0"')
            body = body.replace(g, whole + "\n" + cut, 1)
    orig = bot.xml

    def patched(blocks=(), payload=0.0):
        text = orig(blocks, payload)
        if 'type="skybox"' in room:                               # a clean room brings its sky: one skybox per model
            text = re.sub(r'<texture type="skybox"[^>]*/>', "", text, count=1)
            # ... and its own lights (window, tube): a dim headlight, and shadows over each spot's whole cone
            head = '<visual><headlight diffuse="0.45 0.45 0.45" ambient="0.42 0.42 0.42" specular="0.1 0.1 0.1"/>'
            assert head in text, "robot_v3 headlight changed: update test_twin_drive.scene"
            # MuJoCo draws 8 lights in all, headlight included: the room's own headlight setting (off) replaces the robot
            # scene's, and the robot scene's overhead light goes, so the room's 8 lights are the ones drawn
            own = re.search(r'<headlight [^>]*/>', room)
            own = own.group(0) if own else '<headlight diffuse="0.15 0.15 0.15" ambient="0.12 0.12 0.12" specular="0.05 0.05 0.05"/>'
            text = text.replace(head, '<visual>' + own + '<map shadowscale="1"/><quality shadowsize="4096"/>', 1)
            top = '<light pos="0.5 -0.3 1.5" dir="-0.3 0.2 -1" directional="true" diffuse="0.5 0.5 0.5"/>'
            assert top in text, "robot_v3 light changed: update test_twin_drive.scene"
            text = text.replace(top, "", 1)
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


CUT_TOP = 0.45                   # m: looks drawn for a camera from above keep only triangles below this


def cut_obj(src, dst, top=CUT_TOP):
    """dst = the OBJ mesh src without any triangle reaching above `top` (looks only). False if fewer than 4 triangles stay."""
    text = Path(src).read_text().splitlines()
    z = [float(ln.split()[3]) for ln in text if ln.startswith("v ")]
    faces = [ln for ln in text if ln.startswith("f ") and max(z[int(x.split("/")[0]) - 1] for x in ln.split()[1:4]) <= top]
    if len(faces) < 4:
        return False
    keep = [ln for ln in text if ln.startswith(("v ", "vt "))]
    Path(dst).write_text("\n".join(keep + faces) + "\n")
    return True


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
    # the scan's voxel boxes, the furniture boxes of a similar or clean room (obj<n>_box), a clean room's door / window parts
    room_geoms = {g for g in range(model.ngeom) if re.match(r"(room_box|obj\d+_box|open\d+_(frame|leaf|loft))", model.geom(g).name or "")}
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
