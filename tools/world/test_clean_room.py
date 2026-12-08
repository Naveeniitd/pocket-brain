"""Clean room (tools/world/clean_room.py) and its sound (sim/voice_room.py) on a synthetic L-shaped room: no scan, no download.

    .venv/bin/python tools/world/test_clean_room.py        (exit 1 on a failure; needs mujoco, numpy, pillow, scipy,
                                                            pyroomacoustics)
Checks, each able to fail:
  walls      boundary() of three grid cells gives the 6 walls of the L, a closed loop, each inward normal pointing at the floor
  holes      wall_pieces() minus a window hole covers exactly the wall area minus the hole
  build      room.xml compiles in MuJoCo; every wall slab collides; the floor grid has a wall band: every cell next to the
             floor and outside it is occupied (a robot start must never sit against a wall)
  lights     every spot light casts shadows (in MuJoCo 4.1 a spot without shadows blacks out what is outside its cone); the sun
             (directional) sits outside the room above it (its shadow camera is at its pos); nothing stands outside the window
  light      clean_room.light(): daylight gets in through the window, and a panel over the window leaves <= 0.2 of it (fails
             with MuJoCo's default shadowscale 0.6: a spot's shadow map then covers 0.6 of its cone and the rim lights through walls)
  sound      the FOA axes (anechoic: +x, +y, +z and two oblique sources within 2 deg); the room as pyroomacoustics walls: every
             normal points away from the air; with direct sound only (order 0) the heard direction in the L room is within
             2 deg of the true one (room axes = FOA axes)
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "sim"))
import clean_room as cr  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("pass  " if ok else "FAIL  ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def synthetic_room(out):
    us, ws = [0.0, 1.5, 3.0], [0.0, 2.0, 3.5]
    rects = [[0.0, 1.5, 0.0, 2.0], [1.5, 3.0, 0.0, 2.0], [0.0, 1.5, 2.0, 3.5]]
    walls = cr.boundary(us, ws, rects)
    wi = next(i for i, w in enumerate(walls) if w["inward"] == [0.0, 1.0])
    a = np.array(walls[wi]["p0"], float)
    along = [1.0 - a[0], 2.0 - a[0]] if walls[wi]["p1"][0] > a[0] else [a[0] - 2.0, a[0] - 1.0]
    M = {"scan": "synthetic", "yaw_deg": 0.0, "height_m": 2.6, "rects": rects, "walls": walls,
         "openings": [{"class": "window", "wall": wi, "centre": [1.5, 0.0], "along_m": along, "z_m": [0.9, 1.9]}],
         "lights": {"tube": [{"room_uw": [0.03, 1.0], "height_m": 2.3}, {"room_uw": [0.03, 2.2], "height_m": 2.3}]}}
    # exposure 1: the light check reads grey levels at full light (the builder's default 0.5 only sets how a film looks)
    J = {"openings": [{"kind": "window", "near": [1.5, 0.0]}], "curtains": [], "furniture": [], "picks": {}, "exposure": 1.0}
    (out / "measured.json").write_text(json.dumps(M))
    (out / "judged.json").write_text(json.dumps(J))
    return us, ws, rects, walls


def main():
    import mujoco
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        us, ws, rects, walls = synthetic_room(out)

        # walls: 6, closed, normals inward
        ends = [tuple(w["p0"]) for w in walls] + [tuple(w["p1"]) for w in walls]
        closed = all(ends.count(p) == 2 for p in set(ends))

        def on_floor(p):
            return any(r[0] <= p[0] <= r[1] and r[2] <= p[1] <= r[3] for r in rects)
        inward_ok = all(on_floor((np.add(w["p0"], w["p1"]) / 2) + 0.05 * np.array(w["inward"])) for w in walls)
        check("walls", len(walls) == 6 and closed and inward_ok, f"{len(walls)} walls, closed {closed}, inward {inward_ok}")

        # holes: pieces + hole = the whole wall
        wl = walls[0]
        L = float(np.linalg.norm(np.subtract(wl["p1"], wl["p0"])))
        pieces = cr.wall_pieces(wl, 2.6, [(0.8, 1.6, 0.9, 1.9)])
        area = sum((t1 - t0) * (z1 - z0) for t0, t1, z0, z1 in pieces)
        want = (L + 2 * cr.WALL_T) * 2.6 - 0.8 * 1.0
        check("holes", abs(area - want) < 1e-6, f"{area:.4f} vs {want:.4f} m2")

        # build
        cr.build(out)
        model = mujoco.MjModel.from_xml_path(str(out / "room.xml"))
        wall_geoms = [g for g in range(model.ngeom) if (model.geom(g).name or "").startswith("room_box_wall")]
        collide = all(model.geom_contype[g] and model.geom_conaffinity[g] for g in wall_geoms)
        grid = np.load(out / "room-grid.npz")
        floor, occ = grid["floor"], grid["occupied"]
        band = ndimage.binary_dilation(floor) & ~floor
        check("build", len(wall_geoms) >= 6 and collide and band.any() and bool(np.all(occ[band])),
              f"{len(wall_geoms)} wall slabs, collide {collide}, wall band {int(occ[band].sum())}/{int(band.sum())} occupied")

        # lights
        spots = [i for i in range(model.nlight) if model.light_type[i] == mujoco.mjtLightType.mjLIGHT_SPOT]
        suns = [i for i in range(model.nlight) if model.light_type[i] == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
                and (model.light(i).name or "").startswith("sun")]
        shadows = all(model.light_castshadow[i] for i in spots)
        sun_out = bool(suns) and all(model.light_pos[i][2] > 2.6 and not on_floor(model.light_pos[i][:2]) for i in suns)
        outside = [model.geom(g).name for g in range(model.ngeom)
                   if model.geom_pos[g][1] < -cr.WALL_T - 0.05 and model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
        check("lights", bool(spots) and shadows and sun_out and not outside,
              f"{len(spots)} spots all cast shadows {shadows}, sun outside above {sun_out}, geoms outside the window {outside}")
        # MuJoCo draws 8 lights in all, headlight included: the room keeps to 8 with the headlight off, so the last light
        # (fill, whose ambient reaches every pixel) still changes the picture with every light on. Also through the robot scene
        mujoco.mj_forward(model, data := mujoco.MjData(model))
        ren = mujoco.Renderer(model, 120, 160)
        cam = mujoco.MjvCamera(); cam.lookat[:] = (1.5, 1.5, 1.0); cam.distance = 2.5; cam.azimuth = 225; cam.elevation = -30
        ren.update_scene(data, cam); base = ren.render().astype(float)
        last = model.nlight - 1
        model.light_active[last] = 0
        ren.update_scene(data, cam); change = float(np.abs(ren.render().astype(float) - base).mean())
        model.light_active[last] = 1
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim"))
        import test_twin_drive as twin
        rm_, _ = twin.scene(out, [])
        robot_lights = rm_.nlight + (1 if rm_.vis.headlight.active else 0)
        check("light count", model.nlight <= 8 and not model.vis.headlight.active and change > 1 and robot_lights <= 8,
              f"{model.nlight} room lights, headlight {model.vis.headlight.active}, last light ({model.light(last).name}) changes "
              f"the picture by {change:.1f}, with the robot {robot_lights} lights")

        # light: daylight in, covered window keeps <= 0.2 of it
        cr.light(out)
        L3 = json.loads((out / "light.json").read_text())
        open_g = L3["regions"]["window_floor"]["mean_grey"]
        ratio = L3["claim3"]["covered_over_open_window"]
        check("light", open_g > 5 and ratio <= 0.2, f"window floor {open_g}, covered / open {ratio}")

        # sound
        import pyroomacoustics as pra
        import voice_dir as vd
        import voice_room as vr
        check("sound axes", vr.axes())
        pw, H, used = vr.clean_walls(out)
        air = np.array([0.75, 1.0, 1.3])
        normals_ok = all(np.dot(w.normal, w.corners.mean(axis=1) - air) > 0 for w in pw if w.name.startswith(("wall", "floor", "ceiling")))
        room = pra.Room(pw, fs=vr.FS, max_order=0)
        mic, src = np.array([0.6, 0.7, 0.35]), np.array([2.4, 1.6, 1.55])
        foa, _ = vr.hear(room, src, mic, vd.speechlike(vr.FS, 1.5, seed=5), 0)
        r = vd.direction(foa, vr.FS)
        true_az = math.degrees(math.atan2(src[1] - mic[1], src[0] - mic[0]))
        err = vr.az_err(r["az"], true_az) if r else 180.0
        check("sound room", normals_ok and err <= 2.0, f"normals out {normals_ok}, direct-sound azimuth error {err:.2f} deg")
    print(f"{len(FAILS)} failed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
