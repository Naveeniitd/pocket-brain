"""Checks tools/world/room_to_mujoco.py on a SYNTHETIC room (no phone scan): a 3.0 x 2.5 m room, walls 2.4 m, a table
0.80 x 0.60 m with its top at 0.75 m, written in the phone's ARKit frame (y up, floor at y = -1.30) the way WorldSense.swift
writes a scan. Balls are dropped in MuJoCo: one must come to rest on the table top, one on the floor, and one thrown at a
wall must stay inside the room.  Run: .venv/bin/python tools/world/test_room_to_mujoco.py"""
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import room_to_mujoco as rtm

FLOOR_Y = -1.30
VOXEL = 0.05


def box_faces(lo, hi, cls, verts, faces, classes, skip_bottom=False):
    """Twelve triangles of an axis-aligned box in ARKit coordinates; every face gets class `cls`."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    corners = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    base = len(verts)
    verts += corners
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (1, 5, 7, 3)] + ([] if skip_bottom else [(0, 2, 6, 4)])
    for a, b, c, d in quads:
        faces += [(base + a, base + b, base + c), (base + a, base + c, base + d)]
        classes += [cls, cls]


def write_room(folder):
    v, f, c = [], [], []
    w, d, h, t = 3.0, 2.5, 2.4, 0.05                       # room width (x), depth (z), height, wall thickness
    for i in range(12):                                     # floor as a grid of flat tiles, as a scan gives it
        for j in range(10):
            x0, z0 = -w / 2 + i * w / 12, -d / 2 + j * d / 10
            k = len(v)
            v += [(x0, FLOOR_Y, z0), (x0 + w / 12, FLOOR_Y, z0), (x0 + w / 12, FLOOR_Y, z0 + d / 10), (x0, FLOOR_Y, z0 + d / 10)]
            f += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
            c += [2, 2]
    box_faces((-w / 2, FLOOR_Y + h, -d / 2), (w / 2, FLOOR_Y + h + 0.02, d / 2), 3, v, f, c)          # ceiling
    for lo, hi in [((-w / 2 - t, FLOOR_Y, -d / 2), (-w / 2, FLOOR_Y + h, d / 2)),
                   ((w / 2, FLOOR_Y, -d / 2), (w / 2 + t, FLOOR_Y + h, d / 2)),
                   ((-w / 2, FLOOR_Y, -d / 2 - t), (w / 2, FLOOR_Y + h, -d / 2)),
                   ((-w / 2, FLOOR_Y, d / 2), (w / 2, FLOOR_Y + h, d / 2 + t))]:
        box_faces(lo, hi, 1, v, f, c)
    # table at ARKit x 0.6..1.4, z -0.9..-0.3 (MuJoCo y = -z: 0.3..0.9), top 0.75 m above the floor
    box_faces((0.6, FLOOR_Y + 0.72, -0.9), (1.4, FLOOR_Y + 0.75, -0.3), 4, v, f, c)
    for x in (0.62, 1.36):
        for z in (-0.88, -0.34):
            box_faces((x, FLOOR_Y, z), (x + 0.02, FLOOR_Y + 0.72, z + 0.02), 4, v, f, c)
    folder.mkdir(parents=True, exist_ok=True)
    np.array(v, dtype=np.float32).tofile(folder / "mesh-vertices.bin")
    np.array(f, dtype=np.uint32).tofile(folder / "mesh-faces.bin")
    np.array(c, dtype=np.uint8).tofile(folder / "mesh-face-classes.bin")


def run_ball(room_dir, start, velocity, seconds=3.0):
    xml = f"""<mujoco><compiler meshdir="{room_dir}"/><option timestep="0.002"/>
      <include file="{room_dir}/room.xml"/>
      <worldbody><body name="ball" pos="{start[0]} {start[1]} {start[2]}"><freejoint/>
        <geom type="sphere" size="0.03" mass="0.05" friction="0.6 0.01 0.001"/></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qvel[:3] = velocity
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return d.qpos[:3].copy(), float(np.linalg.norm(d.qvel[:3]))


def main():
    fails = []
    with tempfile.TemporaryDirectory() as tmp:
        scan, out = Path(tmp) / "scan", Path(tmp) / "twin"
        write_room(scan)
        info = rtm.convert(scan, out, VOXEL)
        print(info)
        if info["floor_found_by"] != "floor class" or abs(info["floor_arkit_y_m"] - FLOOR_Y) > 0.03:
            fails.append(f"floor found at {info['floor_arkit_y_m']}, built at {FLOOR_Y}")
        if not (2.9 <= info["size_m"][0] <= 3.25 and 2.4 <= info["size_m"][1] <= 2.75):
            fails.append(f"room size {info['size_m']} m, built 3.0 x 2.5 (+ walls)")
        # 1. dropped over the table centre (MuJoCo x 1.0, y 0.6): rests on the top, 0.75 m plus at most one voxel
        p, speed = run_ball(out, (1.0, 0.6, 1.2), (0, 0, 0))
        top = p[2] - 0.03
        print(f"table drop: rests at z {p[2]:.3f} (top of ball's support {top:.3f}), speed {speed:.4f}")
        if not (0.74 <= top <= 0.75 + VOXEL + 0.005) or speed > 0.01:
            fails.append(f"table drop: support at {top:.3f} m, speed {speed:.3f}")
        # 2. dropped on open floor (MuJoCo x -0.8, y -0.5): rests on the floor
        p, speed = run_ball(out, (-0.8, -0.5, 0.5), (0, 0, 0))
        print(f"floor drop: rests at z {p[2]:.3f}, speed {speed:.4f}")
        if abs(p[2] - 0.03) > 0.005:
            fails.append(f"floor drop: rests at {p[2]:.3f} m")
        # 3. thrown at the -x wall at 3 m/s: stays inside the room
        p, speed = run_ball(out, (-0.5, 0.0, 0.1), (-3.0, 0, 0))
        print(f"wall throw: ends at x {p[0]:.3f} (wall inner face at -1.5)")
        if p[0] < -1.5 - 0.005 or abs(p[1]) > 1.3:
            fails.append(f"wall throw: ball at {p.round(3).tolist()}, outside the room")
    print("PASS" if not fails else "FAIL: " + "; ".join(fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
