#!/usr/bin/env python3
"""A figure of a room copied from one phone scan: the coloured mesh, the collision boxes the physics uses, and the robot in it.

    .venv/bin/python sim/show_room_figure.py build/twin/<scan> [out, default docs/room-copy.jpg]

The room comes from tools/world/depth_to_mesh.py (mesh fused from the scan's LiDAR depth frames, coloured from its photos)
and tools/world/room_to_mujoco.py (room.obj for looks, boxes on a grid for collisions). The robot is sim/robot_v3.py, standing
on the most open floor spot (the same spot sim/show_twin_tasks.py uses). Three renders from MuJoCo:
  1. the coloured mesh, seen from above at an angle
  2. the same view with only the collision boxes and the robot: what the physics touches
  3. a close view of the robot in the room, inside the full mesh
The overview is drawn from the mesh cut at 1.1 m (room-figure-cut.obj next to the room), so the walls do not hide the floor.
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robot_v3 as bot  # noqa: E402
import show_twin_tasks as tasks  # noqa: E402
import test_twin_drive as twin  # noqa: E402

W, H = 960, 720
CUT = 1.10                                     # overview: mesh cut at this height (m) so the camera sees in


def cut_mesh(room_dir, top):
    """room-figure-cut.obj: the room mesh without triangles reaching above `top` m (looks only; collisions unchanged)."""
    src, out = room_dir / "room.obj", room_dir / "room-figure-cut.obj"
    lines = src.read_text().splitlines()
    zs = [float(l.split()[3]) for l in lines if l.startswith("v ")]
    keep = [l for l in lines if l.startswith(("v ", "vt "))]
    faces = [l for l in lines if l.startswith("f ") and max(zs[int(x.split("/")[0]) - 1] for x in l.split()[1:4]) <= top]
    out.write_text("\n".join(keep + faces) + "\n")
    return out.name


def main():
    room_dir = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "docs" / "room-copy.jpg"
    from PIL import Image, ImageDraw, ImageFont
    grid = np.load(room_dir / "room-grid.npz")
    info = json.loads((room_dir / "room.json").read_text())
    (cx, cy), _ = tasks.open_spot(grid)
    model, data = twin.scene(room_dir, (), cutaway=cut_mesh(room_dir, CUT))
    q = data.joint("base").qpos
    q[0], q[1], q[3:7] = cx - 0.05, cy - 0.05, (math.cos(-0.4), 0, 0, math.sin(-0.4))
    mujoco.mj_forward(model, data)
    bot.step(model, data, 0.5)

    boxes = [g for g in range(model.ngeom) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("room_box")]
    for g in boxes:                                            # opaque, lighter with height, so the shapes read
        z = float(model.geom_pos[g][2])
        k = min(1.0, z / 1.2)
        model.geom_rgba[g] = (0.78 - 0.25 * k, 0.42 + 0.25 * k, 0.32 + 0.45 * k, 1.0)
        model.geom_group[g] = 3
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    model.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
    model.vis.headlight.diffuse[:] = (0.55, 0.55, 0.55)
    r = mujoco.Renderer(model, H, W)

    occ = grid["occupied"]
    cell = float(grid["cell"])
    centre = grid["origin"] + np.array(occ.shape) * cell / 2
    views = []
    for groups, look, dist, elev, az in (([1, 1, 1, 0, 0, 1], (*centre, 0.3), 6.2, -58, 120),
                                         ([1, 1, 1, 1, 0, 0], (*centre, 0.3), 6.2, -58, 120),
                                         ([1, 1, 1, 0, 1, 0], (cx, cy, 0.12), 0.95, -30, -95)):
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = groups
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = look
        cam.distance, cam.elevation, cam.azimuth = dist, elev, az
        r.update_scene(data, cam, opt)
        views.append(Image.fromarray(r.render()))

    titles = (f"Mesh fused from the scan's LiDAR depth frames,\ncoloured from its photos (cut at {CUT:.1f} m to see in)",
              f"What the physics touches: {info['boxes']:,} boxes\non a {info['voxel_m'] * 100:.0f} cm grid",
              "The simulated robot on the most open floor spot\nof the copy")
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30)
    small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    gap, top = 24, 104
    sheet = Image.new("RGB", (3 * W + 4 * gap, H + top + 70), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, (pic, title) in enumerate(zip(views, titles)):
        x = gap + i * (W + gap)
        sheet.paste(pic, (x, top))
        draw.multiline_text((x, 16), title, font=font, fill=(22, 32, 43), spacing=6)
    w, d = info["size_m"]
    draw.text((gap, top + H + 20), f"One indoor room, {w:.2f} x {d:.2f} m, scanned in one walk with an iPhone 16 Pro. "
              "Rendered by MuJoCo.", font=small, fill=(90, 104, 119))
    sheet.save(out, quality=88)
    print(json.dumps({"out": str(out), "boxes": info["boxes"], "voxel_m": info["voxel_m"], "size_m": info["size_m"],
                      "triangles": info["triangles"], "robot_at": [round(cx, 3), round(cy, 3)]}))


if __name__ == "__main__":
    main()
