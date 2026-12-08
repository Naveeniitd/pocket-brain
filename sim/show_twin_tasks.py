"""The robot does small jobs in a room copied from a phone scan: pick and place, pick and drop, push.

    .venv/bin/python sim/show_twin_tasks.py build/twin/<scan>                 run, print what happened
    ROBOT_WATCH=1 .venv/bin/mjpython sim/show_twin_tasks.py build/twin/<scan>  the same in a live window (1 = real speed)
    .venv/bin/python sim/show_twin_tasks.py build/twin/<scan> film            video -> build/twin/<scan>/robot-tasks.mp4
        three views: outside the robot (room drawn cut away above 45 cm), the phone's main camera and its front camera

The room comes from tools/world/room_to_mujoco.py. Small things (sim/objects.py) are put on the open floor where the room
copy has the most space around it. Positions are TRUE simulator values (no camera or vision model in this show), the arm
and gripper are the simulated prototype's. Jobs, in order:
  1. pick the eraser, carry it, put it down 0.40 m away     -> reports where it ended, from the spot
  2. pick the glue stick, carry it, open the gripper (drop)  -> reports where it fell, and if it still stands
  3. push a toy block (50 x 50 x 40 mm) 0.30 m with the front of the body -> reports how far it moved, direction error
     (the body's drum stands 17 mm above the floor: flatter things slip under it, so the push uses a taller block)
Writes logs/twin-tasks-<time>.json. The video and pictures of the room stay private (build/).
"""
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import objects
import robot_v3 as bot
import test_twin_drive as twin

FILM = "film" in sys.argv
SUBTITLE = "Simulated robot in a room copied from one phone scan; true positions, no vision"
BLOCK = dict(shape="box", dims=(0.050, 0.050, 0.040), mass=0.040, rgba="0.2 0.6 0.3 1", friction=0.6)


def front_reach(model, data):
    """Distance from the wheel axle to the front of the body's collision drum (measured, not assumed)."""
    g = model.geom("drum").id
    bx, by, h = bot.axle_pose(data)
    ahead = np.dot(data.geom_xpos[g][:2] - [bx, by], [math.cos(h), math.sin(h)])
    return float(ahead + model.geom_size[g][0])


def open_spot(grid):
    """Centre of the floor cell with the most room around it (distance to anything occupied)."""
    free = grid["floor"] & ~grid["occupied"]
    dist = ndimage.distance_transform_edt(free) * float(grid["cell"])
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    return grid["origin"] + (np.array([i, j]) + 0.5) * float(grid["cell"]), float(dist[i, j])


def cutaway(room_dir, top=0.45):
    """room-cutaway.obj: the room mesh without any triangle reaching above `top` metres, so a camera from above sees the
    robot (for looks only; collisions are unchanged)."""
    out = room_dir / "room-cutaway.obj"
    verts, faces = [], []
    for line in (room_dir / "room.obj").read_text().splitlines():
        if line.startswith("v "):
            verts.append(float(line.split()[3]))
        elif line.startswith("f "):
            idx = [int(x.split("/")[0]) for x in line.split()[1:4]]            # "v" or "v/vt" (coloured room)
            if max(verts[i - 1] for i in idx) <= top:
                faces.append(line)
    lines = [l for l in (room_dir / "room.obj").read_text().splitlines() if l.startswith(("v ", "vt "))]
    out.write_text("# room mesh cut at %.2f m, for looks only\n" % top + "\n".join(lines) + "\n" + "\n".join(faces) + "\n")
    return out.name


def main():
    room_dir = Path([a for a in sys.argv[1:] if a != "film"][0])
    grid = np.load(room_dir / "room-grid.npz")
    (cx, cy), room_around = open_spot(grid)
    things = [objects.thing("eraser", cx + 0.22, cy + 0.10, 0.4),
              objects.thing("glue stick", cx + 0.20, cy - 0.20),
              dict(BLOCK, name="toy_block", kind="toy block", x=cx - 0.18, y=cy + 0.02, yaw=0.0)]
    model, data = twin.scene(room_dir, things, cutaway=cutaway(room_dir) if FILM else None)
    global SUBTITLE
    if (room_dir / "similar.json").exists():                       # tools/world/similar_world.py
        SUBTITLE = "Simulated robot in a similar room: a phone scan's layout, open 3D furniture models; true positions"
    if (room_dir / "clean.json").exists():                         # tools/world/clean_room.py
        SUBTITLE = "Simulated robot in a clean room built to a phone scan's size: walls, window, lights, open 3D models"
    q = data.joint("base").qpos
    q[0], q[1], q[3:7] = cx - 0.05, cy - 0.05, (1, 0, 0, 0)
    mujoco.mj_forward(model, data)
    bot.step(model, data, 0.5)
    spec = {t["name"]: t for t in things}

    film = None
    if FILM:
        from PIL import Image, ImageDraw, ImageFont
        frames = room_dir / "task-frames"
        shutil.rmtree(frames, ignore_errors=True)
        frames.mkdir()
        model.vis.global_.offwidth, model.vis.global_.offheight = 1280, 720
        renderer = mujoco.Renderer(model, 720, 1280)
        eye = mujoco.Renderer(model, 360, 480)                     # phone views, 4:3 like the phone's pictures
        cam = mujoco.MjvCamera()
        cam.distance, cam.azimuth, cam.elevation = 1.0, 135, -50
        outside = mujoco.MjvOption()
        outside.geomgroup[:] = [1, 1, 1, 0, 0, 1]                 # robot, things, room cut away above 45 cm
        # a room with its own lights (clean_room.py): the whole room stays in the scene, invisible (alpha 0), because a geom
        # left out of the scene casts no shadow, and without walls and ceiling the sun and every spot reach the whole floor
        shade = (room_dir / "clean.json").exists()
        if shade:
            outside.geomgroup[4] = 1
        inside = mujoco.MjvOption()
        inside.geomgroup[:] = [1, 1, 1, 0, 1, 0]                  # the whole room, as the phone would see it
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30)
        small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
        film = {"n": 0, "steps": 0, "text": ""}

        def hook(m, d):
            film["steps"] += 1
            if film["steps"] % 20:
                return
            bx, by, _ = bot.base_pose(d)
            cam.lookat[:] = (bx, by, 0.08)
            renderer.update_scene(d, cam, outside)
            if shade:
                for i in range(renderer.scene.ngeom):
                    g = renderer.scene.geoms[i]
                    if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and m.geom_group[g.objid] == 4:
                        g.rgba[3] = 0.0
            pic = Image.new("RGB", (1760, 720))
            pic.paste(Image.fromarray(renderer.render()), (0, 0))
            for row, (name, label) in enumerate((("phone", "Phone main camera (back)"), ("front", "Phone front camera (screen side)"))):
                eye.update_scene(d, name, inside)
                pic.paste(Image.fromarray(eye.render()), (1280, 360 * row))
            draw = ImageDraw.Draw(pic)
            draw.rectangle((0, 0, 1280, 96), fill=(20, 20, 20))
            draw.text((24, 10), film["text"], font=font, fill=(255, 255, 255))
            draw.text((24, 52), SUBTITLE, font=small, fill=(170, 170, 170))
            for row, label in enumerate(("Phone main camera (back)", "Phone front camera (screen side)")):
                draw.rectangle((1280, 360 * row, 1760, 360 * row + 32), fill=(20, 20, 20))
                draw.text((1290, 360 * row + 4), label, font=small, fill=(255, 255, 255))
            draw.line((1280, 0, 1280, 720), fill=(20, 20, 20), width=3)
            draw.line((1280, 360, 1760, 360), fill=(20, 20, 20), width=3)
            pic.save(frames / f"{film['n']:05d}.png")
            film["n"] += 1
        bot.STEP_HOOK = hook

    def title(text):
        bot.say(text)
        if film:
            film["text"] = text
        print(text, flush=True)

    report = {"room": str(room_dir), "open_spot": [round(cx, 3), round(cy, 3)], "room_around_m": round(room_around, 3)}
    t0 = time.time()

    # 1. pick and place
    s = spec["eraser"]
    goal = np.array([cx + 0.10, cy + 0.45])
    title("1. Pick the eraser and put it down 40 cm away")
    bot.go_near(model, data, *data.body("eraser").xpos[:2])
    ok, why = objects.pick_thing(model, data, s)
    held = ok and objects.held(data, s)
    if held:
        objects.carry_pose(model, data, s)
        bot.go_near(model, data, *goal)
        objects.put_down(model, data, s, *goal)
    bot.park(model, data)
    bot.step(model, data, 0.5)
    end = data.body("eraser").xpos
    report["place"] = {"picked": bool(held), "why_not": why, "end_from_spot_m": round(float(np.hypot(*(end[:2] - goal))), 3),
                       "on_floor": bool(end[2] < 0.03)}
    print(" ", report["place"])

    # 2. pick and drop
    s = spec["glue_stick"]
    title("2. Pick the glue stick, carry it, and drop it")
    bot.go_near(model, data, *data.body("glue_stick").xpos[:2])
    ok, why = objects.pick_thing(model, data, s)
    held = ok and objects.held(data, s)
    if held:
        objects.carry_pose(model, data, s)
        bx, by, h = bot.axle_pose(data)
        bot.drive_to(model, data, bx + 0.25 * math.cos(h), by + 0.25 * math.sin(h))
        title("2. ... open the gripper: drop")
        bot.grip(model, data, bot.TRAVEL_OPEN, 0.3)
        bot.step(model, data, 1.5)
    bot.park(model, data)
    m = data.body("glue_stick").xmat.reshape(3, 3)
    report["drop"] = {"picked": bool(held), "why_not": why, "fell_at": [round(float(v), 3) for v in data.body("glue_stick").xpos],
                      "still_upright": bool(m[2, 2] > 0.9)}
    print(" ", report["drop"])

    # 3. push
    front = front_reach(model, data)
    half = BLOCK["dims"][0] / 2
    box = data.body("toy_block").xpos[:2].copy()
    away = np.array([-1.0, 0.0])                                  # push towards -x, away from the open spot's centre
    target = box + 0.30 * away
    title("3. Push the toy block 30 cm")
    behind = box - (front + half + 0.10) * away
    bot.drive_to(model, data, *behind, stop_within=0.01)
    bot.turn_to(model, data, math.atan2(away[1], away[0]))
    start = data.body("toy_block").xpos[:2].copy()
    bot.drive_to(model, data, *(target - (front + half) * away), speed=0.08, stop_within=0.005)
    bot.wheels(data, 0, 0)
    bot.step(model, data, 0.8)
    moved = data.body("toy_block").xpos[:2] - start
    report["push"] = {"moved_m": round(float(np.hypot(*moved)), 3), "wanted_m": 0.30,
                      "direction_error_deg": round(math.degrees(math.atan2(moved[1], moved[0]) - math.atan2(away[1], away[0])), 1),
                      "block_end_from_target_m": round(float(np.hypot(*(data.body("toy_block").xpos[:2] - target))), 3),
                      "front_reach_m": round(front, 3)}
    print(" ", report["push"])
    title("Done")
    bot.step(model, data, 1.0)
    report["sim_seconds"] = round(float(data.time), 1)
    report["wall_seconds"] = round(time.time() - t0, 1)

    out = Path("logs") / time.strftime("twin-tasks-%Y%m%d-%H%M%S.json")
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    print("log:", out)
    if film:
        video = room_dir / "robot-tasks.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", str(room_dir / "task-frames" / "%05d.png"),
                        "-pix_fmt", "yuv420p", str(video)], check=True)
        print("video:", video, film["n"], "frames")


if __name__ == "__main__":
    main()
