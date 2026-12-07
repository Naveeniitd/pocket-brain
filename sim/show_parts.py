#!/usr/bin/env python3
"""Every bought part of the prototype, with its name and what it is for.

  .venv/bin/python sim/show_parts.py            -> docs/prototype-parts.png (numbered picture)
  .venv/bin/mjpython sim/show_parts.py live     -> live window: every part is named, and one
                                                   after another lights up yellow and does its job

The model is the simulator's prototype (sim/robot_v3.py, set_parts("prototype")):
boxes of the real parts' sizes, carried by the printed frame from
cad/frame_parts.py (grey; the same shapes cad/frame.py exports for printing).
"""
import math
import os
import sys
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_v3 as bot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bot.set_parts("prototype")
# number, short name, geoms that are this part, what it is for
PARTS = [
    (1, "Driver board (ESP32)", ["p_board"], "The robot's nerves: takes commands from the phone over Bluetooth and runs every motor"),
    (2, "Battery, 3S 11.1 V", ["p_battery"], "Powers everything; sits low so the robot does not tip"),
    (3, "5 V regulator", ["p_regulator"], "Lowers the battery voltage for the three small servos"),
    (4, "Low-battery buzzer", ["p_buzzer"], "Beeps before the battery runs too low (protects it)"),
    (5, "Wheel motors x2 (with encoders)", ["p_motor_r", "p_motor_l"], "Drive the robot; the encoders count how far each wheel has turned"),
    (6, "Wheels x2, 43 mm", ["wheel_r", "wheel_l"], "Grip the desk; two wheels turning opposite ways spin the robot on the spot"),
    (7, "Ball casters x2", ["caster_f", "caster_b"], "Hold the front up and roll in any direction"),
    (8, "Big servo: head turn", ["p_servo_headturn"], "Turns the phone left and right, all the way round to face you"),
    (9, "Big servo: head nod", ["p_servo_nod"], "Tips the phone down to look at the desk"),
    (10, "MagSafe mount + iPhone", ["p_mount", "phone"], "Holds the phone by magnet; the phone is the eyes (camera, LiDAR) and the brain"),
    (11, "Big servo: arm turn", ["p_servo_armturn"], "Swings the whole arm left and right"),
    (12, "Big servo: arm lift", ["p_servo_lift"], "Raises and lowers the arm; carries the most load"),
    (13, "Big servo: elbow", ["p_servo_elbow"], "Bends the arm to reach nearer or farther"),
    (14, "Small servo: wrist", ["p_servo_wrist"], "Keeps the gripper pointing straight down"),
    (15, "Small servo: gripper turn", ["p_servo_roll"], "Turns the gripper to line up with the object"),
    (16, "Small servo: gripper", ["p_servo_grip", "finger_l", "finger_r"], "Opens and closes the two fingers"),
    (17, "Printed frame (8 parts)", ["p_plate_top", "p_plate_low"], "Two plates, head yoke and cradle, arm links: everything bolts to these"),
]
POSE = dict(arm=bot.arm_angles(0.14, -0.09, 0.05), nod=math.radians(40))


def camera_axes(cam):
    az, el = math.radians(cam.azimuth), math.radians(cam.elevation)
    forward = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    return np.array(cam.lookat) - cam.distance * forward, forward, right, np.cross(right, forward)


def picture():
    model, data = bot.build(**POSE)
    bot.step(model, data, 0.5)
    model.geom("p_plate_top").rgba[3] = 0.35                 # see the board and battery through the top plate
    W, H, margin = 900, 860, 300
    renderer = mujoco.Renderer(model, H, W)
    wide = margin + W + margin
    sheet = Image.new("RGB", (2 * wide, H + 70), (20, 20, 22))
    draw = ImageDraw.Draw(sheet)
    # each part is named in the view where it is seen best
    views = [("From the front-right: arm and base", 140, -22, [1, 2, 3, 4, 6, 7, 11, 12, 13, 14, 15, 16, 17], 0),
             ("From the back-left: head and wheel motors", -42, -20, [5, 8, 9, 10], 1)]
    for title, az, el, numbers, anchor in views:
        v = views.index((title, az, el, numbers, anchor))
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = data.body("base").xpos + [0.035, -0.025, 0.08]
        cam.distance, cam.azimuth, cam.elevation = 0.46, az, el
        renderer.update_scene(data, camera=cam)
        x0 = v * wide + margin
        sheet.paste(Image.fromarray(renderer.render()), (x0, 70))
        draw.text((v * wide + 20, 18), title, fill=(255, 255, 255), font_size=28)
        pos, forward, right, up = camera_axes(cam)
        f = (H / 2) / math.tan(math.radians(model.vis.global_.fovy) / 2)
        sides = {0: [], 1: []}
        for number, name, geoms, _ in PARTS:
            if number not in numbers:
                continue
            g = geoms[anchor] if anchor < len(geoms) and number in (5, 10) else geoms[0]
            q = data.geom(g).xpos - pos
            px, py = W / 2 + f * (q @ right) / (q @ forward), H / 2 - f * (q @ up) / (q @ forward)
            sides[int(px > W / 2)].append((py, px, number, name))
        for side, spots in sides.items():
            spots.sort()
            for row, (py, px, number, name) in enumerate(spots):
                ly = 70 + 60 + row * (H - 120) / max(len(spots), 1)
                text = f"{number}  {name}"
                if side:
                    lx = x0 + W + 14
                    end = (lx - 6, ly + 12)
                else:
                    lx = x0 - 14 - draw.textlength(text, font_size=20)
                    end = (x0 - 8, ly + 12)
                draw.line([(x0 + px, 70 + py), end], fill=(255, 215, 70), width=2)
                draw.ellipse([x0 + px - 5, 70 + py - 5, x0 + px + 5, 70 + py + 5], fill=(255, 215, 70))
                draw.text((lx, ly), text, fill=(255, 255, 255), font_size=20)
    out = os.path.join(ROOT, "docs", "prototype-parts.png")
    sheet.save(out)
    print(out)


def live():
    import mujoco.viewer
    model, data = bot.build(arm=bot.FOLD)
    base_colours = model.geom_rgba.copy()
    state = {"step": 0, "start": time.time(), "active": None, "text": ""}

    class Closed(Exception):
        pass

    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("base").id
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.62, -45, -24

        def hook(m, d):
            state["step"] += 1
            if state["step"] % 10:
                return
            if not viewer.is_running():
                raise Closed()
            with viewer.lock():
                model.geom_rgba[:] = base_colours
                model.geom("p_plate_top").rgba[3] = 0.35
                scn = viewer.user_scn
                scn.ngeom = 0
                for number, name, geoms, _ in PARTS:
                    on = state["active"] == number
                    if on:
                        for g in geoms:
                            model.geom(g).rgba = [1.0, 0.85, 0.1, 1.0]
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LABEL, np.array([0.01, 0.01, 0.01]),
                                        data.geom(geoms[0]).xpos + [0, 0, 0.012], np.eye(3).flatten(),
                                        np.array([1, 1, 1, 1], dtype=np.float32))
                    g.label = f"{number} {name}" if on else str(number)
                    scn.ngeom += 1
            try:
                viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, state["text"], ""))
            except Exception:
                pass
            viewer.sync()
            ahead = state["start"] + state["step"] * model.opt.timestep - time.time()
            if ahead > 0:
                time.sleep(ahead)

        def show(number, action=None, seconds=3.0):
            _, name, _, use = PARTS[number - 1]
            state["active"] = number
            state["text"] = f"{number}. {name}\n{use}"
            print(f"{number}. {name}: {use}", flush=True)
            bot.step(model, data, 0.8)
            if action:
                action()
            else:
                bot.step(model, data, seconds)
            bot.step(model, data, 0.6)

        def drive():
            for left, right in ((6, 6), (-6, -6), (-5, 5), (5, -5)):
                bot.wheels(data, left, right)
                bot.step(model, data, 0.9)
            bot.wheels(data, 0, 0)

        def joint(i, there, back):
            def act():
                q = np.array([data.actuator(n).ctrl[0] for n in bot.ARM])
                for value in (there, back):
                    q[i] = value
                    bot.move_arm(model, data, q, 1.0, 0.3)
            return act

        def gripper():
            for opening in (0.0, bot.GRIP_OPEN, 0.0, bot.GRIP_OPEN):
                bot.grip(model, data, opening, 0.5)

        bot.STEP_HOOK = hook
        ready = np.array([0.0, -0.5, 1.3, 0.77, 0.0])            # arm held out in front, gripper down
        try:
            while viewer.is_running():
                state["start"] = time.time() - state["step"] * model.opt.timestep
                bot.move_arm(model, data, bot.FOLD, 1.0)
                for number in (17, 1, 2, 3, 4):
                    show(number)
                show(5, drive)
                show(6, drive)
                show(7, drive)
                show(8, lambda: (bot.head(model, data, pan=1.2, seconds=0.9), bot.head(model, data, pan=-1.2, seconds=1.4),
                                 bot.head(model, data, pan=0.0, seconds=0.9)))
                show(9, lambda: (bot.head(model, data, nod=math.radians(55), seconds=0.9), bot.head(model, data, nod=0.0, seconds=0.9)))
                show(10)
                state["active"] = None
                bot.move_arm(model, data, ready, 1.2)
                show(11, joint(0, -1.0, 0.0))
                show(12, joint(1, -1.1, -0.5))
                show(13, joint(2, 0.6, 1.3))
                show(14, joint(3, 0.1, 0.77))
                show(15, joint(4, 1.5, 0.0))
                show(16, gripper)
                state["active"] = None
        except Closed:
            pass
    print("window closed")


if "live" in sys.argv[1:]:
    live()
else:
    picture()
