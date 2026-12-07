#!/usr/bin/env python3
"""A window where YOU move the simulated robot (the CAD frame + bought parts).

  .venv/bin/mjpython sim/control_v3.py        (mjpython, not python)

How to control it:
  Sliders   right-hand panel, section "Control": one slider per motor
            (head_pan, head_nod, arm_pan, arm_lift, arm_elbow, arm_wrist,
            arm_roll, grip; wheel_l / wheel_r are wheel speeds)
  Arrows    drive: Up forward, Down back, Left / Right turn on the spot;
            press the same arrow again to stop
  Mouse     drag = turn the view, right-drag = move it, scroll = zoom;
            double-click a part to select it, then Ctrl + right-drag pulls it
  [ and ]   switch camera (outside views, "phone" = back camera, "front")
  Space     pause;  Backspace = start again
Corner pictures: left = what the BACK camera sees, right = the FRONT camera.
A block, a pen, an eraser, a glue stick, a small bottle, a small box, a battery,
a mug and a water bottle stand in front of the robot (sim/objects.py), with their weights. Physics is real
(weights, motor strengths); the robot's own parts do not block each other
here, so a pose that passes one part through another is possible on screen
but not on the real robot (sim/test_frame_clear.py checks those).
"""
import os
import sys
import time

import mujoco
import mujoco.viewer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_v3 as bot

bot.set_parts("prototype")
import objects
blocks = [{"name": "red", "colour": "red", "x": 0.13, "y": -0.07},
          objects.thing("pen", 0.24, 0.06, 0.6), objects.thing("eraser", 0.20, -0.18, 1.0), objects.thing("glue stick", 0.30, -0.06),
          objects.thing("small bottle", 0.34, 0.12), objects.thing("small box", 0.30, -0.22, 0.3), objects.thing("AA battery", 0.16, 0.10, 2.0),
          objects.thing("mug", 0.48, 0.20), objects.thing("water bottle", 0.52, -0.12)]
model, data = bot.build(blocks)
inset = mujoco.Renderer(model, 320, 240)
drive = {"key": None}
SPEEDS = {265: (6, 6), 264: (-6, -6), 263: (-4, 4), 262: (4, -4)}      # GLFW arrow keys: up, down, left, right


def on_key(key):
    if key in SPEEDS:
        drive["key"] = None if drive["key"] == key else key
        left, right = SPEEDS[key] if drive["key"] else (0, 0)
        bot.wheels(data, left, right)


print(__doc__)
with mujoco.viewer.launch_passive(model, data, key_callback=on_key, show_left_ui=False, show_right_ui=True) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = model.body("base").id
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.75, 140, -22
    start, steps = time.time(), 0
    while viewer.is_running():
        with viewer.lock():
            data.actuator("grip_r").ctrl = data.actuator("grip").ctrl      # one slider closes both fingers
            mujoco.mj_step(model, data)
        steps += 1
        if steps % 10 == 0:
            if steps % 100 == 0:
                inset.update_scene(data, camera="phone")
                back = inset.render()
                inset.update_scene(data, camera="front")
                front = inset.render()
                try:
                    viewer.set_images([(mujoco.MjrRect(10, 10, 240, 320), back), (mujoco.MjrRect(260, 10, 240, 320), front)])
                except Exception:
                    pass
            viewer.sync()
            ahead = start + steps * model.opt.timestep - time.time()
            if ahead > 0:
                time.sleep(ahead)
            else:
                start -= ahead
print("window closed")
