#!/usr/bin/env python3
"""Video of the moving concept-v3 robot: an outside view next to what the
phone's camera sees.

  .venv/bin/python sim/show_v3.py      -> build/sim/show-v3.mp4, show-v3-*.png

The robot is told the TRUE positions (no model in the loop): this shows the
body moving, not perception. Talk pose, turn to work, drive to a block, pick,
carry, drive to the pad, put down.
"""
import math
import os
import subprocess
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_v3 as bot

BLOCK, PAD = (0.42, 0.10), (0.30, -0.36)
extra = f"""
    <geom type="box" pos="{PAD[0]} {PAD[1]} 0.001" size="0.045 0.045 0.001" rgba="0.15 0.6 0.25 1" contype="0" conaffinity="0"/>
    <body name="blue" pos="0.50 -0.08 0.0125"><freejoint/>
      <geom type="box" size="0.0125 0.0125 0.0125" mass="0.02" rgba="0.12 0.25 0.75 1" contype="1" conaffinity="1"/></body>"""
text = bot.xml([{"name": "red", "colour": "red", "x": BLOCK[0], "y": BLOCK[1]}]).replace("<camera name=\"outside\"", extra + "\n    <camera name=\"outside\"")
model = mujoco.MjModel.from_xml_string(text)
data = mujoco.MjData(model)
for name, q in zip(bot.ARM, bot.FOLD):
    data.joint(name).qpos = data.actuator(name).ctrl = q
data.joint("head_pan").qpos = data.actuator("head_pan").ctrl = math.pi
data.joint("finger_l").qpos = data.joint("finger_r").qpos = bot.GRIP_OPEN
data.actuator("grip").ctrl = data.actuator("grip_r").ctrl = bot.GRIP_OPEN
mujoco.mj_forward(model, data)

outside = mujoco.Renderer(model, 720, 960)
phone = mujoco.Renderer(model, 720, 540)
follow = mujoco.MjvCamera()
follow.type = mujoco.mjtCamera.mjCAMERA_FREE
follow.distance, follow.azimuth, follow.elevation = 0.95, 140, -24
frames_dir = os.path.join(bot.BUILD, "show-v3-frames")
os.makedirs(frames_dir, exist_ok=True)
for f in os.listdir(frames_dir):
    os.remove(os.path.join(frames_dir, f))
state = {"step": 0, "frame": 0, "caption": "", "look": np.array([0.15, -0.05, 0.08])}


def picture():
    want = np.array([data.body("base").xpos[0] * 0.6 + 0.12, data.body("base").xpos[1] * 0.6 - 0.05, 0.08])
    state["look"] += 0.08 * (want - state["look"])                      # the outside camera follows gently
    follow.lookat[:] = state["look"]
    outside.update_scene(data, camera=follow)
    phone.update_scene(data, camera="phone")
    sheet = Image.new("RGB", (1500, 776), (20, 20, 20))
    sheet.paste(Image.fromarray(outside.render()), (0, 56))
    sheet.paste(Image.fromarray(phone.render()), (960, 56))
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 18), "Outside view", fill=(255, 255, 255), font_size=24)
    draw.text((976, 18), "What the phone's main camera sees", fill=(255, 255, 255), font_size=24)
    draw.text((16, 740), state["caption"], fill=(255, 220, 90), font_size=24)
    return sheet


def record(model, data):
    state["step"] += 1
    if state["step"] % 20 == 0:                                         # 25 pictures per simulated second
        picture().save(os.path.join(frames_dir, f"{state['frame']:05d}.png"))
        state["frame"] += 1


def say(caption, seconds=0.0):
    state["caption"] = caption
    bot.step(model, data, seconds)


def go_near(goal):
    """Stop so that the goal is 13 cm ahead of the robot's centre and 7 cm to the right."""
    bx, by, _ = bot.axle_pose(data)
    gap, ahead = math.hypot(goal[0] - bx, goal[1] - by), 0.13 + bot.WHEEL_BACK
    stand = math.hypot(ahead, 0.07)
    bot.drive_to(model, data, bx + (goal[0] - bx) * (gap - stand) / gap, by + (goal[1] - by) * (gap - stand) / gap)
    bx, by, _ = bot.axle_pose(data)
    bot.turn_to(model, data, math.atan2(goal[1] - by, goal[0] - bx) + math.atan2(0.07, ahead))


bot.STEP_HOOK = record
say("Talking: the screen faces you (true positions are used; no model in the loop)", 1.5)
picture().save(os.path.join(bot.BUILD, "show-v3-talk.png"))
state["caption"] = "The head turns round: cameras and LiDAR to the front, then nods down"
bot.head(model, data, pan=0.0, seconds=1.4)
bot.head(model, data, nod=math.radians(50), seconds=0.8, settle=0.6)
state["caption"] = "Driving to the red block"
go_near(BLOCK)
state["caption"] = "Looking at the block, then picking it"
bot.head(model, data, pan=math.radians(-20), nod=math.radians(55), seconds=0.6)
picked = bot.pick(model, data, *BLOCK)
picture().save(os.path.join(bot.BUILD, "show-v3-pick.png"))
bot.move_arm(model, data, bot.arm_angles(0.10, -0.07, 0.07), 0.8)
state["caption"] = "Carrying it to the green pad"
bot.head(model, data, pan=0.0, nod=math.radians(50), seconds=0.5, settle=0.1)
go_near(PAD)
state["caption"] = "Putting it down"
bot.head(model, data, pan=math.radians(-20), nod=math.radians(55), seconds=0.6)
placed = bot.place(model, data, *PAD)
bot.move_arm(model, data, bot.FOLD, 1.2)
state["caption"] = "Done: arm folded away, head turns back to face you"
bot.head(model, data, pan=math.pi, nod=0.0, seconds=1.6, settle=1.2)
bot.STEP_HOOK = None
picture().save(os.path.join(bot.BUILD, "show-v3-end.png"))
end = data.body("red").xpos
print(f"picked: {picked}, placed: {placed}, block ends {1000 * math.hypot(end[0] - PAD[0], end[1] - PAD[1]):.0f} mm from the pad centre (pad 90 mm wide)")
video = os.path.join(bot.BUILD, "show-v3.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", os.path.join(frames_dir, "%05d.png"),
                "-pix_fmt", "yuv420p", "-vf", "scale=1500:776", video], check=True)
print("video:", video, f"{state['frame'] / 25:.0f} s")
