#!/usr/bin/env python3
"""Design concept v2: the first sketch (docs/user-sketch-1.jpg) worked over
for practicality. PICTURE ONLY: sizes are first estimates, nothing moves yet.

  .venv/bin/python sim/concept_v2.py     -> docs/concept-v2.png

What is in the drawing (front of the robot = towards the blocks):
  - round base, two drive wheels inside it, edge sensors at the front
  - phone held by a magnet puck on a slim stem; the stem turns (all the way
    round) and nods forward
  - working: the phone's back (cameras + LiDAR) faces forward, nodded down
  - talking: the head turns round and the screen, with a face, faces forward
  - two small arms on the base's shoulders, fixed to the base (they do not
    turn with the phone); each has a gripper that can rotate
  - a tray on the back to carry collected things
"""
import os

import mujoco
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
white, dark, grey = '"0.94 0.94 0.96 1"', '"0.07 0.07 0.09 1"', '"0.62 0.62 0.66 1"'
blue, titan, orange = '"0.25 0.62 0.98 1"', '"0.74 0.73 0.70 1"', '"0.98 0.55 0.15 1"'
REACH = {"elbow": (0.105, 0.135, 0.150), "wrist": (0.185, 0.095, 0.085), "tip": (0.215, 0.095, 0.052)}
FOLD = {"elbow": (-0.045, 0.135, 0.135), "wrist": (0.035, 0.140, 0.085), "tip": (0.070, 0.140, 0.070)}


def arm(side, pose):
    s = side
    sh = (0.03, s * 0.108, 0.098)
    e, w, t = [(p[0], s * p[1], p[2]) for p in (pose["elbow"], pose["wrist"], pose["tip"])]
    f = lambda p: f"{p[0]} {p[1]} {p[2]}"
    return f"""
    <geom type="sphere" pos="{f(sh)}" size="0.019" rgba={grey}/>
    <geom type="capsule" fromto="{f(sh)} {f(e)}" size="0.012" rgba={white}/>
    <geom type="sphere" pos="{f(e)}" size="0.015" rgba={grey}/>
    <geom type="capsule" fromto="{f(e)} {f(w)}" size="0.0105" rgba={white}/>
    <geom type="sphere" pos="{f(w)}" size="0.0125" rgba={orange}/>
    <geom type="capsule" fromto="{f(w)} {t[0]} {t[1] + 0.013} {t[2]}" size="0.0045" rgba={dark}/>
    <geom type="capsule" fromto="{f(w)} {t[0]} {t[1] - 0.013} {t[2]}" size="0.0045" rgba={dark}/>"""


def scene(pan, tilt, right, left, carried=True):
    return f"""<mujoco>
  <visual><headlight diffuse="0.45 0.45 0.45" ambient="0.42 0.42 0.42" specular="0.1 0.1 0.1"/>
    <global offwidth="900" offheight="800"/></visual>
  <asset><texture type="skybox" builtin="flat" rgb1="0.84 0.84 0.82" rgb2="0.84 0.84 0.82" width="64" height="384"/></asset>
  <worldbody>
    <light pos="0.5 -0.3 1.5" dir="-0.3 0.2 -1" directional="true" diffuse="0.5 0.5 0.5"/>
    <geom type="plane" size="0 0 0.05" rgba="0.62 0.52 0.40 1"/>
    <geom type="ellipsoid" pos="0 0 0.056" size="0.112 0.115 0.048" rgba={white}/>
    <geom type="cylinder" pos="-0.01 0.103 0.034" size="0.034 0.011" euler="90 0 0" rgba={dark}/>
    <geom type="cylinder" pos="-0.01 -0.103 0.034" size="0.034 0.011" euler="90 0 0" rgba={dark}/>
    <geom type="sphere" pos="0.085 0 0.011" size="0.011" rgba={dark}/>
    <geom type="sphere" pos="0.104 0.03 0.04" size="0.006" rgba={dark}/>
    <geom type="sphere" pos="0.104 -0.03 0.04" size="0.006" rgba={dark}/>
    <geom type="cylinder" pos="0.03 0 0.103" size="0.034 0.003" rgba={blue}/>
    <geom type="cylinder" pos="0.03 0 0.108" size="0.030 0.004" rgba={grey}/>
    <!-- tray on the back -->
    <geom type="box" pos="-0.075 0 0.100" size="0.030 0.055 0.002" rgba={grey}/>
    <geom type="box" pos="-0.105 0 0.110" size="0.002 0.055 0.012" rgba={grey}/>
    <geom type="box" pos="-0.045 0 0.110" size="0.002 0.055 0.012" rgba={grey}/>
    <geom type="box" pos="-0.075 0.055 0.110" size="0.030 0.002 0.012" rgba={grey}/>
    <geom type="box" pos="-0.075 -0.055 0.110" size="0.030 0.002 0.012" rgba={grey}/>
    {'<geom type="cylinder" pos="-0.075 0.02 0.115" size="0.0125 0.013" rgba="0.12 0.5 0.18 1"/>' if carried else ''}
    <!-- head: turns (pan) then nods (tilt) about a hinge at the phone's foot -->
    <body pos="0.03 0 0.112" euler="0 0 {pan}">
      <body euler="0 {tilt} 0">
        <geom type="box" pos="0 0 0.008" size="0.013 0.026 0.008" rgba={grey}/>
        <geom type="box" pos="0.0085 0 0.050" size="0.003 0.009 0.040" rgba={grey}/>
        <geom type="cylinder" pos="0.0085 0 0.086" size="0.028 0.003" euler="0 90 0" rgba={white}/>
        <geom type="box" pos="0 0 0.0908" size="0.0041 0.0357 0.0748" rgba={titan}/>
        <geom type="box" pos="-0.0043 0 0.0908" size="0.0004 0.0335 0.0725" rgba={dark}/>
        <geom type="ellipsoid" pos="-0.0049 0.014 0.105" size="0.0004 0.0075 0.013" rgba={blue}/>
        <geom type="ellipsoid" pos="-0.0049 -0.014 0.105" size="0.0004 0.0075 0.013" rgba={blue}/>
        <geom type="box" pos="0.0046 0.016 0.146" size="0.0012 0.0165 0.0165" rgba={dark}/>
        <geom type="sphere" pos="0.006 0.022 0.152" size="0.0055" rgba="0.2 0.2 0.25 1"/>
        <geom type="sphere" pos="0.006 0.010 0.152" size="0.0055" rgba="0.2 0.2 0.25 1"/>
        <geom type="sphere" pos="0.006 0.016 0.140" size="0.0055" rgba="0.2 0.2 0.25 1"/>
      </body>
    </body>
    {arm(-1, right)}{arm(1, left)}
    <geom type="box" pos="0.235 -0.095 0.025" size="0.0125 0.0125 0.025" rgba="0.75 0.12 0.12 1"/>
    <geom type="cylinder" pos="0.27 0.04 0.025" size="0.0125 0.025" rgba="0.12 0.25 0.75 1"/>
    <camera name="angle" pos="0.62 -0.44 0.42" xyaxes="0.58 0.81 0 -0.36 0.26 0.90" fovy="38"/>
    <camera name="side" pos="0.05 -0.70 0.17" xyaxes="1 0 0 0 0.06 1" fovy="34"/>
    <camera name="back" pos="-0.60 -0.42 0.44" xyaxes="0.57 -0.82 0 0.36 0.25 0.90" fovy="38"/>
  </worldbody>
</mujoco>"""


PANELS = [("Working: cameras and LiDAR look forward and down", scene(0, 24, REACH, FOLD), "angle"),
          ("Talking: the head turns round, the screen is the face", scene(180, -8, FOLD, FOLD), "angle"),
          ("Side view while working", scene(0, 24, REACH, FOLD), "side"),
          ("From behind: screen towards you, tray on the back", scene(0, 24, REACH, FOLD), "back")]
sheet = Image.new("RGB", (1800, 1720), (20, 20, 20))
for i, (title, xml, cam) in enumerate(PANELS):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, 800, 900)
    renderer.update_scene(data, camera=cam)
    x, y = 900 * (i % 2), 860 * (i // 2)
    sheet.paste(Image.fromarray(renderer.render()), (x, y + 60))
    ImageDraw.Draw(sheet).text((x + 20, y + 14), title, fill=(255, 255, 255), font_size=30)
out = os.path.join(ROOT, "docs", "concept-v2.png")
sheet.resize((1500, 1433)).save(out)
print(out)
