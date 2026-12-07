#!/usr/bin/env python3
"""3D reading of the first sketch (docs/user-sketch-1.jpg): rounded
wheel base, phone upright in a case that can rotate, two small arms fixed to
the body behind the phone (they do not turn with the phone), each ending in
a small gripper that can rotate a little. PICTURE ONLY: nothing moves.

  .venv/bin/python sim/concept_sketch.py     -> docs/concept-sketch-v1.png
"""
import os

import mujoco
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
white, dark, grey, blue = '"0.93 0.93 0.95 1"', '"0.08 0.08 0.1 1"', '"0.6 0.6 0.63 1"', '"0.25 0.6 0.95 1"'


def arm(side):
    s = side
    return f"""
    <geom type="sphere" pos="-0.03 {s * 0.062} 0.215" size="0.016" rgba={grey}/>
    <geom type="capsule" fromto="-0.03 {s * 0.062} 0.215  0.015 {s * 0.125} 0.185" size="0.011" rgba={white}/>
    <geom type="sphere" pos="0.015 {s * 0.125} 0.185" size="0.014" rgba={grey}/>
    <geom type="capsule" fromto="0.015 {s * 0.125} 0.185  0.085 {s * 0.105} 0.15" size="0.010" rgba={white}/>
    <geom type="sphere" pos="0.085 {s * 0.105} 0.15" size="0.012" rgba={grey}/>
    <geom type="capsule" fromto="0.09 {s * 0.105} 0.15  0.118 {s * 0.118} 0.142" size="0.005" rgba={dark}/>
    <geom type="capsule" fromto="0.09 {s * 0.105} 0.15  0.118 {s * 0.09} 0.142" size="0.005" rgba={dark}/>"""


XML = f"""<mujoco>
  <visual><headlight diffuse="0.45 0.45 0.45" ambient="0.4 0.4 0.4" specular="0.1 0.1 0.1"/>
    <global offwidth="900" offheight="800"/></visual>
  <asset><texture type="skybox" builtin="flat" rgb1="0.82 0.82 0.8" rgb2="0.82 0.82 0.8" width="64" height="384"/></asset>
  <worldbody>
    <light pos="0.5 -0.3 1.5" dir="-0.3 0.2 -1" directional="true" diffuse="0.5 0.5 0.5"/>
    <geom type="plane" size="0 0 0.05" rgba="0.62 0.52 0.40 1"/>
    <geom type="ellipsoid" pos="0 0 0.055" size="0.105 0.12 0.05" rgba={white}/>
    <geom type="cylinder" pos="0 0.1 0.032" size="0.032 0.012" euler="1.5708 0 0" rgba={dark}/>
    <geom type="cylinder" pos="0 -0.1 0.032" size="0.032 0.012" euler="1.5708 0 0" rgba={dark}/>
    <geom type="sphere" pos="0.085 0 0.012" size="0.012" rgba={dark}/>
    <geom type="cylinder" pos="0.01 0 0.107" size="0.045 0.006" rgba={grey}/>
    <geom type="box" pos="0.01 0 0.195" size="0.008 0.041 0.08" rgba={grey}/>
    <geom type="box" pos="0.0185 0 0.195" size="0.001 0.0357 0.0748" rgba={dark}/>
    <geom type="ellipsoid" pos="0.02 0.014 0.205" size="0.0005 0.007 0.012" rgba={blue}/>
    <geom type="ellipsoid" pos="0.02 -0.014 0.205" size="0.0005 0.007 0.012" rgba={blue}/>
    <geom type="box" pos="-0.03 0 0.16" size="0.01 0.02 0.058" rgba={grey}/>
    <geom type="capsule" fromto="-0.03 -0.062 0.215 -0.03 0.062 0.215" size="0.011" rgba={grey}/>
    {arm(1)}{arm(-1)}
    <camera name="front" pos="0.62 0 0.2" xyaxes="0 1 0 -0.1 0 1" fovy="34"/>
    <camera name="angle" pos="0.5 -0.42 0.36" xyaxes="0.64 0.77 0 -0.3 0.25 0.92" fovy="36"/>
    <camera name="side" pos="0 -0.66 0.2" xyaxes="1 0 0 0 0.1 1" fovy="34"/>
  </worldbody>
</mujoco>"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
renderer = mujoco.Renderer(model, 800, 900)
sheet = Image.new("RGB", (2700, 860), (20, 20, 20))
for i, (cam, title) in enumerate((("front", "Front"), ("angle", "From an angle"), ("side", "Side (front is to the right)"))):
    renderer.update_scene(data, camera=cam)
    sheet.paste(Image.fromarray(renderer.render()), (900 * i, 60))
    ImageDraw.Draw(sheet).text((900 * i + 20, 14), title, fill=(255, 255, 255), font_size=30)
out = os.path.join(ROOT, "docs", "concept-sketch-v1.png")
sheet.resize((1800, 573)).save(out)
print(out)
