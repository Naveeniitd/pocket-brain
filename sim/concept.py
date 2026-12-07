#!/usr/bin/env python3
"""Concept pictures of the whole robot: wheeled body, arm on the body, phone
as the face. PICTURES ONLY, to choose a layout: nothing here drives or picks.

  .venv/bin/python sim/concept.py        -> docs/concept-layouts.png
"""
import os
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desk_sim as sim

BODY_H = 0.085          # body top (where the arm stands) above the desk
LAYOUTS = [("A  Face at the front, arm behind it", dict(pos=(0.15, 0.0), tilt_axis_height=0.105, facing=0.0)),
           ("B  Face front-left, arm on the right", dict(pos=(0.10, 0.10), tilt_axis_height=0.105, facing=0.0)),
           ("C  Face on a neck behind the arm, looking over it", dict(pos=(-0.09, 0.0), tilt_axis_height=0.26, facing=0.0))]


def render(layout):
    sim.set_head(**layout)
    wide = layout["pos"][1] != 0
    half_w = 0.14 if wide else 0.10
    cy = 0.03 if wide else 0.0
    wheels = "".join(
        f'<geom type="cylinder" pos="{x} {y} {-BODY_H + 0.035}" size="0.035 0.012" euler="1.5708 {a} 0" '
        f'rgba="0.12 0.12 0.12 1" contype="0" conaffinity="0"/>'
        for x, y, a in ((0.13, cy + half_w + 0.012, 0), (0.13, cy - half_w - 0.012, 0), (-0.12, cy + half_w + 0.012, 0),
                        (-0.12, cy - half_w - 0.012, 0)))
    neck = ""
    if layout["tilt_axis_height"] > 0.2:      # a post lifting the head
        x, y = layout["pos"]
        lift = layout["tilt_axis_height"] - 0.13
        neck = (f'<geom type="cylinder" fromto="{x} {y} 0 {x} {y} {lift}" size="0.012" rgba="0.55 0.55 0.58 1" '
                f'contype="0" conaffinity="0"/>')
        sim.HEAD["tilt_axis_height"] = 0.13
    head = sim._head_xml()
    if neck:
        head = head.replace(f'<body name="head_base" pos="{layout["pos"][0]} {layout["pos"][1]} 0"',
                            f'<body name="head_base" pos="{layout["pos"][0]} {layout["pos"][1]} {lift}"')
    xml = f"""<mujoco model="concept">
  <include file="so101.xml"/>
  <visual><headlight diffuse="0.4 0.4 0.4" ambient="0.4 0.4 0.4" specular="0 0 0"/>
    <global offwidth="900" offheight="700"/></visual>
  <asset><texture type="skybox" builtin="flat" rgb1="0.8 0.8 0.78" rgb2="0.8 0.8 0.78" width="64" height="384"/></asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true" diffuse="0.4 0.4 0.4"/>
    <geom type="plane" pos="0 0 {-BODY_H}" size="0 0 0.05" rgba="0.62 0.52 0.40 1"/>
    <geom type="box" pos="0.005 {cy} {-BODY_H / 2 + 0.01}" size="0.175 {half_w} {BODY_H / 2 - 0.012}" rgba="0.92 0.92 0.94 1"
      contype="0" conaffinity="0"/>
    {wheels}{neck}{head}
    <geom type="box" pos="0.38 0.03 {-BODY_H + 0.025}" size="0.0125 0.0125 0.025" rgba="0.75 0.12 0.12 1"/>
    <geom type="cylinder" pos="0.36 -0.07 {-BODY_H + 0.025}" size="0.0125 0.025" rgba="0.12 0.25 0.75 1"/>
    <camera name="overview" pos="0.62 -0.62 0.42" fovy="40" xyaxes="0.707 0.707 0 -0.33 0.33 0.885"/>
  </worldbody>
</mujoco>"""
    path = os.path.join(sim.BUILD, "concept.xml")
    open(path, "w").write(xml)
    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)
    data.qpos[:5] = [0.0, -1.3, 1.2, 0.9, sim.ROLL]
    data.qpos[model.joint("head_tilt").qposadr[0]] = 0.25
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, 700, 900)
    renderer.update_scene(data, camera="overview")
    return Image.fromarray(renderer.render())


if __name__ == "__main__":
    os.makedirs(sim.BUILD, exist_ok=True)
    sheet = Image.new("RGB", (900 * 3, 760), (20, 20, 20))
    for i, (title, layout) in enumerate(LAYOUTS):
        sheet.paste(render(dict(layout)), (900 * i, 60))
        ImageDraw.Draw(sheet).text((900 * i + 20, 14), title, fill=(255, 255, 255), font_size=30)
    out = os.path.join(sim.ROOT, "docs", "concept-layouts.png")
    sheet.resize((1800, 507)).save(out)
    print(out)
