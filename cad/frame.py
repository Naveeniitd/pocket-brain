#!/usr/bin/env python3
"""The robot's printable frame parts, built from cad/frame_parts.py.

  .venv/bin/python cad/frame.py

Writes to cad/out/:
  frame_<part>.step and .stl   one file pair per printed part (8 parts), each in
                               its own frame (see cad/frame_parts.py), millimetres
  frame_assembly.step          all printed parts AND the bought parts (servos,
                               phone, battery, board, motors, posts as plain
                               blocks) placed as on the robot, arm held out in
                               front: for looking at in a CAD program, not printing
and prints each part's size, plastic volume and weight (solid PLA, 1.24 g/cm3;
a normal print with 20-30% fill weighs about half), and whether it is one piece.

The same solids are carried by the simulated robot, where
sim/test_frame_clear.py checks that nothing runs into anything else.
NOT checked on real parts: see the notes in cad/frame_parts.py (servo screw
holes are not drawn; several bought-part sizes are guesses).
"""
import math
import os
import sys

from build123d import Box, Compound, Cylinder, Location, Pos, Rot, export_step, export_stl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sim"))
import frame_parts

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
TURN = {"x": Rot(0, 90, 0), "y": Rot(90, 0, 0), "z": Rot(0, 0, 0)}
PLA = 1.24


def solid(kind, centre, size):
    if kind == "box":
        return Pos(*centre) * Box(*size)
    radius, length, axis = size
    return Pos(*centre) * TURN[axis] * Cylinder(radius, length)


def build(solids):
    """Add and cut in the order written."""
    shape = None
    for op, kind, centre, size, _ in solids:
        piece = solid(kind, centre, size)
        if op == "add":
            shape = piece if shape is None else shape + piece
        else:
            shape = shape - piece
    return shape


def body_places():
    """Where each moving body of the robot is (arm held out in front), from the simulator."""
    import mujoco
    import robot_v3 as bot
    bot.set_parts("prototype")
    model, data = bot.build(arm=bot.arm_angles(0.14, -0.09, 0.06))
    mujoco.mj_forward(model, data)
    base = data.body("base")
    places = {}
    for name in ("base", "head_pan", "head_nod", "arm_pan", "upper", "fore"):
        b = data.body(name)
        quat = b.xquat
        angle = 2 * math.acos(max(-1.0, min(1.0, quat[0])))
        axis = quat[1:] / max(math.sin(angle / 2), 1e-9) if angle > 1e-6 else (0, 0, 1)
        at = (b.xpos - [base.xpos[0], base.xpos[1], 0]) * 1000                 # mm, from the desk under the robot's centre
        places[name] = Location(tuple(at), tuple(axis), math.degrees(angle))
    return places


parts = frame_parts.parts()
made = {}
print(f"{'part':18} {'size x, y, z (mm)':22} {'plastic':>9} {'solid PLA':>10}  pieces")
total = 0.0
for name, spec in parts.items():
    shape = build(spec["solids"])
    made[name] = shape
    box = shape.bounding_box().size
    pieces = len(shape.solids())
    grams = shape.volume / 1000 * PLA
    total += grams
    export_step(shape, os.path.join(OUT, f"frame_{name}.step"))
    export_stl(shape, os.path.join(OUT, f"frame_{name}.stl"))
    print(f"{name:18} {box.X:5.0f} x {box.Y:4.0f} x {box.Z:4.0f}      {shape.volume / 1000:6.1f} cm3 {grams:7.0f} g   {pieces}"
          + ("" if pieces == 1 else "   <-- NOT one piece"))
print(f"{'all 8 parts':18} {'':22} {'':>9} {total:8.0f} g solid; about {total * 0.5:.0f} g printed with light fill")

places = body_places()
everything = []
for name, spec in parts.items():
    piece = made[name].moved(places[spec["body"]])
    piece.label = name
    everything.append(piece)
for name, spec in frame_parts.bought().items():
    piece = build(spec["solids"]).moved(places[spec["body"]])
    piece.label = "bought_" + name
    everything.append(piece)
export_step(Compound(children=everything, label="robot_frame"), os.path.join(OUT, "frame_assembly.step"))
print("wrote", len(parts), "parts (.step + .stl) and frame_assembly.step to", OUT)
