#!/usr/bin/env python3
"""The rotate-and-tilt phone head as printable parts (first version).

  .venv/bin/python cad/head.py

Writes cad/out/head_base, head_yoke and head_cradle as .step (for CAD
programs) and .stl (for printing and for the simulator), and prints each
part's size and how much plastic it needs. Sizes come from cad/head_params.py.

Three parts:
  base    a round foot with a pocket that holds the pan servo, shaft up
  yoke    a turntable that screws onto the pan servo's horn, with two
          uprights; the tilt servo sits in a pocket on the outside of the
          left upright, its shaft pointing through the upright
  cradle  a tray for the phone that hangs between the uprights on the tilt
          axis, which passes through the phone's centre; open at the top
          corner so the lens is not covered
Each part is drawn in the same frame the simulator uses for it (millimetres):
base: origin on the desk under the pan axis; yoke: origin at the turntable's
underside on the pan axis; cradle: origin at the phone's centre, x = the way
the lens looks, z up.
NOT checked on a real print: screw holes for the servo horns are placeholders.
"""
import os
import sys

from build123d import Box, Cylinder, Pos, Rot, export_step, export_stl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from head_params import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)


def servo_pocket(depth):
    """Open-topped box that the servo body drops into, shaft axis along +z at
    x = y = 0, floor at z = 0. Returns (walls, hole to cut)."""
    inner = Pos(-SERVO_AXIS_OFFSET, 0, depth / 2) * Box(SERVO_L + 2 * FIT, SERVO_W + 2 * FIT, depth)
    outer = Pos(-SERVO_AXIS_OFFSET, 0, depth / 2) * Box(SERVO_L + 2 * (FIT + WALL), SERVO_W + 2 * (FIT + WALL), depth)
    return outer, inner


def horn_holes(length):
    """Four screw holes on a circle plus a centre hole, along z (placeholder pattern)."""
    holes = Cylinder(3.2, length)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        holes += Pos(dx * HORN_SCREW_CIRCLE_D / 2, dy * HORN_SCREW_CIRCLE_D / 2, 0) * Cylinder(HORN_SCREW_D / 2, length)
    return holes


# ---- base: foot + pan servo pocket (pocket walls go up 60% of the servo body)
pocket_h = SERVO_BODY * 0.6
walls, hole = servo_pocket(pocket_h)
base = Pos(0, 0, BASE_T / 2) * Cylinder(BASE_D / 2, BASE_T)
base += Pos(-SERVO_AXIS_OFFSET, 0, (SERVO_FLOOR + BASE_T) / 2) * Box(
    SERVO_L + 2 * (FIT + WALL), SERVO_W + 2 * (FIT + WALL), SERVO_FLOOR - BASE_T)        # raised floor
base += Pos(0, 0, SERVO_FLOOR) * walls
base -= Pos(0, 0, SERVO_FLOOR) * hole
base -= Pos(0, 0, SERVO_FLOOR - (SERVO_BACK_BOSS + 1) / 2) * Cylinder(7, SERVO_BACK_BOSS + 1)   # room for the idle boss
base -= Pos(-SERVO_AXIS_OFFSET - SERVO_L / 2 - WALL, 0, SERVO_FLOOR + pocket_h / 2 + 4) * Box(2 * WALL + 2, 8, pocket_h)  # cable slot

# ---- yoke: turntable + two uprights + tilt servo pocket on the left upright
up_h = TILT_ABOVE_TURNTABLE + 14
half_gap = UPRIGHT_GAP / 2
yoke = Pos(0, 0, TURNTABLE_T / 2) * Cylinder(TURNTABLE_D / 2, TURNTABLE_T)
yoke += Pos(0, 0, TURNTABLE_T / 2) * Box(24, UPRIGHT_GAP + 2 * WALL + 2, TURNTABLE_T)            # cross bar under the uprights
for side in (1, -1):
    yoke += Pos(0, side * (half_gap + WALL / 2 + 1), up_h / 2) * Box(24, WALL + 2, up_h)
yoke -= Pos(0, 0, TURNTABLE_T / 2) * horn_holes(TURNTABLE_T + 1)
# Tilt servo: shaft along -y (pointing inward through the left upright).
t_walls, t_hole = servo_pocket(SERVO_BODY * 0.7)
servo_face = half_gap + WALL + 2 + (SERVO_HORN_FACE - SERVO_BODY / 2)      # servo body's inner face, y
turn = Pos(0, servo_face + SERVO_BODY, TILT_ABOVE_TURNTABLE) * Rot(90, 0, 0)   # pocket floor away from the phone, shaft towards it
yoke += turn * t_walls
yoke -= turn * t_hole
yoke -= Pos(0, half_gap + WALL / 2 + 1, TILT_ABOVE_TURNTABLE) * Rot(90, 0, 0) * Cylinder(SERVO_HORN_D / 2 + 1, WALL + 4)   # horn passes through
yoke -= Pos(0, -(half_gap + WALL / 2 + 1), TILT_ABOVE_TURNTABLE) * Rot(90, 0, 0) * Cylinder(4.1, WALL + 4)               # pivot pin hole

# ---- cradle: tray for the phone, tabs on the tilt axis
tray_h = 96.0                                   # covers the phone from 70 mm below its centre to 26 mm above
tray_z = -70 + tray_h / 2
cradle = Pos(-(PHONE_T / 2 + FIT + WALL / 2), 0, tray_z) * Box(WALL, CRADLE_OUTER_W, tray_h)          # plate behind the screen side
for side in (1, -1):
    cradle += Pos(0, side * (PHONE_W / 2 + FIT + WALL / 2), tray_z) * Box(PHONE_T + 2 * FIT + 2 * WALL, WALL, tray_h)   # side walls
    cradle += Pos(PHONE_T / 2 + FIT + WALL / 2, side * (PHONE_W / 2 - 4), tray_z) * Box(WALL, 8 + 2 * FIT + 2 * WALL, tray_h)  # front lips
cradle += Pos(0, 0, -PHONE_H / 2 - FIT - WALL / 2) * Box(PHONE_T + 2 * FIT + 2 * WALL, CRADLE_OUTER_W, WALL)  # bottom shelf
for side in (1, -1):                                                                                   # legs from the shelf up to the tray
    cradle += Pos(0, side * (PHONE_W / 2 + FIT + WALL / 2), (-PHONE_H / 2 - FIT - 70) / 2) * Box(
        PHONE_T + 2 * FIT + 2 * WALL, WALL, PHONE_H / 2 + FIT - 70 + 0.01)
cradle -= Box(PHONE_T + 2 * FIT, PHONE_W + 2 * FIT, PHONE_H + 2 * FIT)                                 # the phone itself
cradle += Pos(0, CRADLE_OUTER_W / 2 + 1.0, 0) * Rot(90, 0, 0) * Cylinder(SERVO_HORN_D / 2 + 2, 2.0)   # horn disc (left)
cradle -= Pos(0, CRADLE_OUTER_W / 2 + 0.5, 0) * Rot(90, 0, 0) * horn_holes(WALL + 4)
cradle += Pos(0, -CRADLE_OUTER_W / 2 - CRADLE_GAP - (WALL + 2) / 2, 0) * Rot(90, 0, 0) * Cylinder(3.9, CRADLE_GAP * 2 + WALL + 2)   # pivot pin (right)

print(f"{'part':8} {'size x, y, z (mm)':>24} {'plastic cm3':>12} {'solid PLA g':>12}")
total = 0
for name, part in (("base", base), ("yoke", yoke), ("cradle", cradle)):
    box = part.bounding_box()
    grams = part.volume / 1000 * 1.24
    total += grams
    print(f"{name:8} {f'{box.size.X:.0f} x {box.size.Y:.0f} x {box.size.Z:.0f}':>24} {part.volume / 1000:>12.1f} {grams:>12.0f}")
    export_step(part, os.path.join(OUT, f"head_{name}.step"))
    export_stl(part, os.path.join(OUT, f"head_{name}.stl"))
print(f"all three printed solid: {total:.0f} g (less with normal infill); phone {PHONE_MASS_G} g; two servos about 110 g")
print(f"heights above the desk: turntable {PAN_HORN_HEIGHT:.1f} mm, tilt axis {TILT_AXIS_HEIGHT:.1f} mm, "
      f"lens {TILT_AXIS_HEIGHT + LENS_UP:.1f} mm with the phone upright")
print("files in", OUT)
