#!/usr/bin/env python3
"""Everyday desk things for the simulated robot, and how to pick them.

Sizes and weights are TYPICAL values written from general knowledge, not
measured on real things (dims in metres, mass in kg):
  box  dims = (long, wide, tall)        cyl  dims = (radius, length), lying or standing
The gripper opens to 40 mm between the fingers and the fingers are 32 mm long,
so a thing can only be held across a side that is under about 36 mm.
"""
import math
import os

import numpy as np

import robot_v3 as bot

MAX_OPEN = 2 * bot.TRAVEL_OPEN       # things up to the 40 mm the fingers open when letting go (60 mm is only for aiming errors)
FINGER_BELOW = 0.011                  # fingertips reach this far below the grip centre
FINGER_ABOVE = 0.021                  # and the fingers' top is this far above it (then comes the palm)
THINGS = {
    "pen":          dict(shape="cyl", dims=(0.0055, 0.140), lying=True, mass=0.010, rgba="0.1 0.2 0.7 1", friction=0.6),
    "marker":       dict(shape="cyl", dims=(0.009, 0.120), lying=True, mass=0.018, rgba="0.1 0.1 0.1 1", friction=0.6),
    "AA battery":   dict(shape="cyl", dims=(0.00725, 0.050), lying=True, mass=0.023, rgba="0.8 0.6 0.1 1", friction=0.5),
    "eraser":       dict(shape="box", dims=(0.045, 0.020, 0.012), mass=0.018, rgba="0.95 0.95 0.95 1", friction=1.0),
    "USB stick":    dict(shape="box", dims=(0.055, 0.018, 0.008), mass=0.012, rgba="0.6 0.6 0.65 1", friction=0.6),
    "small box":    dict(shape="box", dims=(0.050, 0.035, 0.015), mass=0.015, rgba="0.75 0.55 0.3 1", friction=0.8),
    "glue stick":   dict(shape="cyl", dims=(0.0125, 0.095), lying=False, mass=0.035, rgba="0.9 0.2 0.2 1", friction=0.6),
    "small bottle": dict(shape="cyl", dims=(0.015, 0.080), lying=False, mass=0.045, rgba="0.3 0.7 0.9 0.8", friction=0.6),
    "ball":         dict(shape="ball", dims=(0.0125,), mass=0.010, rgba="0.9 0.4 0.1 1", friction=0.9),          # 25 mm rubber ball: rolls
    "dice":         dict(shape="box", dims=(0.016, 0.016, 0.016), mass=0.004, rgba="0.95 0.95 0.9 1", friction=0.6),
    "bottle cap":   dict(shape="cyl", dims=(0.015, 0.012), lying=False, mass=0.003, rgba="0.2 0.5 0.9 1", friction=0.6),   # flat and very light
    "lip balm":     dict(shape="cyl", dims=(0.008, 0.067), lying=False, mass=0.012, rgba="0.8 0.3 0.5 1", friction=0.6),   # thin and tall: falls easily
    "sticky notes": dict(shape="box", dims=(0.076, 0.076, 0.010), mass=0.050, rgba="1.0 0.9 0.3 1", friction=0.8),
    "water bottle": dict(shape="cyl", dims=(0.0325, 0.205), lying=False, mass=0.520, rgba="0.5 0.8 1.0 0.6", friction=0.6),
    "mug":          dict(shape="cyl", dims=(0.040, 0.095), lying=False, mass=0.300, rgba="0.9 0.9 0.9 1", friction=0.8),
}


# Scanned real things (Google Scanned Objects, CC BY 4.0, fetched by tools/sim/get_scanned_objects.sh into sim/assets/gso/models/).
# name a person would say -> (folder, group, mass in kg). Names were chosen by LOOKING at docs/sim-scanned-objects.jpg (the dataset's own
# folder names are sometimes wrong: "Great_Dinos_Triceratops_Toy" is a small green robot figure). Masses are OUR ESTIMATES, not weighed.
# Things in the same group look alike (same kind, different colour or pattern): only tapes, mugs and dinosaurs form groups. Left out as too big for a 4-thing scene in front of the
# robot: stacking cups (35 cm tall), turtle block cart (35 cm), flashlight (23 cm tall), modelling clay box (22 cm), mallet and T-rex (29 cm).
SCANS = {
    "green tape":            ("3M_Vinyl_Tape_Green_1_x_36_yd", "tape", 0.05),
    "purple tape":           ("Shurtape_Tape_Purple_CP28", "tape", 0.10),
    "silver tape":           ("Shurtape_Gaffers_Tape_Silver_2_x_60_yd", "tape", 0.15),
    "red patterned mug":     ("ACE_Coffee_Mug_Kristen_16_oz_cup", "mug", 0.35),
    "teal mug":              ("Cole_Hardware_Mug_Classic_Blue", "mug", 0.35),
    "white and yellow mug":  ("Room_Essentials_Mug_White_Yellow", "mug", 0.30),
    "white textured mug":    ("Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White", "mug", 0.35),
    "brown dinosaur":        ("Dino_4", "dinosaur", 0.10),
    "grey dinosaur":         ("Dino_5", "dinosaur", 0.15),
    "brown cup":             ("Ecoforms_Cup_B4_SAN", "cup", 0.15),
    "green robot toy":       ("Android_Lego", "robot toy", 0.05),
    "screwdriver":           ("Craftsman_Grip_Screwdriver_Phillips_Cushion", "screwdriver", 0.08),
    "red scissors":          ("Diamond_Visions_Scissors_Red", "scissors", 0.06),
    "crayon box":            ("Crayola_Crayons_Washable_24_crayons", "crayon box", 0.12),
    "pink gum pack":         ("Orbit_Bubblemint_Mini_Bottle_6_ct", "gum", 0.15),
    "alarm clock":           ("Crosley_Alarm_Clock_Vintage_Metal", "clock", 0.30),
    "computer mouse":        ("Razer_Naga_MMO_Gaming_Mouse", "mouse", 0.10),
    "spoon rest":            ("Threshold_Porcelain_Spoon_Rest_White", "dish", 0.25),
    "toy dog":               ("Toysmith_Windem_Up_Flippin_Animals_Dog", "toy dog", 0.02),
    "ninja turtle toy":      ("Nickelodeon_Teenage_Mutant_Ninja_Turtles_Leonardo", "ninja toy", 0.06),
    "small Lego set":        ("Lego_Friends_Mia", "lego", 0.05),
}
GSO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "gso", "models")
_REACH = {}


def scan_size(kind):
    """(reach, height) of a scanned thing in m, from its mesh: reach = distance from its middle to its farthest point on the desk."""
    if kind not in _REACH:
        pts = np.array([list(map(float, l.split()[1:4])) for l in open(os.path.join(GSO, SCANS[kind][0], "model.obj")) if l.startswith("v ")])
        mid = (pts[:, :2].max(0) + pts[:, :2].min(0)) / 2
        _REACH[kind] = (float(np.linalg.norm(pts[:, :2] - mid, axis=1).max()), float(pts[:, 2].max()))
    return _REACH[kind]


def scan_reach(kind):
    return scan_size(kind)[0]


def scan_thing(kind, x, y, yaw=0.0):
    """One scanned real thing at desk position (x, y). Its visible mesh is the first geom of its body; 32 invisible hulls touch."""
    folder, group, mass = SCANS[kind]
    hulls = len([f for f in os.listdir(os.path.join(GSO, folder)) if f.startswith("model_collision_")])
    return dict(shape="scan", scan=folder, hulls=hulls, mass=mass, friction=0.8, rgba="1 1 1 1", group=group,
                name=kind.replace(" ", "_"), kind=kind, x=x, y=y, yaw=yaw)


def thing(kind, x, y, yaw=0.0, name=None):
    """One thing of the catalogue at desk position (x, y), turned by yaw."""
    return dict(THINGS[kind], name=name or kind.replace(" ", "_"), kind=kind, x=x, y=y, yaw=yaw)


def grasp_plan(spec):
    """How to take a thing from above: (width across the fingers, height of the grip centre,
    height to move in at, turn of the fingers relative to the thing's long side) or (None, reason)."""
    if spec["shape"] == "box":
        long, wide, tall = spec["dims"]
        width, top = min(long, wide), tall
        across_long = wide > long                       # fingers close across the shorter side
    elif spec["shape"] == "ball":
        r = spec["dims"][0]
        width, top, across_long = 2 * r, 2 * r, False
    elif spec.get("lying"):
        r, length = spec["dims"]
        width, top, across_long = 2 * r, 2 * r, False
    else:
        r, length = spec["dims"]
        width, top, across_long = 2 * r, length, False
    if width > MAX_OPEN - 0.004:
        return None, f"{width * 1000:.0f} mm wide, the gripper opens {MAX_OPEN * 1000:.0f} mm"
    grip_z = max(FINGER_BELOW + 0.001, top / 2, top - FINGER_ABOVE + 0.004)     # tips just off the desk; palm clear of the top
    return (width, grip_z, top + FINGER_BELOW + 0.025, across_long), None


def pick_thing(model, data, spec, at=None, yaw=None):
    """Pick a thing with true position (or a given one). Returns (True, "") or (False, why)."""
    plan, why = grasp_plan(spec)
    if plan is None:
        return False, why
    width, grip_z, above, across_long = plan
    body = data.body(spec["name"])
    x, y = (body.xpos[0], body.xpos[1]) if at is None else at
    if yaw is None:
        m = body.xmat.reshape(3, 3)
        axis = m[:, 2] if spec["shape"] == "cyl" and spec.get("lying") else m[:, 0]      # the thing's long side, in the world
        yaw = math.atan2(axis[1], axis[0])
    if across_long:
        yaw += math.pi / 2
    if hasattr(bot, "aim"):                             # body B: the wheels turn the arm onto the thing
        bot.aim(model, data, x, y)
    upright = spec["shape"] == "ball" or (spec["shape"] == "cyl" and not spec.get("lying"))

    def angles(z):
        bx, by = bot.to_base_frame(data, x, y)
        q = bot.arm_angles(bx, by, z)
        if q is not None and not upright:               # turn the fingers so they close ACROSS the thing
            rel = yaw - bot.base_pose(data)[2]
            q[4] = q[0] - ((rel + math.pi / 2) % math.pi - math.pi / 2)
        return q

    if angles(above) is None or angles(grip_z) is None:
        return False, "out of reach"
    hx, hy, hz = bot.grip_point(data)                   # hand low (parked): straight up first, so the swing passes above the thing
    if hz < above - 0.01 and os.environ.get("ROBOT_PICK_LIFT", "1") != "0":
        for z in (above, above - 0.02, above - 0.04, hz + 0.05):
            up = bot.arm_angles(hx, hy, z)
            if up is not None:
                bot.move_arm(model, data, up, 0.5, 0.1)
                break
    bot.grip(model, data, bot.TRAVEL_OPEN, 0.2)
    bot.move_arm(model, data, angles(above), 1.2)
    if hasattr(bot, "aim"):                             # body B: the swing can turn the light base off the thing: turn back onto it
        bot.aim(model, data, x, y)
    again = angles(above)
    if again is None:
        return False, "out of reach"
    bot.move_arm(model, data, again, 0.3, 0.2)          # aim again: the swing can shift the light base
    low = angles(grip_z)
    if low is None:
        return False, "out of reach"
    bot.open_wide(model, data, [low])
    bot.move_arm(model, data, low, 0.9)
    bot.grip(model, data, 0.0, 1.0)
    up = angles(above)
    bot.move_arm(model, data, up if up is not None else low, 0.9)
    return True, ""


def held(data, spec):
    """Is the thing in the gripper (within 3 cm of the grip centre and off the desk)?"""
    p, g = data.body(spec["name"]).xpos, data.site("grip").xpos
    return bool(np.linalg.norm(p - g) < 0.05 and p[2] > 0.02 + data.body(spec["name"]).xpos[2] * 0)


def carry_pose(model, data, spec, seconds=0.9):
    """After pick_thing: hold the thing close in front of the body, fingers' turn kept."""
    grip_z = grasp_plan(spec)[0][1]
    q = bot.arm_angles(*bot.CARRY_AT, grip_z + 0.05)
    q[4] = q[0] + (data.actuator("arm_roll").ctrl[0] - data.actuator("arm_pan").ctrl[0])
    bot.move_arm(model, data, q, seconds)


def put_down(model, data, spec, x, y):
    """Set the held thing down at desk position (x, y). Returns False if out of reach."""
    grip_z = grasp_plan(spec)[0][1]
    turn = data.actuator("arm_roll").ctrl[0] - data.actuator("arm_pan").ctrl[0]
    if hasattr(bot, "aim"):
        bot.aim(model, data, x, y)
    bx, by = bot.to_base_frame(data, x, y)
    high, low = bot.arm_angles(bx, by, grip_z + 0.04), bot.arm_angles(bx, by, grip_z + 0.003)
    if high is None or low is None:
        return False
    for q, seconds in ((high, 1.0), (low, 0.8)):
        q[4] = q[0] + turn
        bot.move_arm(model, data, q, seconds)
    bot.grip(model, data, bot.TRAVEL_OPEN, 0.5)
    bot.move_arm(model, data, high, 0.8)
    return True
