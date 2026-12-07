#!/usr/bin/env python3
"""Concept v3 as a MOVING simulator model (MuJoCo): a small two-wheel base,
a phone head that turns and nods, and one small arm with real joints.

  import robot_v3 as bot
  model, data = bot.build(blocks)

Front of the robot = +x. All sizes and weights are estimates (see MASS below);
nothing here has been checked against real parts.

Joints and motors (ctrl index):
  0,1  wheel_l, wheel_r   speed motors (rad/s), N20-like torque limit
  2,3  head_pan, head_nod position motors (nod positive = forward/down)
  4..8 arm_pan, arm_lift, arm_elbow, arm_wrist, arm_roll   position motors
  9    grip               finger opening, 0 = closed, 0.02 = open
Arm zero pose = stretched straight forward and level; positive lift, elbow and
wrist angles bend downwards.
"""
import math
import os
import sys

import mujoco
import numpy as np

if os.environ.get("ROBOT_BODY") == "B":       # ROBOT_BODY=B: every script that imports robot_v3 gets body B (sim/robot_b.py)
    import robot_b
    sys.modules[__name__] = robot_b
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build", "sim")
ROOM = os.environ.get("ROBOT_SCENE") == "room"       # draw scenes in the photographed room (sim/render_real.py)

sys.path.insert(0, os.path.join(ROOT, "cad"))
import frame_parts as fp                    # ONE source of truth for the body's sizes (mm): the simulator reads them from there
WHEEL_R, WHEEL_Y = fp.WHEEL_D / 2000, fp.WHEEL_Y / 1000      # 43 mm wheels, 120 mm apart
CASTER_X = 0.048
HEAD_AT = (fp.HEAD_XY[0] / 1000, fp.HEAD_XY[1] / 1000, fp.HEAD_HORN_Z / 1000)   # head-turn servo's horn face
LENS = (0.006, 0.016, 0.146)                # main camera, from the hinge (phone upright)
SHOULDER = (fp.SHOULDER_XY[0] / 1000, fp.SHOULDER_XY[1] / 1000, fp.SHOULDER_Z / 1000)   # lift axis of the (right) arm
REACH = (0.13, -SHOULDER[1])                # where a thing should end up for the arm: ahead of the centre, straight ahead of the shoulder
CARRY_AT = (0.11, SHOULDER[1])              # where a carried thing is held (base frame x, y): in front of the shoulder
L1, L2, HAND = 0.090, 0.090, 0.045          # upper arm, forearm, wrist to grip centre
TRAVEL_OPEN = 0.020                         # fingers while the arm travels and when letting go: 40 mm
GRIP_OPEN = 0.030                           # each finger: 60 mm between the fingers (was 40; stress test 2026-12-05)
PHONE_W, PHONE_H, FOVY = 960, 1280, 69      # phone picture (upright) as in test_side_view
# Estimated weights in kg. Base = shell + battery + boards + two N20 motors.
MASS = {"base": 0.350, "wheel": 0.010, "head_mount": 0.050, "phone": 0.199,
        "arm_pan": 0.025, "upper": 0.035, "fore": 0.035, "wrist": 0.022, "hand": 0.035,
        "finger": 0.004}
WHEEL_TORQUE = 0.05                         # N.m, a low guess for a 100:1 N20 motor
ARM_TORQUE = 1.0                            # generous on purpose: needed torque is measured
LIMITS = {"arm_pan": (-2.0, 2.0), "arm_lift": (-2.1, 0.6), "arm_elbow": (0.0, 2.7),
          "arm_wrist": (-1.9, 1.9), "arm_roll": (-3.2, 3.2)}
ARM = ["arm_pan", "arm_lift", "arm_elbow", "arm_wrist", "arm_roll"]
COLOURS = {"red": "0.75 0.12 0.12 1", "blue": "0.12 0.25 0.75 1", "green": "0.12 0.5 0.18 1",
           "yellow": "0.85 0.72 0.1 1"}
white, dark, grey = "0.94 0.94 0.96 1", "0.07 0.07 0.09 1", "0.62 0.62 0.66 1"
blue, titan, orange = "0.25 0.62 0.98 1", "0.74 0.73 0.70 1", "0.98 0.55 0.15 1"
NOD_BACK = -1.1                             # head may nod this far BACKWARD (rad): turned half round, the front camera then looks down at the desk. Was -0.5
FRONT_FOVY = 73                             # front camera, upright picture: 73.4 x 58.4 deg measured on the phone (ARKit face mode, 2026-12-05)
PERSON = {"at": None}                       # (x, y, z) of the person's face, or None for no person in the scene


def set_person(at):
    """Put a person's head in the scene (before build). at = (x, y, z) of the face, world."""
    PERSON["at"] = None if at is None else tuple(at)


def _person_xml():
    if PERSON["at"] is None:
        return ""
    x, y, z = PERSON["at"]
    face = math.atan2(-y, -x)                # the person looks at the robot's starting place
    off = 'contype="0" conaffinity="0" mass="0"'
    return f"""
    <body name="person" mocap="true" pos="{x} {y} {z}" euler="0 0 {face}">
      <geom type="ellipsoid" size="0.075 0.070 0.095" rgba="0.87 0.68 0.55 1" {off}/>
      <geom type="sphere" pos="0.066 0.028 0.018" size="0.012" rgba="0.1 0.1 0.12 1" {off}/>
      <geom type="sphere" pos="0.066 -0.028 0.018" size="0.012" rgba="0.1 0.1 0.12 1" {off}/>
      <geom type="ellipsoid" pos="0 0 0.06" size="0.079 0.074 0.06" rgba="0.15 0.12 0.10 1" {off}/>
      <geom type="box" pos="-0.02 0 -0.17" size="0.07 0.17 0.05" rgba="0.25 0.40 0.62 1" {off}/>
    </body>"""


STEP_HOOK = None                            # function(model, data) called every step (videos)
# Two design choices that can be switched, to compare them by measurement:
#   hinge:  "foot"   = nod hinge under the phone (as drawn in concept v3)
#           "middle" = phone in a yoke, nod axis through the phone's middle
#   wheels: "middle" = wheels at the sides, a ball caster front and back (as drawn)
#           "back"   = wheels moved back, two ball casters at the front corners
DESIGN = {"hinge": "middle", "wheels": "back"}
PHONE_MID = 0.0828                          # phone's middle above its foot hinge
YOKE_UP = fp.NOD_UP / 1000                  # nod axis above the head-turn horn face
WHEEL_BACK = -fp.WHEEL_X / 1000             # drive axle behind the centre (0: under the middle)
CASTER_FRONT = (fp.CASTERS[0][0] / 1000, abs(fp.CASTERS[0][1]) / 1000)   # two front ball casters (x ahead, +-y)
CASTER_LAYOUT = "two_front"                 # "two_front": two ball casters ahead + rear skid; "diamond": one caster ahead in the middle, one behind (no skid)
CASTER_R = 0.008                            # front ball caster radius (16 mm ball); its centre sits CASTER_R above the floor
SKID_BACK = -fp.SKID[0] / 1000              # rear anti-tip skid (a screw head 1 mm above the desk), behind the centre
BATTERY_KG = 0.115                          # of the prototype base's 0.300 kg; the rest of the base is taken as centred
BASE_FWD = BATTERY_KG * fp.BATTERY_X / 1000 / 0.300      # where the prototype base's weight sits, from the battery's place
BASE_LEFT = BATTERY_KG * fp.BATTERY_Y / 1000 / 0.300


def set_design(hinge=None, wheels=None):
    if hinge:
        DESIGN["hinge"] = hinge
    if wheels:
        DESIGN["wheels"] = wheels


PARTS = {"kind": "concept"}
CONCEPT_MASS = dict(MASS)
# Weights with the parts on the shopping list (kg). ST3215 servo 65 g assumed
# (55-69 g in listings), SCS0009 14 g assumed (weight not found), battery
# 115 g (listing), board + regulator + plates + motors by estimate.
PROTOTYPE_MASS = {"base": 0.300, "wheel": 0.010, "head_mount": 0.150, "phone": 0.199,
                  "arm_pan": 0.140, "upper": 0.080, "fore": 0.030, "wrist": 0.020, "hand": 0.040,
                  "finger": 0.004}
SMALL_SERVO_TORQUE = 0.2                    # SCS0009 stall 0.23 N.m (wrist, gripper rotation)
steel, board_green, servo_black, batt = "0.55 0.57 0.6 1", "0.1 0.45 0.25 1", "0.12 0.12 0.14 1", "0.95 0.5 0.1 1"


def set_parts(kind):
    """"concept": the smooth drawing with estimated weights.
    "prototype": the parts on the shopping list (ST3215 and SCS0009 servos,
    Waveshare driver board, 2S battery, flat plates), with their weights and
    the small servos' strength limit; looks are boxes of the real sizes."""
    PARTS["kind"] = kind
    MASS.update(PROTOTYPE_MASS if kind == "prototype" else CONCEPT_MASS)


printed, servo_look = "0.86 0.86 0.9 1", "0.13 0.13 0.15 1"
FRAME_NAMES = {"plate_low": "p_plate_low", "plate_top": "p_plate_top", "battery": "p_battery", "board": "p_board",
               "motor_l": "p_motor_l", "motor_r": "p_motor_r", "servo_headturn": "p_servo_headturn",
               "servo_armturn": "p_servo_armturn", "servo_nod": "p_servo_nod", "servo_lift": "p_servo_lift",
               "servo_elbow": "p_servo_elbow", "servo_wrist": "p_servo_wrist"}
FRAME_COLOURS = {"battery": batt, "board": board_green, "motor_l": steel, "motor_r": steel}


def frame_geoms(body):
    """The frame's printed and bought solids that ride on simulator body `body`
    (from cad/frame_parts.py; holes are not shown). Looks only: no weight, no contact.
    Names: f_<part>_<n>; the first solid of a part in FRAME_NAMES gets that name."""
    import frame_parts
    out = ""
    for kind, group in (("printed", frame_parts.parts()), ("bought", frame_parts.bought())):
        for part, spec in group.items():
            if spec["body"] != body or part == "phone":
                continue
            colour = printed if kind == "printed" else FRAME_COLOURS.get(part, steel if part.startswith("post") else servo_look)
            n = 0
            for op, shape, c, size, flags in spec["solids"]:
                if op != "add" or flags == "nosim":
                    continue
                name = FRAME_NAMES[part] if n == 0 and part in FRAME_NAMES else f"f_{part}_{n}"
                n += 1
                pos = f'pos="{c[0] / 1000} {c[1] / 1000} {c[2] / 1000}"'
                if shape == "box":
                    out += f'<geom name="{name}" type="box" {pos} size="{size[0] / 2000} {size[1] / 2000} {size[2] / 2000}" '
                else:
                    turn = {"z": "", "y": ' euler="1.5708 0 0"', "x": ' euler="0 1.5708 0"'}[size[2]]
                    out += f'<geom name="{name}" type="cylinder" {pos} size="{size[0] / 1000} {size[1] / 2000}"{turn} '
                out += f'rgba="{colour}" contype="0" conaffinity="0" mass="0"/>\n'
    return out


def _box(pos, size, colour, euler=None, name=None):
    e = f' euler="{euler}"' if euler else ""
    if name:
        e += f' name="{name}"'
    return (f'<geom type="box" pos="{pos[0]} {pos[1]} {pos[2]}" size="{size[0] / 2} {size[1] / 2} {size[2] / 2}"{e} '
            f'rgba="{colour}" contype="0" conaffinity="0" mass="0"/>')


ST = (0.045, 0.025, 0.033)                  # ST3215 body: length, width, height
SC = (0.023, 0.012, 0.025)                  # SCS0009 body


def support_points():
    """Where the robot touches the desk (base frame), in order round the outline."""
    if DESIGN["wheels"] == "back" and CASTER_LAYOUT == "diamond":
        return [(CASTER_FRONT[0], 0.0), (-WHEEL_BACK, WHEEL_Y), (-SKID_BACK, 0.0), (-WHEEL_BACK, -WHEEL_Y)]
    if DESIGN["wheels"] == "back":
        return [(CASTER_FRONT[0], CASTER_FRONT[1]), (-WHEEL_BACK, WHEEL_Y), (-WHEEL_BACK, -WHEEL_Y),
                (CASTER_FRONT[0], -CASTER_FRONT[1])]
    return [(CASTER_X, 0.0), (0.0, WHEEL_Y), (-CASTER_X, 0.0), (0.0, -WHEEL_Y)]


def _head_xml(vis):
    mid = DESIGN["hinge"] == "middle"
    dz = -PHONE_MID if mid else 0.0             # phone parts are written relative to the foot hinge
    up = YOKE_UP if mid else 0.008
    phone = f"""
          <geom name="phone" type="box" pos="0 0 {0.0828 + dz}" size="0.0041 0.0357 0.0748" mass="{MASS['phone']}" rgba="{titan}" contype="0" conaffinity="0"/>
          <geom type="box" pos="-0.0043 0 {0.0828 + dz}" size="0.0004 0.0335 0.0725" rgba="{dark}" {vis}/>
          <geom type="ellipsoid" pos="-0.0049 0.014 {0.097 + dz}" size="0.0004 0.0075 0.013" rgba="{blue}" {vis}/>
          <geom type="ellipsoid" pos="-0.0049 -0.014 {0.097 + dz}" size="0.0004 0.0075 0.013" rgba="{blue}" {vis}/>
          <geom type="box" pos="0.0046 0.016 {0.138 + dz}" size="0.0012 0.0165 0.0165" rgba="{dark}" {vis}/>
          <camera name="phone" pos="{LENS[0]} {LENS[1]} {LENS[2] - 0.008 + dz}" xyaxes="0 -1 0 0 0 1" fovy="{FOVY}"/>
          <camera name="front" pos="-0.0046 0 {0.150 + dz}" xyaxes="0 1 0 0 0 1" fovy="{FRONT_FOVY}"/>"""
    half = MASS['head_mount'] / 2
    if mid:
        fixed = f"""
        <geom type="box" pos="0 0 0.002" size="0.014 0.046 0.002" mass="{half}" rgba="{grey}" contype="0" conaffinity="0"/>
        <geom type="box" pos="0 0.0425 {up / 2 + 0.004}" size="0.008 0.003 {up / 2 + 0.004}" rgba="{grey}" {vis}/>
        <geom type="box" pos="0 -0.0425 {up / 2 + 0.004}" size="0.008 0.003 {up / 2 + 0.004}" rgba="{grey}" {vis}/>"""
        moving = f"""
          <geom type="box" pos="0.0065 0 0" size="0.0025 0.0395 0.012" mass="{half}" rgba="{white}" contype="0" conaffinity="0"/>
          <geom name="p_mount" type="cylinder" pos="0.0075 0 0" size="0.026 0.003" euler="0 1.5708 0" rgba="{white}" {vis}/>"""
        if PARTS["kind"] == "prototype":                # the real frame shapes instead of the sketch
            fixed = f'''
        <geom type="box" pos="0 0 0.002" size="0.014 0.046 0.002" mass="{half}" rgba="0 0 0 0" contype="0" conaffinity="0"/>
        {frame_geoms("head_pan")}'''
            moving = f'''
          <geom type="box" pos="0.0065 0 0" size="0.0025 0.0395 0.012" mass="{half}" rgba="0 0 0 0" contype="0" conaffinity="0"/>
          <geom name="p_mount" type="cylinder" pos="0.0095 0 0" size="0.026 0.001" euler="0 1.5708 0" rgba="{white}" {vis}/>
          {frame_geoms("head_nod")}'''
    else:
        fixed = f"""
        <geom type="box" pos="0 0 0.004" size="0.013 0.026 0.004" mass="{half}" rgba="{grey}" contype="0" conaffinity="0"/>"""
        moving = f"""
          <geom type="box" pos="0.0085 0 0.042" size="0.003 0.009 0.040" mass="{half}" rgba="{grey}" contype="0" conaffinity="0"/>
          <geom type="cylinder" pos="0.0085 0 0.078" size="0.028 0.003" euler="0 1.5708 0" rgba="{white}" {vis}/>"""
    return f"""
      <body name="head_pan" pos="{HEAD_AT[0]} {HEAD_AT[1]} {HEAD_AT[2]}">
        <joint name="head_pan" axis="0 0 1" range="-3.3 3.3"/>{fixed}
        <body name="head_nod" pos="0 0 {up}">
          <joint name="head_nod" axis="0 1 0" range="{NOD_BACK} 1.5"/>{moving}{phone}
        </body>
      </body>"""


def _blocks_xml(blocks):
    """Loose things on the desk. A plain block: name, colour, x, y (+ size = half side, mass).
    Any other thing (see sim/objects.py): shape "box" with dims (long, wide, tall) in m, or
    "cyl" with dims (radius, length) and lying True/False, or "ball" with dims (radius,); yaw (rad, turn about the upright
    axis), mass (kg), rgba, friction."""
    out = ""
    for b in blocks:
        colour = b.get("rgba") or COLOURS[b["colour"]]
        mass, yaw = b.get("mass", 0.020), b.get("yaw", 0.0)
        fr = b.get("friction", 1.2)
        common = f'mass="{mass}" rgba="{colour}" contype="1" conaffinity="1" condim="4" friction="{fr} 0.01 0.0001"'
        shape = b.get("shape")
        if shape == "box":
            lx, ly, lz = b["dims"]
            z, quat = lz / 2, (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
            geom = f'<geom type="box" size="{lx / 2} {ly / 2} {lz / 2}" {common}/>'
        elif shape == "cyl":
            r, length = b["dims"]
            if b.get("lying"):
                c, s_ = math.cos(yaw / 2), math.sin(yaw / 2)        # axis along x, then turned by yaw about z
                h = math.sqrt(0.5)
                z, quat = r, (c * h, -s_ * h, c * h, s_ * h)
            else:
                z, quat = length / 2, (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
            # round things get rolling friction (condim 6), or a knocked-over bottle rolls for ever
            geom = f'<geom type="cylinder" size="{r} {length / 2}" {common.replace('condim="4"', 'condim="6"').replace("0.01 0.0001", "0.01 0.003")}/>'
        elif shape == "scan":
            # a scanned real thing (sim/assets/gso, see sim/objects.py SCANS): its picture-perfect mesh for looks, its hulls for touching
            key, hulls = b["name"], b["hulls"]
            each = f'mass="{mass / hulls}" contype="1" conaffinity="1" condim="4" friction="{fr} 0.01 0.0001" group="3" rgba="0 0 0 0"'
            z, quat = 0.001, (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
            geom = (f'<geom type="mesh" mesh="{key}" material="{key}" contype="0" conaffinity="0" mass="0"/>'
                    + "".join(f'<geom type="mesh" mesh="{key}_c{i}" {each}/>' for i in range(hulls)))
        elif shape == "ball":
            z, quat = b["dims"][0], (1, 0, 0, 0)
            geom = f'<geom type="sphere" size="{b["dims"][0]}" {common.replace('condim="4"', 'condim="6"').replace("0.01 0.0001", "0.01 0.003")}/>'
        else:
            s_ = b.get("size", 0.0125)
            z, quat = s_, (1, 0, 0, 0)
            geom = f'<geom type="box" size="{s_} {s_} {s_}" {common}/>'
        out += f"""
    <body name="{b['name']}" pos="{b['x']} {b['y']} {z}" quat="{quat[0]} {quat[1]} {quat[2]} {quat[3]}">
      <freejoint/>
      {geom}
    </body>"""
    return out


def _scan_assets(blocks):
    """Meshes and surface pictures of the scanned things in this scene (one set per thing, named after it)."""
    out = ""
    for b in blocks:
        if b.get("shape") != "scan":
            continue
        folder, key = os.path.join(ROOT, "sim", "assets", "gso", "models", b["scan"]), b["name"]
        out += (f'<texture name="{key}" type="2d" file="{folder}/texture.png"/><material name="{key}" texture="{key}"/>'
                f'<mesh name="{key}" file="{folder}/model.obj"/>'
                + "".join(f'<mesh name="{key}_c{i}" file="{folder}/model_collision_{i}.obj"/>' for i in range(b["hulls"])))
    return out


def xml(blocks=(), payload=0.0):
    """payload: extra kg fixed at the grip centre (for tipping and torque tests)."""
    vis = 'contype="0" conaffinity="0" mass="0"'
    hit = 'contype="0" conaffinity="1"'
    load = (f'<geom type="sphere" pos="{HAND} 0 0" size="0.008" mass="{payload}" rgba="{orange}" '
            f'contype="0" conaffinity="0"/>') if payload else ""
    back = DESIGN["wheels"] == "back"
    wx = -WHEEL_BACK if back else 0.0
    diamond = back and CASTER_LAYOUT == "diamond"
    spots = ([("caster_f", CASTER_FRONT[0], 0.0), ("caster_b", -SKID_BACK, 0.0)] if diamond      # caster_b = the rear one here
             else [("caster_f", CASTER_FRONT[0], CASTER_FRONT[1]), ("caster_b", CASTER_FRONT[0], -CASTER_FRONT[1])] if back
             else [("caster_f", CASTER_X, 0.0), ("caster_b", -CASTER_X, 0.0)])
    # priority=1: the caster's own (near zero) friction is used, so it slides like a ball caster
    casters = "".join(f'''
      <geom name="{n}" type="sphere" pos="{x} {y} {CASTER_R}" size="{CASTER_R}" rgba="{grey}" mass="0.003" {hit}
            condim="3" priority="1" friction="0.02 0.001 0.0001"/>''' for n, x, y in spots)
    proto = PARTS["kind"] == "prototype"
    # weight of the base, low: the prototype's follows the battery's place in the CAD; the concept's sits just ahead of the axle
    base_x = BASE_FWD if proto else 0.0 if back else -0.012
    if proto:
        base_looks = (frame_geoms("base")
                      + _box((0.045, -0.030, 0.0205), (0.030, 0.017, 0.008), "0.2 0.3 0.8 1", name="p_regulator")    # 5 V regulator
                      + _box((-0.050, 0.0, 0.0215), (0.025, 0.040, 0.010), "0.8 0.1 0.1 1", name="p_buzzer"))      # low-battery buzzer
        arm_pan_looks, lift_looks, elbow_looks, wrist_looks = frame_geoms("arm_pan"), frame_geoms("upper"), "", frame_geoms("fore")
        hand_looks = (_box((0.004, 0, 0.012), (SC[0], SC[1], SC[2]), servo_black, name="p_servo_roll")
                      + _box((0.010, 0.016, -0.004), (SC[0], SC[1], SC[2]), servo_black, name="p_servo_grip"))
        small = SMALL_SERVO_TORQUE
    else:
        base_looks = f'<geom type="ellipsoid" pos="0 0 0.069" size="0.064 0.064 0.012" rgba="{white}" {vis}/>'
        arm_pan_looks = lift_looks = elbow_looks = wrist_looks = hand_looks = ""
        small = ARM_TORQUE
    return f"""<mujoco model="robot_v3">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><headlight diffuse="0.45 0.45 0.45" ambient="0.42 0.42 0.42" specular="0.1 0.1 0.1"/>
    <global offwidth="1280" offheight="1280"/></visual>
  <asset><texture type="skybox" builtin="flat" rgb1="0.84 0.84 0.82" rgb2="0.84 0.84 0.82" width="64" height="384"/>
    <texture name="desk" type="2d" builtin="checker" rgb1="0.62 0.52 0.40" rgb2="0.59 0.49 0.38" width="256" height="256"/>
    <material name="desk" texture="desk" texrepeat="8 8" texuniform="true"/>{_scan_assets(blocks)}</asset>
  <default>
    <joint damping="0.02" armature="0.002"/>
    <position kp="20" kv="0.4" forcerange="-{ARM_TORQUE} {ARM_TORQUE}"/>
  </default>
  <worldbody>
    <light pos="0.5 -0.3 1.5" dir="-0.3 0.2 -1" directional="true" diffuse="0.5 0.5 0.5"/>
    <geom name="desk" type="plane" size="2 2 0.05" material="desk" contype="1" conaffinity="1" friction="1.0 0.01 0.0001"/>
    <body name="base" pos="0 0 0">
      <freejoint name="base"/>
      <!-- weight: shell, boards and motors in the middle; battery low and at the back -->
      <geom type="box" pos="{base_x} {BASE_LEFT if proto else 0.0} 0.028" size="0.03 0.03 0.012" mass="{MASS['base']}" contype="0" conaffinity="0" rgba="0 0 0 0"/>
      <geom name="drum" type="cylinder" pos="0 0 0.043" size="0.064 0.026" rgba="{white if not proto else '0 0 0 0'}" mass="0" {hit}/>
      {base_looks}
{casters}
      {f'<geom name="skid" type="sphere" pos="-{SKID_BACK} 0 0.004" size="0.003" rgba="{grey}" mass="0.001" {hit} condim="3" priority="1" friction="0.15 0.001 0.0001"/>' if back and not diamond else ''}
      <geom type="sphere" pos="0.062 0.02 0.03" size="0.005" rgba="{dark}" {vis}/>
      <geom type="sphere" pos="0.062 -0.02 0.03" size="0.005" rgba="{dark}" {vis}/>
      <geom type="cylinder" pos="{HEAD_AT[0]} {HEAD_AT[1]} {HEAD_AT[2] - 0.001}" size="0.024 0.001" rgba="{'0 0 0 0' if proto else blue}" {vis}/>
      <body name="wheel_l" pos="{wx} {WHEEL_Y} {WHEEL_R}">
        <joint name="wheel_l" axis="0 1 0" damping="0.0005" armature="0.0005"/>
        <geom name="wheel_l" type="cylinder" size="{WHEEL_R} 0.009" euler="1.5708 0 0" mass="{MASS['wheel']}" rgba="{dark}" {hit} friction="1.0 0.01 0.0001"/>
        <geom type="box" pos="0.012 0 0" size="0.006 0.0095 0.003" rgba="{grey}" {vis}/>
      </body>
      <body name="wheel_r" pos="{wx} -{WHEEL_Y} {WHEEL_R}">
        <joint name="wheel_r" axis="0 1 0" damping="0.0005" armature="0.0005"/>
        <geom name="wheel_r" type="cylinder" size="{WHEEL_R} 0.009" euler="1.5708 0 0" mass="{MASS['wheel']}" rgba="{dark}" {hit} friction="1.0 0.01 0.0001"/>
        <geom type="box" pos="0.012 0 0" size="0.006 0.0095 0.003" rgba="{grey}" {vis}/>
      </body>
      <!-- head: turns (pan), then nods -->{_head_xml(vis)}
      <!-- right arm, fixed to the base (does not turn with the head) -->
      <body name="arm_pan" pos="{SHOULDER[0]} {SHOULDER[1]} {SHOULDER[2]}">
        <joint name="arm_pan" axis="0 0 1" range="{LIMITS['arm_pan'][0]} {LIMITS['arm_pan'][1]}"/>
        <geom type="sphere" size="0.015" mass="{MASS['arm_pan']}" rgba="{'0 0 0 0' if proto else grey}" contype="0" conaffinity="0"/>
        {arm_pan_looks}
        <body name="upper">
          <joint name="arm_lift" axis="0 1 0" range="{LIMITS['arm_lift'][0]} {LIMITS['arm_lift'][1]}"/>
          <geom type="capsule" fromto="0 0 0 {L1} 0 0" size="{0.006 if proto else 0.0095}" rgba="{'0 0 0 0' if proto else white}" {vis}/>
          {lift_looks}{elbow_looks}
          <!-- weight of the upper arm: mostly the elbow motor at its far end -->
          <geom type="sphere" pos="{L1 * 0.75} 0 0" size="0.012" mass="{MASS['upper']}" rgba="{grey}" contype="0" conaffinity="0"/>
          <body name="fore" pos="{L1} 0 0">
            <joint name="arm_elbow" axis="0 1 0" range="{LIMITS['arm_elbow'][0]} {LIMITS['arm_elbow'][1]}"/>
            <geom type="capsule" fromto="0 0 0 {L2} 0 0" size="{0.005 if proto else 0.0085}" rgba="{'0 0 0 0' if proto else white}" {vis}/>
            {wrist_looks}
            <geom type="sphere" pos="{L2 * 0.75} 0 0" size="0.0105" mass="{MASS['fore']}" rgba="{orange}" contype="0" conaffinity="0"/>
            <body name="wrist" pos="{L2} 0 0">
              <joint name="arm_wrist" axis="0 1 0" range="{LIMITS['arm_wrist'][0]} {LIMITS['arm_wrist'][1]}"/>
              <geom type="sphere" size="0.008" mass="{MASS['wrist']}" rgba="{grey}" contype="0" conaffinity="0"/>
              <body name="hand">
                <joint name="arm_roll" axis="1 0 0" range="{LIMITS['arm_roll'][0]} {LIMITS['arm_roll'][1]}"/>
                <geom type="box" pos="0.012 0 0" size="0.010 0.024 0.008" mass="{MASS['hand']}" rgba="{dark}" contype="0" conaffinity="0"/>
                {hand_looks}
                <site name="grip" pos="{HAND} 0 0" size="0.002"/>
                {load}
                <body name="finger_l" pos="0.022 0 0">
                  <joint name="finger_l" type="slide" axis="0 1 0" range="0 {GRIP_OPEN}" damping="0.5" armature="0.0005"/>
                  <geom name="finger_l" type="box" pos="0.018 0.003 0" size="0.016 0.003 0.007" mass="{MASS['finger']}" rgba="{dark}"
                        {hit} condim="4" priority="1" friction="1.5 0.02 0.0001"/>
                </body>
                <body name="finger_r" pos="0.022 0 0">
                  <joint name="finger_r" type="slide" axis="0 -1 0" range="0 {GRIP_OPEN}" damping="0.5" armature="0.0005"/>
                  <geom name="finger_r" type="box" pos="0.018 -0.003 0" size="0.016 0.003 0.007" mass="{MASS['finger']}" rgba="{dark}"
                        {hit} condim="4" priority="1" friction="1.5 0.02 0.0001"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    {_blocks_xml(blocks)}{_person_xml()}
    <camera name="outside" pos="0.62 -0.50 0.42" xyaxes="0.63 0.78 0 -0.36 0.29 0.89" fovy="40"/>
    <camera name="side" pos="0.08 -0.75 0.16" xyaxes="1 0 0 0 0.08 1" fovy="36"/>
  </worldbody>
  <actuator>
    <velocity name="wheel_l" joint="wheel_l" kv="0.3" ctrlrange="-12 12" forcerange="-{WHEEL_TORQUE} {WHEEL_TORQUE}"/>
    <velocity name="wheel_r" joint="wheel_r" kv="0.3" ctrlrange="-12 12" forcerange="-{WHEEL_TORQUE} {WHEEL_TORQUE}"/>
    <position name="head_pan" joint="head_pan" ctrlrange="-3.3 3.3"/>
    <position name="head_nod" joint="head_nod" ctrlrange="{NOD_BACK} 1.5"/>
    {''.join(f'<position name="{j}" joint="{j}" ctrlrange="{LIMITS[j][0]} {LIMITS[j][1]}"' + (f' forcerange="-{small} {small}"' if j in ("arm_wrist", "arm_roll") else "") + '/>' for j in ARM)}
    <position name="grip" joint="finger_l" kp="150" kv="2" ctrlrange="0 {GRIP_OPEN}" forcerange="-3 3"/>
    <position name="grip_r" joint="finger_r" kp="150" kv="2" ctrlrange="0 {GRIP_OPEN}" forcerange="-3 3"/>
  </actuator>
</mujoco>"""


FOLD = np.array([-1.25, -0.7, 2.4, 0.0, 0.0])       # arm parked: low at the front right, forearm folded back; 4 mm or more clear of the
                                                    # head at every head pose in use (nod 0..60 at any turn; nod back only when turned
                                                    # round), the narrowest such pose found (robot 210 mm wide). Was [1.3, -2.1, 0.6, 0.9, 0]
                                                    # (raised beside the head): with the arm mount 35 mm right it met the head


def build(blocks=(), payload=0.0, arm=FOLD, nod=0.0, pan=0.0):
    text = xml(blocks, payload)
    if ROOM:                                        # ROBOT_SCENE=room: the photographed room and oak desk (looks only)
        import render_real
        text = render_real.dress(text)
    model = mujoco.MjModel.from_xml_string(text)
    data = mujoco.MjData(model)
    _scratch.clear()                                # helpers keep per-model data; a new model can reuse an old one's id (crashed once)
    for name, q in zip(ARM, arm):
        data.joint(name).qpos = q
        data.actuator(name).ctrl = q
    data.joint("head_nod").qpos = data.actuator("head_nod").ctrl = nod
    data.joint("head_pan").qpos = data.actuator("head_pan").ctrl = pan
    data.joint("finger_l").qpos = data.joint("finger_r").qpos = TRAVEL_OPEN
    data.actuator("grip").ctrl = data.actuator("grip_r").ctrl = TRAVEL_OPEN
    mujoco.mj_forward(model, data)
    return model, data


# ---- live window: ROBOT_WATCH=4 .venv/bin/mjpython sim/<any test>.py ... shows every run on screen at 4x speed ----
WATCH = {"speed": float(os.environ.get("ROBOT_WATCH") or 0), "viewer": None, "model": None, "n": 0, "wall": 0.0, "sim": 0.0,
         "title": " ".join(os.path.basename(a) for a in sys.argv), "note": "", "runs": 0}


def say(text):
    """A line shown in the live window (and nothing else): what the test is doing now."""
    WATCH["note"] = text


def _step1(model, data):
    mujoco.mj_step(model, data)
    if WATCH["speed"]:
        _watch(model, data)


def _watch(model, data):
    import time
    if WATCH["model"] is not model:                         # a new scene was built: move the window to it
        import mujoco.viewer
        if WATCH["viewer"] is not None:
            WATCH["viewer"].close()
        v, e = None, None
        for _ in range(40):                                 # the window just closed may need a moment to go (quick scene changes)
            try:
                v = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
                break
            except Exception as err:
                e = err
                if "already open" not in str(err):
                    break
                time.sleep(0.1)
        if v is None:                                       # plain python on a Mac cannot open the window
            print(f"live window not opened ({e}); run with .venv/bin/mjpython", file=sys.stderr)
            WATCH["speed"] = 0
            return
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = model.body("base").id
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.95, 140, -28
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "room_cut") >= 0:   # room copy with a cutaway: draw that one
            with v.lock():
                v.opt.geomgroup[4], v.opt.geomgroup[5] = 0, 1
                v.cam.distance, v.cam.elevation = 1.4, -45
        WATCH["runs"] += 1
        WATCH.update(viewer=v, model=model, n=0, wall=time.time(), sim=data.time)
    v = WATCH["viewer"]
    WATCH["n"] += 1
    if WATCH["n"] % 16:
        return
    if not v.is_running():                                  # window closed by hand: the test goes on without it
        WATCH["speed"] = 0
        return
    try:
        v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                     f"{WATCH['title']}\nrun {WATCH['runs']}   {WATCH['speed']:g}x speed", WATCH["note"]))
    except Exception:
        pass
    v.sync()
    ahead = (data.time - WATCH["sim"]) / WATCH["speed"] - (time.time() - WATCH["wall"])
    if ahead > 0:
        time.sleep(min(ahead, 0.2))
    elif ahead < -0.5:                                      # the test was busy (planning, the vision model): do not race to catch up
        WATCH.update(wall=time.time(), sim=data.time)


def step(model, data, seconds):
    for _ in range(int(seconds / model.opt.timestep)):
        _step1(model, data)
        if STEP_HOOK:
            STEP_HOOK(model, data)


def base_pose(data):
    """x, y and heading of the base (true values from the simulator)."""
    m = data.body("base").xmat.reshape(3, 3)
    return data.body("base").xpos[0], data.body("base").xpos[1], math.atan2(m[1, 0], m[0, 0])


def axle_pose(data):
    """The middle of the wheel axle (the point the robot turns about) and heading."""
    x, y, heading = base_pose(data)
    back = WHEEL_BACK if DESIGN["wheels"] == "back" else 0.0
    return x - back * math.cos(heading), y - back * math.sin(heading), heading


def balance(model, data, extra=None):
    """Static balance from the model's weights. Returns (margin_mm, load_g):
    margin = how far the centre of mass is inside the nearest edge of the
    support outline; load_g = weight at point extra=(x, y) (base frame) that
    would tip the robot (None if that point is inside the outline)."""
    total = model.body_subtreemass[model.body("base").id]
    com = data.subtree_com[model.body("base").id]
    cx, cy = to_base_frame(data, com[0], com[1])
    pts = support_points()
    margin, load = 1e9, None
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        ex, ey = x2 - x1, y2 - y1
        n = math.hypot(ex, ey)
        inside = (ex * (cy - y1) - ey * (cx - x1)) / n          # positive = inside (outline runs anticlockwise)
        margin = min(margin, inside)
        if extra is not None:
            out = -(ex * (extra[1] - y1) - ey * (extra[0] - x1)) / n
            if out > 1e-6:
                g = max(0.0, total * inside / out) * 1000
                load = g if load is None else min(load, g)
    return margin * 1000, load


def base_tilt_deg(data):
    """How far the base leans from upright, in degrees."""
    return math.degrees(math.acos(max(-1.0, min(1.0, data.body("base").xmat.reshape(3, 3)[2, 2]))))


def arm_angles(x, y, z, roll_level=True):
    """Joint angles that put the grip centre at (x, y, z) IN THE BASE'S FRAME
    with the hand pointing straight down. Returns None if out of reach."""
    dx, dy = x - SHOULDER[0], y - SHOULDER[1]
    pan = math.atan2(dy, dx)
    r, h = math.hypot(dx, dy), z + HAND - SHOULDER[2]
    d = math.hypot(r, h)
    if d > L1 + L2 - 1e-4 or d < abs(L1 - L2) + 1e-4:
        return None
    base = math.atan2(h, r)
    a1 = base + math.acos((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d))       # upper arm above level
    a2 = base - math.acos((L2 * L2 + d * d - L1 * L1) / (2 * L2 * d))       # forearm above level
    q = np.array([pan, -a1, a1 - a2, math.pi / 2 + a2, pan if roll_level else 0.0])
    for name, value in zip(ARM, q):
        if not LIMITS[name][0] <= value <= LIMITS[name][1]:
            return None
    return q


ROUTES = {"direct": 0, "via": 0, "head gave way": 0, "tight": 0, "too close": 0}     # how arm moves were routed (counted)
VIA = [np.array([p, l, e, 0.9, 0.0]) for p in (-1.6, -0.8, 0.0, 0.8, 1.3) for l in (-2.1, -1.5, -0.9, -0.3) for e in (0.0, 0.6, 1.2, 2.0)]


def _path_gap(model, data, a, b, samples=10):
    """Smallest phone-to-arm distance if the arm went straight from joint angles a to b, head as it is now."""
    if "path" not in _scratch or _scratch["path"][0] != id(model):
        _scratch["path"] = (id(model), mujoco.MjData(model))
    d = _scratch["path"][1]
    d.qpos[:] = data.qpos
    adr = [model.joint(n).qposadr[0] for n in ARM]
    worst = 1.0
    for t in np.linspace(0, 1, samples):
        d.qpos[adr] = np.asarray(a) + t * (np.asarray(b) - np.asarray(a))
        mujoco.mj_kinematics(model, d)
        worst = min(worst, phone_arm_gap(model, d))
    return worst


def _route1(model, data, start, q, clear):
    """Best of: straight, or through one of the fixed stops. ([stops...], smallest gap)"""
    best = (_path_gap(model, data, start, q), [q])
    for via in VIA:
        if best[0] >= clear:
            break
        g = _path_gap(model, data, start, via)
        if g > best[0]:
            g = min(g, _path_gap(model, data, via, q))
            if g > best[0]:
                best = (g, [via, q])
    return best[1], best[0]


def _route(model, data, start, q, clear, floor=0.004):
    """([stops...], smallest gap) for the best way from start to q: straight, through one
    stop, or (reaching towards the centre line, where the head's frame is close) with the
    goal pose first taken up turned 0.4-1.2 rad outwards and swung in last, and the same
    in reverse when leaving. A detour is only taken if it keeps at least `floor`."""
    direct = _path_gap(model, data, start, q)
    if direct >= clear:
        return [q], direct
    stops, gap = _route1(model, data, start, q, clear)
    best = (gap, stops)
    for out in (0.4, 0.8, 1.2):
        if best[0] >= clear:
            break
        for pose, leaving in ((q, False), (start, True)):
            if pose[0] - out < LIMITS["arm_pan"][0]:
                continue
            turned = np.concatenate(([pose[0] - out], pose[1:]))
            if leaving:
                g = _path_gap(model, data, start, turned)
                if g > best[0]:
                    rest, g2 = _route1(model, data, turned, q, clear)
                    if min(g, g2) > best[0]:
                        best = (min(g, g2), [turned] + rest)
            else:
                g = _path_gap(model, data, turned, q)
                if g > best[0]:
                    first, g2 = _route1(model, data, start, turned, clear)
                    if min(g, g2) > best[0]:
                        best = (min(g, g2), first + [q])
    if best[0] < floor:
        return [q], direct
    return best[1], best[0]


def move_arm(model, data, q, seconds=1.0, settle=0.3, clear=0.008):
    """Move the arm smoothly to joint angles q, keeping `clear` m between arm and phone:
    straight if that is clear, else through one stop, else the head stands upright
    (its narrowest) while the arm passes and then nods back as far as is clear."""
    if q is None:
        raise ValueError("move_arm was given no pose (a spot out of reach?)")
    q = np.asarray(q, float)
    start = np.array([data.actuator(n).ctrl[0] for n in ARM])
    short = np.abs(q - start).max() < 0.6                   # a small move (down onto a block, up again): never a detour
    stops, gap = ([q], _path_gap(model, data, start, q)) if short else _route(model, data, start, q, clear)
    nod_before = None
    if gap < clear and not short:
        nod_before = data.actuator("head_nod").ctrl[0]
        head(model, data, nod=0.0, seconds=0.4, settle=0.05)
        stops, gap = _route(model, data, start, q, clear)
    ROUTES["too close" if gap < 0.004 else "tight" if gap < clear else "head gave way" if nod_before is not None
           else "via" if len(stops) > 1 else "direct"] += 1
    for stop in stops:
        _move_arm_straight(model, data, stop, seconds, 0.0)
    if nod_before is not None:                              # nod back, stopping short if the arm is in the way
        jn = model.joint("head_nod").qposadr[0]
        d = _scratch["path"][1]
        d.qpos[:] = data.qpos
        d.qpos[[model.joint(n).qposadr[0] for n in ARM]] = q
        nod = 0.0
        for trial in np.linspace(0.0, nod_before, 12)[1:]:
            d.qpos[jn] = trial
            mujoco.mj_kinematics(model, d)
            if phone_arm_gap(model, d) < clear:
                break
            nod = float(trial)
        head(model, data, nod=nod, seconds=0.4, settle=0.0)
    step(model, data, settle)


def _move_arm_straight(model, data, q, seconds=1.0, settle=0.3):
    """Move the arm smoothly straight (in joint angles) to q."""
    start = np.array([data.actuator(n).ctrl[0] for n in ARM])
    steps = int(seconds / model.opt.timestep)
    for i in range(steps):
        s = (i + 1) / steps
        s = s * s * (3 - 2 * s)
        for n, v in zip(ARM, start + (np.asarray(q) - start) * s):
            data.actuator(n).ctrl = v
        _step1(model, data)
        if STEP_HOOK:
            STEP_HOOK(model, data)
    step(model, data, settle)


def grip(model, data, opening, seconds=0.5):
    """Open or close the fingers SMOOTHLY over `seconds` (then 0.15 s to settle). Closing at once shoved a
    block that was off-centre out of the hand: with the told position 10 mm off, 6/12 picks; smoothly 11/12."""
    start = data.actuator("grip").ctrl[0]
    steps = max(1, int(seconds / 0.01))
    for i in range(steps):
        data.actuator("grip").ctrl = data.actuator("grip_r").ctrl = start + (opening - start) * (i + 1) / steps
        step(model, data, 0.01)
    step(model, data, 0.15)


def open_wide(model, data, poses=(), clear=0.006):
    """Open the fingers to the full 60 mm for a grasp, but only if they then stay `clear` m from the
    phone here and at the arm poses given (the way down); else stay at 40 mm. (Wide open, the fingers
    passed 5 mm THROUGH the phone in front-camera picks on the centre line.)"""
    d = mujoco.MjData(model)
    d.qpos[:] = data.qpos
    for n in ("finger_l", "finger_r"):
        d.qpos[model.joint(n).qposadr[0]] = GRIP_OPEN
    adr = [model.joint(n).qposadr[0] for n in ARM]
    gap = 1.0
    for q in [None] + list(poses):
        if q is not None:
            d.qpos[adr] = q
        mujoco.mj_kinematics(model, d)
        gap = min(gap, phone_arm_gap(model, d))
    grip(model, data, GRIP_OPEN if gap >= clear else TRAVEL_OPEN, 0.3)
    return gap >= clear


def head(model, data, pan=None, nod=None, seconds=0.8, settle=0.3):
    names = [(n, v) for n, v in (("head_pan", pan), ("head_nod", nod)) if v is not None]
    start = {n: data.actuator(n).ctrl[0] for n, _ in names}
    steps = int(seconds / model.opt.timestep)
    for i in range(steps):
        s = (i + 1) / steps
        s = s * s * (3 - 2 * s)
        for n, v in names:
            data.actuator(n).ctrl = start[n] + (v - start[n]) * s
        _step1(model, data)
        if STEP_HOOK:
            STEP_HOOK(model, data)
    step(model, data, settle)


def wheels(data, left, right):
    """Wheel speeds in rad/s. 10 rad/s = 0.215 m/s."""
    data.actuator("wheel_l").ctrl, data.actuator("wheel_r").ctrl = left, right


def grip_point(data):
    """Grip centre in the base's frame from the arm's commanded angles (the inverse of arm_angles; hand taken as pointing down)."""
    pan, lift, elbow = (data.actuator(n).ctrl[0] for n in ARM[:3])
    a1 = -lift
    a2 = a1 - elbow
    r, h = L1 * math.cos(a1) + L2 * math.cos(a2), L1 * math.sin(a1) + L2 * math.sin(a2)
    return SHOULDER[0] + r * math.cos(pan), SHOULDER[1] + r * math.sin(pan), h - HAND + SHOULDER[2]


def park(model, data, lift=0.05):
    """After a put-down: hand straight up by `lift` m, clear of what it let go of (the parked pose is low at the front
    right, and the swing there would sweep through a thing standing in front of the shoulder), then to the parked place."""
    x, y, z = grip_point(data)
    for dz in (lift, lift / 2):
        up = arm_angles(x, y, z + dz)
        if up is not None:
            move_arm(model, data, up, 0.4, 0.1)
            break
    move_arm(model, data, FOLD, 0.9)


def drive_to(model, data, x, y, speed=0.12, stop_within=0.004, timeout=20.0):
    """Drive the middle of the wheel axle to (x, y) using the TRUE pose from the simulator
    (a real robot would use ARKit and wheel encoders). Turn on the spot, then go."""
    t = 0.0
    while t < timeout:
        bx, by, heading = axle_pose(data)
        dist = math.hypot(x - bx, y - by)
        if dist < stop_within:
            break
        err = (math.atan2(y - by, x - bx) - heading + math.pi) % (2 * math.pi) - math.pi
        v = 0.0 if abs(err) > 0.15 else min(speed, 0.02 + 1.5 * dist)
        w = max(-1.5, min(1.5, 4.0 * err))
        wheels(data, (v - w * WHEEL_Y) / WHEEL_R, (v + w * WHEEL_Y) / WHEEL_R)
        step(model, data, 0.02)
        t += 0.02
    wheels(data, 0, 0)
    step(model, data, 0.3)
    return t < timeout


def turn_to(model, data, heading, timeout=10.0):
    t = 0.0
    while t < timeout:
        err = (heading - base_pose(data)[2] + math.pi) % (2 * math.pi) - math.pi
        if abs(err) < 0.01:
            break
        w = max(-1.5, min(1.5, 4.0 * err))
        wheels(data, -w * WHEEL_Y / WHEEL_R, w * WHEEL_Y / WHEEL_R)
        step(model, data, 0.02)
        t += 0.02
    wheels(data, 0, 0)
    step(model, data, 0.3)


def to_base_frame(data, x, y):
    """A desk position (world) as seen from the base."""
    bx, by, heading = base_pose(data)
    dx, dy = x - bx, y - by
    c, s = math.cos(heading), math.sin(heading)
    return c * dx + s * dy, -s * dx + c * dy


def pick(model, data, x, y, grasp_z=0.014, above=0.06):
    """Pick a block at desk position (x, y) (world). Returns False if out of reach."""
    bx, by = to_base_frame(data, x, y)
    high, low = arm_angles(bx, by, above), arm_angles(bx, by, grasp_z)
    if high is None or low is None:
        return False
    grip(model, data, TRAVEL_OPEN, 0.2)
    move_arm(model, data, high, 1.2)
    bx, by = to_base_frame(data, x, y)                      # a long swing of the arm can shift the light base a few mm:
    again = arm_angles(bx, by, above), arm_angles(bx, by, grasp_z)      # aim again from where the base stands now
    if again[0] is not None and again[1] is not None:
        high, low = again
        move_arm(model, data, high, 0.3, 0.2)
    open_wide(model, data, [low])
    move_arm(model, data, low, 0.8)
    grip(model, data, 0.0, 1.0)
    move_arm(model, data, high, 0.8)
    return True


def place(model, data, x, y, release_z=0.018, above=0.06):
    bx, by = to_base_frame(data, x, y)
    high, low = arm_angles(bx, by, above), arm_angles(bx, by, release_z)
    if high is None or low is None:
        return False
    move_arm(model, data, high, 1.2)
    move_arm(model, data, low, 0.8)
    grip(model, data, TRAVEL_OPEN, 0.5)
    move_arm(model, data, high, 0.8)
    return True


class PhoneCamera:
    """The phone's main camera on the head: colour picture, depth picture, and
    the maths between pixels and desk positions (world frame, z up). The
    camera's pose is the TRUE one from the simulator; on the real robot it
    would come from ARKit."""

    def __init__(self, model, width=PHONE_W, height=PHONE_H, name="phone", fovy=None):
        """name="front", fovy=FRONT_FOVY gives the screen-side camera instead."""
        self.model, self.W, self.H, self.name = model, width, height, name
        self.renderer = mujoco.Renderer(model, height, width)
        self.focal = (height / 2) / math.tan(math.radians(fovy or FOVY) / 2)        # in pixels

    def colour(self, data):
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(data, camera=self.name)
        return self.renderer.render().copy()

    def depth(self, data):
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera=self.name)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return depth

    def position(self, data):
        return data.camera(self.name).xpos.copy()

    def pixel_to_world(self, data, u, v, depth_m):
        cam = data.camera(self.name)
        local = np.array([(u - self.W / 2) / self.focal * depth_m, -(v - self.H / 2) / self.focal * depth_m, -depth_m])
        return cam.xpos + cam.xmat.reshape(3, 3) @ local

    def world_points(self, data, depth):
        cam = data.camera(self.name)
        u, v = np.meshgrid(np.arange(self.W), np.arange(self.H))
        local = np.stack([(u - self.W / 2) / self.focal * depth, -(v - self.H / 2) / self.focal * depth, -depth], axis=-1)
        return cam.xpos + local @ cam.xmat.reshape(3, 3).T

    def world_to_pixel(self, data, p):
        cam = data.camera(self.name)
        local = cam.xmat.reshape(3, 3).T @ (np.asarray(p) - cam.xpos)
        if local[2] >= 0:
            return None
        return self.W / 2 + self.focal * local[0] / -local[2], self.H / 2 - self.focal * local[1] / -local[2]

    def ray(self, data):
        pos = self.position(data)
        return lambda px, py: self.pixel_to_world(data, px + 0.5, py + 0.5, 1.0) - pos


def _in_view(data, name, fovy, point, margin):
    """(inside the picture of camera `name`?, angle in deg off its centre line). Nothing in the way is checked."""
    cam = data.camera(name)
    q = cam.xmat.reshape(3, 3).T @ (np.asarray(point, float) - cam.xpos)
    angle = math.degrees(math.atan2(math.hypot(q[0], q[1]), -q[2]))
    if q[2] >= 0:
        return False, angle
    ty = math.tan(math.radians(fovy) / 2)
    tx = ty * PHONE_W / PHONE_H
    return bool(abs(q[0] / -q[2]) < margin * tx and abs(q[1] / -q[2]) < margin * ty), angle


def front_sees(model, data, point, margin=0.9):
    """Is `point` (world) inside the FRONT camera's picture? (yes/no, deg off the screen's straight-out line)."""
    return _in_view(data, "front", FRONT_FOVY, point, margin)


def back_sees(model, data, point, margin=0.8):
    """Is `point` (world) inside the BACK (work) camera's picture? (yes/no, deg off its centre line)."""
    return _in_view(data, "phone", FOVY, point, margin)


_scratch = {}


def _phone_and_arm(model):
    """(the head's big solids: phone, nod servo, uprights; the arm's solids with a real size) for clearance checks."""
    key = ("arm", id(model))
    if key not in _scratch:
        root, found = model.body("arm_pan").id, []
        for g in range(model.ngeom):
            b = model.geom_bodyid[g]
            while b > 0 and b != root:
                b = model.body_parentid[b]
            # the shoulder bracket (body arm_pan) only turns under the head's turntable at a fixed
            # height; its gap is checked once in sim/test_frame_clear.py, not on every move
            if b == root and model.geom_rbound[g] > 0.009 and model.geom_bodyid[g] != root:
                found.append(g)
        head = [model.geom("phone").id]
        if PARTS["kind"] == "prototype":
            head += [model.geom(n).id for n in ("p_servo_nod", "f_head_yoke_2", "f_head_yoke_3")]
        _scratch[key] = (head, found)
    return _scratch[key]


def phone_arm_gap(model, data):
    """Smallest distance (m) between the phone and the arm right now."""
    head, arm = _phone_and_arm(model)
    return min(mujoco.mj_geomDistance(model, data, h, g, 0.2, None) for h in head for g in arm)


def both_view(model, data, work_point, person, pans=np.radians(np.arange(-90, 91, 6)), nods=np.radians(np.arange(0, 61, 5)), clear=0.010):
    """The smart head rule. Of all head poses that keep `work_point` inside the back
    camera's picture, return the one that brings `person` nearest the middle of the
    front camera: (pan, nod, front camera sees person?). Work first: if no pose keeps
    the work in view, None."""
    if id(model) not in _scratch:
        _scratch.clear()
        _scratch[id(model)] = mujoco.MjData(model)
    
    d = _scratch[id(model)]
    d.qpos[:] = data.qpos
    if model.nmocap:
        d.mocap_pos[:], d.mocap_quat[:] = data.mocap_pos, data.mocap_quat
    jp, jn = model.joint("head_pan").qposadr[0], model.joint("head_nod").qposadr[0]
    phone, arm = _phone_and_arm(model)
    best = None
    for pan in pans:
        for nod in nods:
            d.qpos[jp], d.qpos[jn] = pan, nod
            mujoco.mj_kinematics(model, d)
            mujoco.mj_camlight(model, d)
            if not back_sees(model, d, work_point)[0]:
                continue
            if min(mujoco.mj_geomDistance(model, d, h, g, 0.05, None) for h in phone for g in arm) < clear:
                continue                                 # the phone would come too near the arm where it is now
            sees, angle = front_sees(model, d, person)
            if best is None or angle < best[0]:
                best = (angle, float(pan), float(nod), sees)
    return None if best is None else best[1:]


class HeadTracker:
    """Keeps the head on the both_view pose while the robot drives or picks.
    Use: tracker = HeadTracker(model, person); tracker.work = point or function(data) -> point;
    call tracker(model, data) every step (e.g. from STEP_HOOK). tracker.work = None switches it off."""
    def __init__(self, model, person, speed=2.5, every=50):
        self.person, self.work, self.speed, self.every, self.n, self.goal = np.asarray(person, float), None, speed, every, 0, None

    def __call__(self, model, data):
        if self.work is None:
            return
        self.n += 1
        if self.n % self.every == 1 or self.goal is None:
            point = self.work(data) if callable(self.work) else self.work
            found = both_view(model, data, point, self.person)
            if found:
                self.goal = found[:2]
        if self.goal:
            step = self.speed * model.opt.timestep
            for name, want in zip(("head_pan", "head_nod"), self.goal):
                now = data.actuator(name).ctrl[0]
                data.actuator(name).ctrl = now + max(-step, min(step, want - now))


def face_angles(data, point):
    """Head pan and nod that turn the SCREEN (and front camera) to `point` (world)."""
    bx, by = to_base_frame(data, point[0], point[1])
    pan = math.atan2(by - HEAD_AT[1], bx - HEAD_AT[0]) + math.pi
    pan = (pan + math.pi) % (2 * math.pi) - math.pi
    flat = math.hypot(bx - HEAD_AT[0], by - HEAD_AT[1])
    nod = math.atan2(point[2] - data.camera("front").xpos[2], flat)
    return pan, max(0.0, min(1.0, nod))


def head_pan_towards(data, x, y):
    """Head pan angle that faces desk point (x, y) (world)."""
    bx, by = to_base_frame(data, x, y)
    return math.atan2(by - HEAD_AT[1], bx - HEAD_AT[0])


def go_near(model, data, x, y, ahead=REACH[0], right=REACH[1]):
    """Drive and turn so that desk point (x, y) ends `ahead` in front of the
    robot's centre and `right` to its right: the arm's best spot."""
    bx, by, _ = axle_pose(data)
    gap = math.hypot(x - bx, y - by)
    a = ahead + (WHEEL_BACK if DESIGN["wheels"] == "back" else 0.0)
    stand = math.hypot(a, right)
    drive_to(model, data, bx + (x - bx) * (gap - stand) / gap, by + (y - by) * (gap - stand) / gap)
    bx, by, _ = axle_pose(data)
    turn_to(model, data, math.atan2(y - by, x - bx) + math.atan2(right, a))


if os.environ.get("ROBOT_PARTS") == "prototype":        # ROBOT_PARTS=prototype before any script uses the bought parts
    set_parts("prototype")
