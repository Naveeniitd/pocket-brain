"""The robot's frame as simple solids, in millimetres. ONE description, two users:
  cad/frame.py        builds the printable parts from it (STEP + STL files)
  sim/robot_v3.py     shows the same solids on the simulated robot, so that
                      clearance is checked on the real shapes (sim/test_frame_clear.py)

Each part belongs to one moving body of the simulator and is written in that
body's own frame (x forward, y left, z up when the robot stands at rest):
  base      origin on the desk under the robot's centre
  head_pan  origin on the head-turn servo's horn face, on the turn axis
  head_nod  origin at the phone's centre, on the nod axis
  arm_pan   origin on the lift axis, above the arm-turn servo
  upper     same origin; x runs along the upper arm
  fore      origin on the elbow axis; x runs along the forearm
A solid is (op, kind, centre, size, flags):
  op    "add" or "cut"
  kind  "box": size = (x, y, z);  "cyl": size = (radius, length, axis "x"|"y"|"z")
  flags ""  or "nosim" (pins and bosses that sit inside a hole: not shown to the clearance check)

BOUGHT lists the bought parts the same way (never printed), with the printed
parts each one is held by or passes through ("mates": contact there is meant).

Sources of the sizes: ST3215 from the SO-101 arm's own 3D file and Feetech's
drawing. NOT measured on a real part yet: where
a number is a guess it says so. Screw holes into the servo cases are NOT drawn
(their positions are not published); servos sit in fitted frames.
"""
# ---- bought parts ----
import math

S_L, S_W = 45.4, 24.8                 # ST3215 body: length, width
S_OFF = 12.5                          # shaft from the near end
S_TOP, S_BOT = 16.8, 15.3             # body's faces from the servo's middle, along the shaft (horn side, idler side)
S_HORN, S_IDLER = 21.3, 19.4          # fitted horn's outer face, idler's tip, from the middle (horn face: drawing, check)
HORN_R, HORN_CIRCLE, HORN_SCREW = 10.0, 14.0, 3.2      # horn: 4 x M3 on a 14 mm circle (Feetech drawing)
C_L, C_W, C_T = 23.2, 12.1, 25.25     # SCS0009 body (ears, shaft place NOT known)
PHONE = (8.25, 71.5, 149.6)           # iPhone 16 Pro: thick, wide, tall
WHEEL_D, WHEEL_W = 43.0, 19.0
BOARD = (65.0, 65.0)                  # driver board; holes 49 x 58 (which way round NOT known)
BATTERY = (75.0, 35.0, 24.0)             # Orange 3S 1500 mAh: 74 x 34 x 23 (30C) or x 24 (40C), seller figures +-2%
MOTOR = (12.0, 34.0, 10.0)            # N20 with encoder: across, long (GUESS: not published), tall
BATTERY_X = 18.0                      # battery's middle: ahead of the wheel motors (it does not fit between them)
BATTERY_Y = 20.0                      # 20 mm LEFT: weight away from the arm's side (tipping to the right 60 -> 100 g with the wider casters)
SKID = (-58.0, 0.0)                   # rear anti-tip skid: head of an M3 screw 1 mm above the desk (stops a fall backwards)
CASTER_H = 15.0                       # ball caster height (seller's figure, unverified)

# ---- design choices ----
FIT = 0.3                             # air around a servo in its frame
WALL = 3.0
PLATE_R, PLATE_T = 65.0, 3.0
LOW_TOP = 16.5                        # top of the lower plate: the wheel motors lie on it (axle 21.5 = 16.5 + 5)
STANDOFF = 50.0                       # bought M3 standoffs between the plates
TOP_UNDER = LOW_TOP + STANDOFF        # 66.5
TOP_TOP = TOP_UNDER + PLATE_T         # 69.5
WHEEL_X, WHEEL_Y = -30.0, 60.0
CASTERS = ((48.0, 52.0), (48.0, -52.0))   # was (46, +-40): wider, inside the wheels' width; the plate has two ears for them
POSTS = ((27.0, 54.0), (27.0, -54.0), (-52.0, 25.0), (-52.0, -25.0))
HEAD_XY = (-8.0, 10.0)                # 10 mm LEFT of the middle: room for the arm (on the right) to swing past the head
HEAD_PAD = 6.0                        # the head-turn servo stands on a pad: the turntable passes 5 mm above the shoulder bracket
HEAD_HORN_Z = TOP_TOP + HEAD_PAD + S_BOT + S_HORN # 112.1
NOD_UP = 85.0                         # nod axis above the head-turn horn face (phone's shelf swings 2 mm clear of the turntable)
SHOULDER_XY = (8.0, -70.0)
ARM_HORN_Z = TOP_UNDER - S_TOP + S_HORN           # 71.0: arm-turn servo hangs under the top plate, horn through it
RING = (S_L + 2 * FIT + 2 * WALL, 26.0, S_W + 2 * FIT + 2 * WALL)       # frame round a servo body: 52, 26, 31.4
RING_X = S_L / 2 - S_OFF              # ring's middle, from the shaft, along the body (10.2)
SHOULDER_DROP = 26.0                  # lift axis above the arm-turn horn face (room for the servo frame to swing)
SHOULDER_Z = ARM_HORN_Z + SHOULDER_DROP           # 97.0
L1, L2 = 90.0, 90.0
CHEEK_HORN, CHEEK_IDLER = S_HORN + 1.5, -(S_IDLER + FIT + 1.5)          # middles of the two 3 mm fork cheeks (y)
UPRIGHT_IN = 41.5                     # inner face of the head's uprights (y)


def _servo(shaft, at, long, name_mates):
    """Solids of one ST3215: shaft axis "x"|"y"|"z" (+ = horn side, - if shaft starts with "-"),
    at = the servo's middle on the shaft line, long = (axis, sign) the way the long end of the body points."""
    sign = -1 if shaft.startswith("-") else 1
    ax = "xyz".index(shaft[-1])
    lx = "xyz".index(long[0])
    other = 3 - ax - lx
    size, centre = [0, 0, 0], list(at)
    size[ax], size[lx], size[other] = S_TOP + S_BOT, S_L, S_W
    centre[ax] += sign * (S_TOP - S_BOT) / 2
    centre[lx] += long[1] * RING_X
    horn, idler = list(at), list(at)
    horn[ax] += sign * (S_TOP + S_HORN) / 2
    idler[ax] -= sign * (S_BOT + S_IDLER) / 2
    return {"mates": name_mates, "solids": [
        ("add", "box", tuple(centre), tuple(size), ""),
        ("add", "cyl", tuple(horn), (HORN_R, S_HORN - S_TOP, shaft[-1]), "nosim"),
        ("add", "cyl", tuple(idler), (3.0, S_IDLER - S_BOT, shaft[-1]), "nosim")]}


def _ring(at_x=0.0):
    """Frame round a servo body lying along x with its shaft along y at x = at_x: four walls."""
    cx, (lx, wy, hz) = at_x + RING_X, RING
    return [("add", "box", (cx, 0, hz / 2 - WALL / 2), (lx, wy, WALL), ""),
            ("add", "box", (cx, 0, -hz / 2 + WALL / 2), (lx, wy, WALL), ""),
            ("add", "box", (cx - lx / 2 + WALL / 2, 0, 0), (WALL, wy, hz), ""),
            ("add", "box", (cx + lx / 2 - WALL / 2, 0, 0), (WALL, wy, hz), "")]


def _horn_holes(centre, axis, length=8.0):
    """Cuts for a horn: middle hole + 4 x M3 on the 14 mm circle."""
    out = [("cut", "cyl", centre, (HORN_SCREW / 2 + 0.2, length, axis), "")]
    a, b = [i for i in range(3) if i != "xyz".index(axis)]
    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        c = list(centre)
        c[a] += da * HORN_CIRCLE / 2
        c[b] += db * HORN_CIRCLE / 2
        out.append(("cut", "cyl", tuple(c), (HORN_SCREW / 2, length, axis), ""))
    return out


def parts():
    hx, hy = HEAD_XY
    sx, sy = SHOULDER_XY
    low_z, top_z = LOW_TOP - PLATE_T / 2, TOP_UNDER + PLATE_T / 2
    P = {}

    # 1. lower plate: wheels in notches, motors and battery on top, casters underneath
    s = [("add", "cyl", (0, 0, low_z), (PLATE_R, PLATE_T, "z"), "")]
    for x, y in CASTERS:
        s.append(("add", "box", (x - 2, y - math.copysign(2, y), low_z), (30, 30, PLATE_T), ""))       # ear under each caster
    s.append(("cut", "cyl", (SKID[0], SKID[1], low_z), (1.4, PLATE_T + 2, "z"), ""))                  # M3 screw cuts its own thread: the rear skid
    for side in (1, -1):
        s.append(("cut", "box", (WHEEL_X, side * (WHEEL_Y + 3), low_z), (WHEEL_D + 5, WHEEL_W + 7, PLATE_T + 2), ""))
        s.append(("cut", "cyl", (WHEEL_X - 9, side * 38, low_z), (1.1, PLATE_T + 2, "z"), ""))      # motor bracket screws (spacing GUESS)
        s.append(("cut", "cyl", (WHEEL_X + 9, side * 38, low_z), (1.1, PLATE_T + 2, "z"), ""))
        s.append(("cut", "box", (BATTERY_X, BATTERY_Y + side * 21, low_z), (20, 3, PLATE_T + 2), ""))                 # battery strap slots
    for x, y in CASTERS:
        s.append(("cut", "cyl", (x, y, CASTER_H - (CASTER_H - (LOW_TOP - PLATE_T)) / 2), (12.0, CASTER_H - (LOW_TOP - PLATE_T) + 0.01, "z"), ""))  # seat: caster top at its height
        s.append(("cut", "cyl", (x - 7.5, y, low_z), (1.1, PLATE_T + 2, "z"), ""))                 # caster screws (15 mm apart: unverified)
        s.append(("cut", "cyl", (x + 7.5, y, low_z), (1.1, PLATE_T + 2, "z"), ""))
    for x, y in POSTS:
        s.append(("cut", "cyl", (x, y, low_z), (1.7, PLATE_T + 2, "z"), ""))
    P["plate_low"] = {"body": "base", "solids": s}

    # 2. top plate: head-turn servo stands on it in a low frame; arm-turn servo hangs under its right ear
    s = [("add", "cyl", (0, 0, top_z), (PLATE_R, PLATE_T, "z"), ""),
         ("add", "box", (sx, sy - 2, top_z), (S_W + 14, 34, PLATE_T), "")]
    frame_h = 12.0                                                                                  # low walls round the head-turn servo's foot
    fx, fy = hx, hy + RING_X
    for dx, dy, wx, wy in ((0, S_L / 2 + FIT + WALL / 2, S_W + 2 * FIT + 2 * WALL, WALL), (0, -(S_L / 2 + FIT + WALL / 2), S_W + 2 * FIT + 2 * WALL, WALL),
                           (S_W / 2 + FIT + WALL / 2, 0, WALL, S_L + 2 * FIT), (-(S_W / 2 + FIT + WALL / 2), 0, WALL, S_L + 2 * FIT)):
        s.append(("add", "box", (fx + dx, fy + dy, TOP_TOP + (frame_h + HEAD_PAD) / 2), (wx, wy, frame_h + HEAD_PAD), ""))
    s.append(("add", "box", (fx, fy, TOP_TOP + HEAD_PAD / 2), (S_W + 2 * FIT, S_L + 2 * FIT, HEAD_PAD), ""))    # pad under the servo
    s.append(("cut", "cyl", (hx, hy, TOP_TOP + HEAD_PAD - 2.5), (4.0, 5.02, "z"), ""))               # head servo's idler sinks into the pad
    s.append(("cut", "cyl", (sx, sy, top_z), (HORN_R + 1.5, PLATE_T + 2, "z"), ""))                 # arm-turn horn comes up through the plate
    for side in (1, -1):                                                                            # screws for the arm-servo strap
        s.append(("cut", "cyl", (sx + side * (S_W / 2 + 4.5), sy - S_OFF - 2, top_z), (1.7, PLATE_T + 2, "z"), ""))
        s.append(("cut", "cyl", (sx + side * (S_W / 2 + 4.5), sy + S_L - S_OFF + 2 - 8, top_z), (1.7, PLATE_T + 2, "z"), ""))
    for dx in (-24.5, 24.5):                                                                        # driver board hangs under the plate (49 x 58: which way unverified)
        for dy in (-29.0, 29.0):
            s.append(("cut", "cyl", (12 + dx, dy, top_z), (1.7, PLATE_T + 2, "z"), ""))
    for x, y in POSTS:
        s.append(("cut", "cyl", (x, y, top_z), (1.7, PLATE_T + 2, "z"), ""))
    s.append(("cut", "box", (hx - 22, hy, top_z), (8, 14, PLATE_T + 2), ""))                         # cables up to the head
    P["plate_top"] = {"body": "base", "solids": s}

    # 3. strap that holds the arm-turn servo up against the top plate (a U under the servo's two ends)
    servo_low = TOP_UNDER - S_TOP - S_BOT                                                           # underside of the servo body
    y0, y1 = sy - S_OFF - FIT, sy + S_L - S_OFF + FIT
    s = [("add", "box", (sx, (y0 + y1) / 2, servo_low - FIT - WALL / 2), (S_W + 2 * FIT, y1 - y0 + 2 * WALL, WALL), "")]
    for y in (y0 - WALL / 2, y1 + WALL / 2):
        s.append(("add", "box", (sx, y, (servo_low - FIT - WALL + TOP_UNDER) / 2), (S_W + 2 * FIT + 15, WALL, TOP_UNDER - servo_low + FIT + WALL), ""))
    s.append(("cut", "cyl", (sx, sy, servo_low - FIT - WALL / 2), (4.0, WALL + 2, "z"), ""))        # idler
    P["arm_servo_strap"] = {"body": "base", "solids": s}

    # 4. head yoke: turntable on the head-turn horn, two uprights, the nod servo outside the left one
    up_top = NOD_UP + 12
    s = [("add", "cyl", (0, 0, 2), (26.0, 4, "z"), ""),
         ("add", "box", (0, 0, 2), (24, 2 * (UPRIGHT_IN + 4), 4), "")]
    for side in (1, -1):
        s.append(("add", "box", (0, side * (UPRIGHT_IN + 2), up_top / 2), (24, 4, up_top), ""))
    s += _horn_holes((0, 0, 2), "z")
    s.append(("cut", "cyl", (0, UPRIGHT_IN + 2, NOD_UP), (HORN_R + 1, 6, "y"), ""))                 # nod horn comes through the left upright
    s.append(("cut", "cyl", (0, -(UPRIGHT_IN + 2), NOD_UP), (4.1, 6, "y"), ""))                     # pivot pin, right
    nod_y = UPRIGHT_IN + 4 + S_TOP                                                                  # nod servo's middle: body against the upright's outside
    lo, hi = NOD_UP - (S_L - S_OFF) - FIT, NOD_UP + S_OFF + FIT                                     # the servo body hangs down beside the upright
    for z in (lo - WALL / 2, hi + WALL / 2):                                                        # shelf under it and cap over it
        s.append(("add", "box", (0, UPRIGHT_IN + 4 + 13, z), (S_W + 2 * FIT + 2 * WALL, 26, WALL), ""))
    for x in (S_W / 2 + FIT + WALL / 2, -(S_W / 2 + FIT + WALL / 2)):
        s.append(("add", "box", (x, UPRIGHT_IN + 4 + 13, (lo + hi) / 2), (WALL, 26, hi - lo), ""))
    P["head_yoke"] = {"body": "head_pan", "solids": s}

    # 5. phone cradle: a bar behind the phone's back with a flat pad for the MagSafe mount,
    #    a shelf under the phone's foot, the nod horn on the left and a pivot pin on the right
    t, w, h = PHONE
    back = t / 2 + FIT                                                                              # the phone's back is on the +x side (camera side)
    s = [("add", "box", (back + 2, 0, 0), (4, 2 * (UPRIGHT_IN - 1.5), 28), ""),
         ("add", "cyl", (back + 2, 0, 0), (29.0, 4, "x"), ""),
         ("cut", "cyl", (back + 0.5, 0, 0), (28.2, 1.02, "x"), ""),                                  # seat for the mount's ring (54 mm ring; mount shape unverified)
         ("add", "box", (back + 2, 0, -(h / 4 + 7)), (4, 16, h / 2 - 14 + 2 * FIT), ""),             # spine down to the shelf
         ("add", "box", (0.5, 0, -(h / 2 + FIT + 1.5)), (t + 2 * FIT + 9, 40, 3), ""),               # shelf
         ("add", "box", (-(t / 2 + FIT + 1), 0, -(h / 2 - 1.5)), (2, 40, 6 + FIT), ""),              # low lip in front of the screen's bottom edge
         ("cut", "box", (0, 0, -(h / 2 + FIT + 1.5)), (t - 1, 14, 5), ""),                           # USB-C stays reachable
         ("add", "cyl", (0, UPRIGHT_IN - 2.25, 0), (HORN_R, 3.5, "y"), ""),                          # disc that bolts to the nod horn
         ("add", "box", (back / 2 + 1, UPRIGHT_IN - 2.25, 0), (back + 4, 3.5, 20), ""),
         ("add", "cyl", (0, -(UPRIGHT_IN + 1.5), 0), (3.9, 9, "y"), "nosim"),                        # pivot pin
         ("add", "box", (back / 2 + 1, -(UPRIGHT_IN - 2.5), 0), (back + 4, 2, 20), "")]
    s += _horn_holes((0, UPRIGHT_IN - 2.25, 0), "y")
    P["head_cradle"] = {"body": "head_nod", "solids": s}

    # 6. shoulder bracket: sits on the arm-turn horn; two uprights carry the lift servo's horn and idler
    floor = -SHOULDER_DROP + 1.5
    mid = (CHEEK_HORN + CHEEK_IDLER) / 2
    s = [("add", "cyl", (0, 0, floor), (14.0, 3, "z"), ""),
         ("add", "box", (0, mid, floor), (22, CHEEK_HORN - CHEEK_IDLER + 3, 3), "")]
    for y in (CHEEK_HORN, CHEEK_IDLER):
        s.append(("add", "box", (0, y, (floor + 1.5) / 2), (21, 3, -(floor + 1.5)), ""))
        s.append(("add", "cyl", (0, y, 0), (10.5, 3, "y"), ""))
    s += _horn_holes((0, 0, floor), "z") + _horn_holes((0, CHEEK_HORN, 0), "y")
    s.append(("cut", "cyl", (0, CHEEK_IDLER, 0), (3.1, 5, "y"), ""))
    P["shoulder_bracket"] = {"body": "arm_pan", "solids": s}

    # 7. upper arm: frame round the lift servo, a short beam, and a long fork that carries the elbow servo's
    #    horn and idler. The fork's bridge stays 40 mm+ from the elbow so the forearm can fold right back.
    bridge = L1 - 43.5
    s = _ring() + [("add", "box", ((36.2 + bridge) / 2, 0, 0), (bridge - 36.2 + 0.02, 22, 14), ""),
                   ("add", "box", (bridge + 3, mid, 0), (6, CHEEK_HORN - CHEEK_IDLER + 3, 16), "")]
    for y in (CHEEK_HORN, CHEEK_IDLER):
        s.append(("add", "box", (bridge + (L1 - bridge) / 2, y, 0), (L1 - bridge, 3, 16), ""))
        s.append(("add", "cyl", (L1, y, 0), (11.0, 3, "y"), ""))
    s += _horn_holes((L1, CHEEK_HORN, 0), "y")
    s.append(("cut", "cyl", (L1, CHEEK_IDLER, 0), (3.1, 5, "y"), ""))
    P["upper_arm"] = {"body": "upper", "solids": s}

    # 8. forearm: frame round the elbow servo, a beam, and a seat for the small wrist servo
    #    (small servo's shaft place and ears are not known: the seat is a placeholder)
    seat0 = L2 - 17.0
    s = _ring() + [("add", "box", ((36.2 + seat0 - 2.5) / 2, 0, 0), (seat0 - 2.5 - 36.2 + 0.02, 14, 10), ""),
                   ("add", "box", (seat0 - 1.25, 0, 0), (2.5, 14, C_W + 2 * FIT + 5), ""),
                   ("add", "box", (seat0 + C_L / 2, 0, C_W / 2 + FIT + 1.25), (C_L, 14, 2.5), ""),
                   ("add", "box", (seat0 + C_L / 2, 0, -(C_W / 2 + FIT + 1.25)), (C_L, 14, 2.5), "")]
    P["forearm"] = {"body": "fore", "solids": s}
    return P


def bought():
    hx, hy = HEAD_XY
    sx, sy = SHOULDER_XY
    B = {}
    B["servo_headturn"] = dict(_servo("z", (hx, hy, TOP_TOP + HEAD_PAD + S_BOT), ("y", 1), ["plate_top", "head_yoke"]), body="base")
    B["servo_armturn"] = dict(_servo("z", (sx, sy, TOP_UNDER - S_TOP), ("y", 1), ["plate_top", "arm_servo_strap", "shoulder_bracket"]), body="base")
    B["servo_nod"] = dict(_servo("-y", (0, UPRIGHT_IN + 4 + S_TOP, NOD_UP), ("z", -1), ["head_yoke", "head_cradle"]), body="head_pan")
    B["servo_lift"] = dict(_servo("y", (0, 0, 0), ("x", 1), ["upper_arm", "shoulder_bracket"]), body="upper")
    B["servo_elbow"] = dict(_servo("y", (0, 0, 0), ("x", 1), ["forearm", "upper_arm"]), body="fore")
    B["servo_wrist"] = {"body": "fore", "mates": ["forearm"], "solids": [("add", "box", (L2 - 17 + C_L / 2, 0, 0), (C_L, C_T, C_W), "")]}
    B["phone"] = {"body": "head_nod", "mates": ["head_cradle"], "solids": [("add", "box", (0, 0, 0), PHONE, "")]}
    B["battery"] = {"body": "base", "mates": ["plate_low"], "solids": [("add", "box", (BATTERY_X, BATTERY_Y, LOW_TOP + BATTERY[2] / 2), BATTERY, "")]}
    B["board"] = {"body": "base", "mates": ["plate_top"], "solids": [("add", "box", (12, 0, TOP_UNDER - 6 - 6.5), (BOARD[0], BOARD[1], 13.0), "")]}   # 6 mm spacers; 13 mm deep with parts (GUESS)
    for name, side in (("motor_l", 1), ("motor_r", -1)):
        B[name] = {"body": "base", "mates": ["plate_low"], "solids": [("add", "box", (WHEEL_X, side * (WHEEL_Y - WHEEL_W / 2 - 2 - MOTOR[1] / 2), LOW_TOP + MOTOR[2] / 2), MOTOR, "")]}
    for i, (x, y) in enumerate(POSTS):
        B[f"post_{i}"] = {"body": "base", "mates": ["plate_low", "plate_top"], "solids": [("add", "cyl", (x, y, (LOW_TOP + TOP_UNDER) / 2), (3.0, STANDOFF, "z"), "")]}
    return B
