"""Sizes of the phone head, in millimetres. Shared by the CAD script
(cad/head.py) and the simulator (sim/desk_sim.py), so both show the same
design. Change a number here, rerun cad/head.py, and both follow.
"""
# iPhone 16 Pro (Apple's published size and weight).
PHONE_W, PHONE_H, PHONE_T = 71.5, 149.6, 8.25
PHONE_MASS_G = 199
LENS_UP, LENS_SIDE = 55.0, 18.0      # main lens from the phone's centre (estimate from photos, not measured)

# Feetech STS3215 servo, measured from the arm's own 3D file
# (vendor/mujoco_menagerie/robotstudio_so101/assets/sts3215_03a_v1.stl).
SERVO_L, SERVO_W, SERVO_BODY = 45.4, 24.8, 28.8     # body; 39.6 high including both shaft bosses
SERVO_AXIS_OFFSET = 12.5             # output shaft from the body's centre, along its length
SERVO_HORN_FACE = 17.7               # horn's outer face from the body's centre, along the shaft
SERVO_HORN_D = 20.0
SERVO_BACK_BOSS = 5.0                # the idle boss on the side opposite the horn

# Design choices.
WALL = 3.0
FIT = 0.25                           # gap left around the servo and the phone for a printed fit
BASE_D, BASE_T = 110.0, 4.0
TURNTABLE_D, TURNTABLE_T = 56.0, 4.0
CRADLE_GAP = 1.5                     # air between the cradle and each upright
TILT_ABOVE_TURNTABLE = 88.0          # tilt axis above the turntable's underside
HORN_SCREW_CIRCLE_D, HORN_SCREW_D = 14.0, 2.2     # NOT VERIFIED: check against a real horn before printing

# Derived heights above the desk.
SERVO_FLOOR = BASE_T + SERVO_BACK_BOSS + 1.0                  # underside of the pan servo's body
PAN_HORN_HEIGHT = SERVO_FLOOR + SERVO_BODY / 2 + SERVO_HORN_FACE   # where the turntable sits
TILT_AXIS_HEIGHT = PAN_HORN_HEIGHT + TILT_ABOVE_TURNTABLE
CRADLE_OUTER_W = PHONE_W + 2 * (FIT + WALL)
UPRIGHT_GAP = CRADLE_OUTER_W + 2 * CRADLE_GAP                 # clear width between the two uprights
