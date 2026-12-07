"""Simulated body for the robot: SO-101 arm on a desk, plus a fixed "head"
camera standing in for the iPhone. Uses MuJoCo and Google DeepMind's SO-101
model (vendor/mujoco_menagerie/robotstudio_so101).

Units: metres, radians. World frame: arm base at the origin, x forward,
y left, z up, desk surface at z = 0.

Used by sim/test_reach.py, sim/test_pick.py and sim/test_loop.py.
"""
import os

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARM_DIR = os.path.join(ROOT, "vendor", "mujoco_menagerie", "robotstudio_so101")
BUILD = os.path.join(ROOT, "build", "sim")
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
CAM_W, CAM_H, CAM_FOVY = 1280, 960, 55.0     # roughly the iPhone main camera, 4:3
ROOM = os.environ.get("ROBOT_SCENE") == "room"       # draw the scene in the photographed room (sim/render_real.py)
CAM_POS = np.array([-0.04, 0.12, 0.40])      # head camera: above the base, a little to the left
CAM_LOOK_AT = np.array([0.22, 0.02, 0.0])
COLOURS = {"red": "0.75 0.12 0.12 1", "blue": "0.12 0.25 0.75 1", "green": "0.12 0.5 0.18 1",
           "yellow": "0.88 0.75 0.12 1", "orange": "0.88 0.44 0.06 1", "purple": "0.44 0.18 0.63 1"}
ROLL = 1.584            # wrist roll used for every grasp (jaws open sideways)
LOOK_POSE = np.array([1.9, -0.6, 0.6, 0.6, ROLL])    # arm raised and swung aside, out of view
GRIP_OPEN, GRIP_CLOSED = 1.2, -0.17
STEP_HOOK = None        # set to a function(model, data) to be called every simulation step (for videos)
OVERVIEW_POS, OVERVIEW_LOOK_AT = np.array([0.05, 0.80, 0.50]), np.array([0.08, 0.0, 0.07])
# The phone head: a mast with two servos (same type as the arm's) that turn
# the phone left-right (pan) and up-down (tilt). None = fixed camera (old).
# Set with set_head(). All sizes in metres.
HEAD = None
PHONE_SIZE = (0.0715, 0.1496, 0.00825)       # iPhone 16 Pro: width, height, thickness
PHONE_MASS = 0.199
LENS_UP, LENS_SIDE = 0.055, 0.018            # main lens: above and beside the phone's centre
SHOW_PHONE = False      # draw the phone and a stand, and add an outside "overview" camera


def set_camera(pos, look_at, width=CAM_W, height=CAM_H, fovy=CAM_FOVY):
    """Change the head camera for scenes built after this call. fovy is the
    top-to-bottom viewing angle in degrees."""
    global CAM_POS, CAM_LOOK_AT, CAM_W, CAM_H, CAM_FOVY
    CAM_POS, CAM_LOOK_AT = np.array(pos, float), np.array(look_at, float)
    CAM_W, CAM_H, CAM_FOVY = width, height, fovy


def set_head(pos=(-0.10, 0.10), tilt_axis_height=0.125, facing=None):
    """Use the rotate-and-tilt phone head for scenes built after this call.
    pos: where the mast stands on the desk (x, y). tilt_axis_height: height of
    the tilt axis, which passes through the phone's centre so the phone is
    balanced on it. facing: direction (radians, 0 = +x) the head faces at
    pan 0; default = towards the middle of the arm's working area.
    The picture is upright (960 x 1280)."""
    global HEAD, CAM_W, CAM_H, CAM_FOVY
    if facing is None:
        facing = float(np.arctan2(0.0 - pos[1], 0.22 - pos[0]))
    HEAD = {"pos": tuple(pos), "tilt_axis_height": tilt_axis_height, "facing": facing}
    CAM_W, CAM_H, CAM_FOVY = 960, 1280, 69.0


def _head_xml():
    w, h, t = PHONE_SIZE
    x, y = HEAD["pos"]
    top = HEAD["tilt_axis_height"]
    c, s_ = np.cos(HEAD["facing"]), np.sin(HEAD["facing"])
    grey, dark = 'rgba="0.55 0.55 0.58 1"', 'rgba="0.15 0.15 0.17 1"'
    off = 'contype="0" conaffinity="0"'
    # Servo body: 45 x 25 x 35 mm, 55 g (STS3215, sizes from memory of the data sheet).
    return f"""
    <body name="head_base" pos="{x} {y} 0" xyaxes="{c} {s_} 0 {-s_} {c} 0">
      <geom name="head_plate" type="cylinder" pos="0 0 0.002" size="0.045 0.002" {grey} {off}/>
      <geom name="head_pan_servo" type="box" pos="0 0 0.0215" size="0.0225 0.0125 0.0175" {dark} {off}/>
      <body name="head_pan" pos="0 0 0.04">
        <joint name="head_pan" type="hinge" axis="0 0 1" range="-2.6 2.6" class="sts3215"/>
        <inertial pos="0 0 {(top - 0.04) / 2}" mass="0.12" diaginertia="0.0001 0.0001 0.00005"/>
        <geom name="head_turntable" type="cylinder" pos="0 0 0.002" size="0.03 0.002" {grey} {off}/>
        <geom name="head_arm_l" type="box" pos="-0.012 {w / 2 + 0.008} {(top - 0.04) / 2 + 0.006}"
          size="0.006 0.003 {(top - 0.04) / 2 + 0.006}" {grey} {off}/>
        <geom name="head_arm_r" type="box" pos="-0.012 {-w / 2 - 0.008} {(top - 0.04) / 2 + 0.006}"
          size="0.006 0.003 {(top - 0.04) / 2 + 0.006}" {grey} {off}/>
        <geom name="head_tilt_servo" type="box" pos="-0.012 {w / 2 + 0.024} {top - 0.04}"
          size="0.0175 0.0125 0.0225" {dark} {off}/>
        <body name="head_tilt" pos="0 0 {top - 0.04}">
          <joint name="head_tilt" type="hinge" axis="0 1 0" range="-0.6 1.0" class="sts3215"/>
          <inertial pos="0 0 0" mass="{PHONE_MASS + 0.05}"
            diaginertia="{(PHONE_MASS + 0.05) * (h * h + w * w) / 12} {(PHONE_MASS + 0.05) * h * h / 12} {(PHONE_MASS + 0.05) * w * w / 12}"/>
          <geom name="phone" type="box" size="{t / 2} {w / 2} {h / 2}" rgba="0.08 0.08 0.1 1" {off}/>
          <geom name="phone_cradle" type="box" pos="-0.007 0 0" size="0.003 {w / 2 + 0.005} 0.03" {grey} {off}/>
          <geom name="phone_lens" type="cylinder" pos="{t / 2} {LENS_SIDE} {LENS_UP}" size="0.008 0.001"
            euler="0 1.5708 0" rgba="0.3 0.3 0.35 1" {off}/>
          <camera name="head" pos="{t / 2 + 0.003} {LENS_SIDE} {LENS_UP}" fovy="{CAM_FOVY}" xyaxes="0 -1 0 0 0 1"/>
        </body>
      </body>
    </body>"""


def aim_head(model, data, pan, tilt, seconds=0.8, settle=0.4):
    """Turn the head: pan left (+) / right (-), tilt down (+) / up (-), radians."""
    pan_id, tilt_id = model.actuator("head_pan").id, model.actuator("head_tilt").id
    start = data.ctrl[[pan_id, tilt_id]].copy()
    steps = int(seconds / model.opt.timestep)
    for i in range(steps + int(settle / model.opt.timestep)):
        blend = min((i + 1) / steps, 1.0)
        blend = blend * blend * (3 - 2 * blend)
        data.ctrl[[pan_id, tilt_id]] = start + blend * (np.array([pan, tilt]) - start)
        mujoco.mj_step(model, data)
        if STEP_HOOK:
            STEP_HOOK(model, data)


def head_angles_for(model, data, target):
    """Pan and tilt that put the world point `target` in the middle of the picture."""
    x, y = HEAD["pos"]
    dx, dy = target[0] - x, target[1] - y
    pan = np.arctan2(dy, dx) - HEAD["facing"]
    pan = (pan + np.pi) % (2 * np.pi) - np.pi
    # The lens sits beside the pan axis; correct the pan for that sideways offset.
    reach = np.hypot(dx, dy)
    pan -= np.arcsin(np.clip(LENS_SIDE / max(reach, 1e-6), -1, 1))
    # Tilt: the lens swings on an arm of length LENS_UP about the tilt axis. Two rounds are enough.
    tilt = 0.0
    for _ in range(3):
        lens_z = HEAD["tilt_axis_height"] + LENS_UP * np.cos(tilt)
        lens_r = LENS_UP * np.sin(tilt)
        tilt = np.arctan2(lens_z - target[2], max(reach - lens_r, 1e-6))
    return float(pan), float(tilt)


def _camera_axes():
    forward = CAM_LOOK_AT - CAM_POS
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return right, up


def build(objects):
    """objects: list of dicts {name, colour, shape: box|cylinder, pos: (x, y), half: half-width,
    height}. Returns (model, data)."""
    os.makedirs(BUILD, exist_ok=True)
    for name in ("so101.xml", "assets"):
        link = os.path.join(BUILD, name)
        if not os.path.lexists(link):
            os.symlink(os.path.join(ARM_DIR, name), link)
    right, up = _camera_axes()
    bodies = ""
    if SHOW_PHONE and not HEAD:
        # The phone as a dark slab behind the camera (iPhone 16 Pro: 71.5 x 149.6
        # x 8.25 mm), lens near its top corner, on a post. Looks only: nothing
        # can bump into it, and it sits behind the lens so the camera never sees it.
        forward = np.cross(up, right)
        o_forward = OVERVIEW_LOOK_AT - OVERVIEW_POS
        o_forward = o_forward / np.linalg.norm(o_forward)
        o_right = np.cross(o_forward, [0, 0, 1.0])
        o_right = o_right / np.linalg.norm(o_right)
        o_up = np.cross(o_right, o_forward)
        centre = CAM_POS - up * 0.055 + right * 0.018 - forward * 0.007
        foot = centre - up * 0.0748
        bodies += f"""
    <geom name="phone" type="box" pos="{centre[0]} {centre[1]} {centre[2]}" size="0.03575 0.0748 0.004"
      xyaxes="{right[0]} {right[1]} {right[2]} {up[0]} {up[1]} {up[2]}" rgba="0.1 0.1 0.12 1"
      contype="0" conaffinity="0"/>
    <geom name="phone_post" type="cylinder" fromto="{foot[0]} {foot[1]} 0 {foot[0]} {foot[1]} {max(foot[2], 0.005)}"
      size="0.006" rgba="0.5 0.5 0.5 1" contype="0" conaffinity="0"/>
    <geom name="phone_foot" type="cylinder" pos="{foot[0]} {foot[1]} 0.002" size="0.03 0.002"
      rgba="0.5 0.5 0.5 1" contype="0" conaffinity="0"/>
    <camera name="overview" pos="{OVERVIEW_POS[0]} {OVERVIEW_POS[1]} {OVERVIEW_POS[2]}" fovy="42"
      xyaxes="{o_right[0]} {o_right[1]} {o_right[2]} {o_up[0]} {o_up[1]} {o_up[2]}"/>"""
    for o in objects:
        if o["shape"] == "pad":       # a flat coloured mat fixed to the desk, to put things on
            bodies += f"""
    <geom name="{o['name']}" type="box" pos="{o['pos'][0]} {o['pos'][1]} 0.001"
      size="{o['half']} {o['half']} 0.001" rgba="{COLOURS[o['colour']]}" contype="0" conaffinity="0"/>"""
            continue
        size = (f"{o['half']} {o['half']} {o['height'] / 2}" if o["shape"] == "box"
                else f"{o['half']} {o['height'] / 2}")
        bodies += f"""
    <body name="{o['name']}" pos="{o['pos'][0]} {o['pos'][1]} {o['height'] / 2 + 0.001}">
      <freejoint/>
      <geom name="{o['name']}" type="{o['shape']}" size="{size}" mass="0.02" condim="4"
        friction="1.5 0.05 0.003" rgba="{COLOURS[o['colour']]}" contype="2" conaffinity="1"
        solref="0.01 1"/>
    </body>"""
    fixed_camera = "" if HEAD else (
        f'<camera name="head" pos="{CAM_POS[0]} {CAM_POS[1]} {CAM_POS[2]}" fovy="{CAM_FOVY}" '
        f'xyaxes="{right[0]} {right[1]} {right[2]} {up[0]} {up[1]} {up[2]}"/>')
    head_motors = """
  <actuator>
    <position class="sts3215" name="head_pan" joint="head_pan" ctrlrange="-2.6 2.6"/>
    <position class="sts3215" name="head_tilt" joint="head_tilt" ctrlrange="-0.6 1.0"/>
  </actuator>""" if HEAD else ""
    overview = ""
    if HEAD:
        o_forward = OVERVIEW_LOOK_AT - OVERVIEW_POS
        o_forward = o_forward / np.linalg.norm(o_forward)
        o_right = np.cross(o_forward, [0, 0, 1.0])
        o_right = o_right / np.linalg.norm(o_right)
        o_up = np.cross(o_right, o_forward)
        overview = (f'\n    <camera name="overview" pos="{OVERVIEW_POS[0]} {OVERVIEW_POS[1]} {OVERVIEW_POS[2]}" '
                    f'fovy="42" xyaxes="{o_right[0]} {o_right[1]} {o_right[2]} {o_up[0]} {o_up[1]} {o_up[2]}"/>')
    xml = f"""<mujoco model="desk">
  <include file="so101.xml"/>
  <visual>
    <headlight diffuse="0.35 0.35 0.35" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global offwidth="{CAM_W}" offheight="{CAM_H}"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="flat" rgb1="0.75 0.75 0.72" rgb2="0.75 0.75 0.72" width="64" height="384"/>
    <material name="desk" rgba="0.62 0.52 0.40 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true" diffuse="0.4 0.4 0.4"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="desk"/>
    {fixed_camera}{bodies}{_head_xml() if HEAD else ""}{overview}
  </worldbody>{head_motors}
</mujoco>"""
    if ROOM:                                # ROBOT_SCENE=room: the same scene in the photographed room (looks only)
        import render_real
        xml = render_real.dress(xml)
    path = os.path.join(BUILD, "desk.xml")
    open(path, "w").write(xml)
    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)
    set_arm(model, data, LOOK_POSE, GRIP_OPEN)
    return model, data


def set_arm(model, data, q, grip):
    """Put the arm at joint angles q instantly (no motion) and hold it there."""
    data.qpos[:5], data.qpos[5] = q, grip
    data.qvel[:6] = 0
    data.ctrl[:5], data.ctrl[5] = q, grip
    mujoco.mj_forward(model, data)


class Camera:
    """The head camera: colour picture, depth picture, and pixel -> 3D position."""

    def __init__(self, model):
        self.model = model
        self.renderer = mujoco.Renderer(model, CAM_H, CAM_W)
        self.focal = (CAM_H / 2) / np.tan(np.radians(CAM_FOVY) / 2)   # in pixels

    def colour(self, data):
        if ROOM:                            # colour from the Filament renderer; depth stays with the classic one
            import render_real
            if getattr(self, "real", None) is None:
                self.real = render_real.Real(self.model)
            return self.real.picture(data, "head", CAM_W, CAM_H)
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(data, camera="head")
        return self.renderer.render().copy()

    def depth(self, data):
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera="head")
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return depth

    def pixel_to_world(self, data, u, v, depth_m):
        """3D world position of pixel (u, v) whose depth (distance along the
        camera's viewing axis) is depth_m."""
        cam = data.cam(self.model.camera("head").id)
        local = np.array([(u - CAM_W / 2) / self.focal * depth_m,
                          -(v - CAM_H / 2) / self.focal * depth_m, -depth_m])
        return cam.xpos + cam.xmat.reshape(3, 3) @ local

    def world_points(self, data, depth):
        """World position of every pixel: array of shape (height, width, 3)."""
        cam = data.cam(self.model.camera("head").id)
        u, v = np.meshgrid(np.arange(CAM_W), np.arange(CAM_H))
        local = np.stack([(u - CAM_W / 2) / self.focal * depth,
                          -(v - CAM_H / 2) / self.focal * depth, -depth], axis=-1)
        return cam.xpos + local @ cam.xmat.reshape(3, 3).T

    def object_top_centre(self, data, depth, u, v, min_height=0.008, top_band=0.005):
        """Grasp position for the object under pixel (u, v), from depth alone.
        Grows a region of connected pixels that stand above the desk and are
        next to each other in 3D, starting at (u, v), then returns the centre of that region's top face.
        Returns None if the pixel is on the bare desk."""
        points = self.world_points(data, depth)
        above = points[..., 2] > min_height
        ui, vi = int(min(max(u, 0), CAM_W - 1)), int(min(max(v, 0), CAM_H - 1))
        if not above[vi, ui]:
            return None
        region = np.zeros_like(above)
        stack = [(vi, ui)]
        region[vi, ui] = True
        while stack:
            r, c = stack.pop()
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if (0 <= rr < CAM_H and 0 <= cc < CAM_W and above[rr, cc] and not region[rr, cc]
                        # same surface only: a jump in 3D means another object behind this one
                        and np.linalg.norm(points[rr, cc] - points[r, c]) < 0.006):
                    region[rr, cc] = True
                    stack.append((rr, cc))
        heights = points[..., 2][region]
        top = region & (points[..., 2] > heights.max() - top_band)
        return points[top].mean(axis=0)

    def world_to_pixel(self, data, p):
        cam = data.cam(self.model.camera("head").id)
        local = cam.xmat.reshape(3, 3).T @ (np.asarray(p) - cam.xpos)
        return (CAM_W / 2 + self.focal * local[0] / -local[2],
                CAM_H / 2 - self.focal * local[1] / -local[2])


def solve_ik(model, target, start=None, iterations=200):
    """Joint angles (5) that put the gripper frame at `target` with the gripper
    pointing straight down. Wrist roll stays at ROLL. Returns (q, error_m)."""
    scratch = mujoco.MjData(model)
    site = model.site("gripperframe").id
    q = np.array(start if start is not None else [0, 0, 0.5, 1.2, ROLL], dtype=float)
    q[4] = ROLL
    low, high = model.jnt_range[:4, 0], model.jnt_range[:4, 1]
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(iterations):
        scratch.qpos[:5] = q
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        pos_error = target - scratch.site_xpos[site]
        approach = scratch.site_xmat[site].reshape(3, 3)[:, 0]       # site x axis
        rot_error = np.cross(approach, [0, 0, -1.0])
        if np.linalg.norm(pos_error) < 2e-4 and np.linalg.norm(rot_error) < 2e-3:
            break
        mujoco.mj_jacSite(model, scratch, jacp, jacr, site)
        jac = np.vstack([jacp[:, :4], 0.1 * jacr[:, :4]])
        error = np.concatenate([pos_error, 0.1 * rot_error])
        step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
        q[:4] = np.clip(q[:4] + np.clip(step, -0.2, 0.2), low, high)
    scratch.qpos[:5] = q
    mujoco.mj_kinematics(model, scratch)
    return q, float(np.linalg.norm(target - scratch.site_xpos[site]))


def move(model, data, q, grip, seconds=1.0, settle=0.3):
    """Drive the motors smoothly to joint angles q and gripper value grip."""
    start_q, start_grip = data.ctrl[:5].copy(), data.ctrl[5]
    steps = int(seconds / model.opt.timestep)
    for i in range(steps):
        blend = (i + 1) / steps
        blend = blend * blend * (3 - 2 * blend)                      # ease in and out
        data.ctrl[:5] = start_q + blend * (np.asarray(q) - start_q)
        data.ctrl[5] = start_grip + blend * (grip - start_grip)
        mujoco.mj_step(model, data)
        if STEP_HOOK:
            STEP_HOOK(model, data)
    for _ in range(int(settle / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if STEP_HOOK:
            STEP_HOOK(model, data)


def gripper_position(model, data):
    return data.site_xpos[model.site("gripperframe").id].copy()


APPROACH_Z, GRASP_Z, LIFT_Z = 0.065, 0.028, 0.065   # top-down reach ends near 7 cm height


def pick(model, data, x, y):
    """Top-down pick at desk position (x, y): above, down, close, lift.
    Returns False if the arm cannot reach the point."""
    plan = []
    start = None
    for z in (APPROACH_Z, GRASP_Z, LIFT_Z):
        q, error = solve_ik(model, np.array([x, y, z]), start)
        if error > 0.003:
            return False
        plan.append(q)
        start = q
    move(model, data, plan[0], GRIP_OPEN, seconds=1.5)
    move(model, data, plan[1], GRIP_OPEN, seconds=1.0)
    move(model, data, plan[1], GRIP_CLOSED, seconds=0.8)
    move(model, data, plan[2], GRIP_CLOSED, seconds=1.0, settle=1.0)
    return True


def random_objects(rng, count=3):
    """`count` small blocks at random desk positions inside the arm's reach,
    at least 6 cm apart. Each has a unique colour."""
    # Not yellow: the arm itself is yellow, so "the yellow block" is ambiguous.
    colours = rng.sample([c for c in COLOURS if c != "yellow"], count)
    objects = []
    for colour in colours:
        while True:
            pos = (rng.uniform(0.17, 0.27), rng.uniform(-0.13, 0.13))
            if np.hypot(pos[0] - 0.039, pos[1]) > 0.215:      # beyond top-down reach
                continue
            if all(np.hypot(pos[0] - o["pos"][0], pos[1] - o["pos"][1]) > 0.06 for o in objects):
                break
        shape = rng.choice(["box", "cylinder"])
        objects.append({"name": f"{colour}_{shape}", "colour": colour, "shape": shape, "pos": pos,
                        "half": 0.0125, "height": 0.05,
                        "words": f"the {colour} {'block' if shape == 'box' else 'cylinder'}"})
    return objects


def carry_to_look_pose(model, data):
    """Swing the arm aside (holding whatever it holds) so the camera can see."""
    move(model, data, LOOK_POSE, GRIP_CLOSED, seconds=1.5, settle=0.5)


def place(model, data, x, y):
    """Put the held object down at desk position (x, y): above, down, open, up.
    Returns False if the arm cannot reach the point."""
    plan, start = [], None
    for z in (LIFT_Z, GRASP_Z + 0.004, LIFT_Z):
        q, error = solve_ik(model, np.array([x, y, z]), start)
        if error > 0.003:
            return False
        plan.append(q)
        start = q
    move(model, data, plan[0], GRIP_CLOSED, seconds=1.5)
    move(model, data, plan[1], GRIP_CLOSED, seconds=1.0)
    move(model, data, plan[1], GRIP_OPEN, seconds=0.8)
    move(model, data, plan[2], GRIP_OPEN, seconds=1.0)
    move(model, data, LOOK_POSE, GRIP_OPEN, seconds=1.5, settle=1.0)
    return True


def random_task(rng):
    """Two blocks and one drop-off pad, all different colours, inside reach."""
    while True:
        items = _try_task(rng)
        if items:
            return items


def _try_task(rng):
    colours = rng.sample([c for c in COLOURS if c != "yellow"], 3)
    items = []

    def free_spot(clearance):
        for _ in range(200):
            pos = (rng.uniform(0.17, 0.26), rng.uniform(-0.12, 0.12))
            if np.hypot(pos[0] - 0.039, pos[1]) > 0.205:
                continue
            if all(np.hypot(pos[0] - o["pos"][0], pos[1] - o["pos"][1]) > clearance for o in items):
                return pos
        return None          # no room left: the caller starts the scene again

    items.append({"name": f"{colours[0]}_pad", "colour": colours[0], "shape": "pad",
                  "pos": free_spot(0), "half": 0.035, "words": f"the {colours[0]} pad"})
    if items[0]["pos"] is None:
        return None
    for colour in colours[1:]:
        shape = rng.choice(["box", "cylinder"])
        pos = free_spot(0.085)
        if pos is None:
            return None
        items.append({"name": f"{colour}_{shape}", "colour": colour, "shape": shape,
                      "pos": pos, "half": 0.0125, "height": 0.05,
                      "words": f"the {colour} {'block' if shape == 'box' else 'cylinder'}"})
    return items
