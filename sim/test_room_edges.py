#!/usr/bin/env python3
"""Edge cases for the robot BODY in a room copied from a phone scan: mobility, stability, size (experiment E22).

    .venv/bin/python sim/test_room_edges.py build/twin/<scan> [--label NAME] [--set KEY=VALUE ...] [--cases spin,dash,sill,pass]
    live:  ROBOT_WATCH=4 .venv/bin/mjpython sim/test_room_edges.py build/twin/<scan> --cases spin

--set tries a body change in the simulator only (cad/frame_parts.py is not touched), e.g.
    --set WHEEL_R=0.030          wheel radius (m)              --set WHEEL_Y=0.050   half the wheel spacing (m)
    --set WHEEL_TORQUE=0.08      wheel motor torque (N.m)      --set MASS.base=0.25  a part's mass (kg)
    --set PAYLOAD=0.045          carried weight in the tests (kg, default 0.100)
    --set CASTER_LAYOUT=diamond  one caster ahead in the middle and one behind instead of two ahead + skid
    --set CASTER_R=0.016         caster radius (m)             --set 'SHOULDER=[0.008,-0.035,0.097]'  arm mount (m)

Spots are drawn (seed 0) from three sections of the free floor, by distance to anything occupied: open (>= 0.35 m),
near (0.20-0.35 m), tight (0.12-0.20 m). Cases (pass lines registered in docs/EXPERIMENTS.md E22):
  spin  turn 360 deg in place, arm carrying close: nothing > 10 mm into a room box, tilt < 10 deg
  dash  0.26 m/s towards free floor for 0.6 s, then full reverse, arm out ahead with the payload: tilt < 10 deg
  sill  a door sill across the way (5, 8, 12, 15 mm) at 0.12 m/s, arm carrying: crossed 30 cm on, tilt < 15 deg
  pass  straight drive between two spots in the tight section: within 3 cm of the goal, nothing > 10 mm into a box
  sillmax  the highest sill crossed (1 mm steps) at the first open spot: a graded number to compare designs
  turnfast full-speed spin both ways and a tight full-speed curve, arm reaching out right with the payload: tilt < 10 deg
  stall    drive into the nearest furniture at 0.15 m/s and keep pushing 6 s: tilt < 10 deg and the body rises < 10 mm
Also: footprint (length x width x height, arm folded, head up), mass, and the share of the weight on each wheel and caster
(standing, arm carrying the payload): too little on the wheels means no grip to climb. All positions are TRUE simulator values.
Writes logs/room-edges-<label>-<time>.json.
"""
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import robot_v3 as bot
import test_twin_drive as twin

bot.set_parts("prototype")
args = sys.argv[1:]
ROOM = Path(args[0])
LABEL = args[args.index("--label") + 1] if "--label" in args else "baseline"
CASES = (args[args.index("--cases") + 1] if "--cases" in args else "spin,dash,sill,pass,sillmax,turnfast,stall").split(",")
SETS = [args[i + 1] for i, a in enumerate(args) if a == "--set"]
PAYLOAD = 0.100
for s in SETS:                                                    # sim-only body changes
    key, val = s.split("=", 1)
    if key == "PAYLOAD":
        PAYLOAD = float(val)
    elif key.startswith("MASS."):
        bot.PROTOTYPE_MASS[key[5:]] = float(val)
        bot.MASS[key[5:]] = float(val)
    else:
        old = getattr(bot, key)
        setattr(bot, key, type(old)(json.loads(val)) if isinstance(old, tuple) else val if isinstance(old, str) else float(val))
FULL = 12.0 * 0.0215 / bot.WHEEL_R                              # wheel speed for 0.26 m/s at any wheel size
NOD = math.radians(50)
CARRY = np.array(bot.arm_angles(*bot.CARRY_AT, 0.09), float)
FAR = next(np.array(q, float) for q in (bot.arm_angles(x / 100, bot.SHOULDER[1], 0.06) for x in range(30, 8, -1)) if q is not None)

SIDE = next((np.array(q, float) for q in (bot.arm_angles(0.02, -y / 100, 0.06) for y in range(34, 8, -1)) if q is not None), FAR)
grid = np.load(ROOM / "room-grid.npz")
CELL, ORIGIN = float(grid["cell"]), grid["origin"]
FREE = grid["floor"] & ~grid["occupied"]
DIST = ndimage.distance_transform_edt(~grid["occupied"]) * CELL   # to the nearest occupied cell
rng = np.random.default_rng(0)


def centre(c):
    return ORIGIN + (np.asarray(c) + 0.5) * CELL


def clear_at(x, y):
    c = np.floor((np.array([x, y]) - ORIGIN) / CELL).astype(int)
    if (c < 0).any() or (c >= DIST.shape).any() or not FREE[c[0], c[1]]:
        return 0.0
    return float(DIST[c[0], c[1]])


def spots(lo, hi, n):
    cells = np.argwhere(FREE & (DIST >= lo) & (DIST < hi))
    if len(cells) == 0:
        return []
    pick = cells[rng.choice(len(cells), size=min(n, len(cells)), replace=False)]
    return [tuple(centre(c)) for c in pick]


SECTIONS = {"open": spots(0.35, 9, 4), "near": spots(0.20, 0.35, 4), "tight": spots(0.12, 0.20, 4)}


def free_heading(x, y, reach=0.5):
    """The heading with the most free floor ahead (sampled to `reach`)."""
    return float(max(np.linspace(-math.pi, math.pi, 24, endpoint=False),
                     key=lambda h: sum(clear_at(x + r * math.cos(h + a), y + r * math.sin(h + a)) > 0.10
                                       for r in np.arange(0.15, reach, 0.05) for a in (-0.25, 0, 0.25))))


class Run:
    """A room scene with the robot placed; tracks deepest contact with room boxes and most tilt."""

    def __init__(self, x, y, h, arm, payload=0.0, extra=""):
        self.model, self.data = twin.scene(ROOM, extra=extra, arm=arm, nod=NOD, payload=payload)
        m, d = self.model, self.data
        q = d.joint("base").qpos
        q[0], q[1], q[3:7] = x, y, (math.cos(h / 2), 0, 0, math.sin(h / 2))
        mujoco.mj_forward(m, d)
        self.boxes = {g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("room_box")}
        self.robot = set(range(m.body("base").id, m.nbody))
        self.deepest, self.tilt = 0.0, 0.0
        bot.STEP_HOOK = self.hook
        bot.step(m, d, 0.4)
        self.deepest, self.tilt = 0.0, 0.0                         # settling does not count

    def hook(self, m, d):
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in self.boxes and m.geom_bodyid[c.geom2] in self.robot) or \
               (c.geom2 in self.boxes and m.geom_bodyid[c.geom1] in self.robot):
                self.deepest = max(self.deepest, -c.dist)
        self.tilt = max(self.tilt, bot.base_tilt_deg(d))

    def result(self, **more):
        bot.STEP_HOOK = None
        return dict(deepest_mm=round(self.deepest * 1000, 1), tilt_deg=round(self.tilt, 1), **more)


def case_spin():
    out = []
    for section, pts in SECTIONS.items():
        for x, y in pts:
            r = Run(x, y, free_heading(x, y), CARRY, PAYLOAD)
            h0 = bot.base_pose(r.data)[2]
            for k in range(1, 5):
                bot.turn_to(r.model, r.data, h0 + k * math.pi / 2)
            res = r.result(section=section, at=[round(x, 2), round(y, 2)])
            res["pass"] = res["deepest_mm"] <= 10 and res["tilt_deg"] < 10
            out.append(res)
    return out


def case_dash():
    out = []
    for section, pts in SECTIONS.items():
        for x, y in pts:
            r = Run(x, y, free_heading(x, y), FAR, PAYLOAD)
            bot.wheels(r.data, FULL, FULL)
            bot.step(r.model, r.data, 0.6)
            bot.wheels(r.data, -FULL, -FULL)
            bot.step(r.model, r.data, 0.6)
            bot.wheels(r.data, 0, 0)
            bot.step(r.model, r.data, 0.6)
            res = r.result(section=section, at=[round(x, 2), round(y, 2)], upright_end=bool(bot.base_tilt_deg(r.data) < 10))
            res["pass"] = res["tilt_deg"] < 10
            out.append(res)
    return out


def case_sill():
    out = []
    pts = SECTIONS["open"][:2] + SECTIONS["near"][:2]
    for mm in (5, 8, 12, 15):
        for x, y in pts:
            h = free_heading(x, y, 0.7)
            t = mm / 1000
            ax, ay = x + 0.20 * math.cos(h), y + 0.20 * math.sin(h)            # 20 cm ahead of the body's middle
            sill = (f'<geom name="sill" type="box" pos="{ax:.4f} {ay:.4f} {t / 2:.4f}" size="0.025 0.30 {t / 2:.4f}" '
                    f'euler="0 0 {h:.4f}" contype="1" conaffinity="1" rgba="0.55 0.4 0.25 1" friction="0.8 0.01 0.0001"/>')
            r = Run(x, y, h, CARRY, PAYLOAD, extra=sill)
            x0 = np.array(bot.base_pose(r.data)[:2])
            v = 0.12 / bot.WHEEL_R
            bot.wheels(r.data, v, v)
            moved = 0.0
            for _ in range(60):                                                # up to 6 s
                bot.step(r.model, r.data, 0.1)
                moved = float(np.dot(np.array(bot.base_pose(r.data)[:2]) - x0, [math.cos(h), math.sin(h)]))
                if moved > 0.50:
                    break
            bot.wheels(r.data, 0, 0)
            res = r.result(sill_mm=mm, at=[round(x, 2), round(y, 2)], moved_m=round(moved, 3))
            res["pass"] = moved > 0.50 and res["tilt_deg"] < 15
            out.append(res)
    return out


def case_turnfast():
    """Full-speed spin one way then the other, and a tight full-speed curve, arm reaching out to the right with the payload."""
    out = []
    for section, pts in SECTIONS.items():
        for x, y in pts[:2]:
            r = Run(x, y, free_heading(x, y), SIDE, PAYLOAD)
            bot.wheels(r.data, -FULL, FULL)
            bot.step(r.model, r.data, 1.2)
            bot.wheels(r.data, FULL, -FULL)
            bot.step(r.model, r.data, 1.2)
            bot.wheels(r.data, FULL, 0.3 * FULL)                                # curve to the right, load on the outside... and inside
            bot.step(r.model, r.data, 1.0)
            bot.wheels(r.data, 0, 0)
            bot.step(r.model, r.data, 0.6)
            res = r.result(section=section, at=[round(x, 2), round(y, 2)])
            res["pass"] = res["tilt_deg"] < 10 and res["deepest_mm"] <= 10
            out.append(res)
    return out


def case_stall():
    """Drive into the nearest furniture at 0.15 m/s and keep pushing 6 s (no stall stop): does it ride up or tip?"""
    out = []
    occ = np.argwhere(grid["occupied"])
    for section in ("near", "tight"):
        for x, y in SECTIONS[section]:
            o = centre(occ[np.argmin(np.hypot(*(centre(occ) - [x, y]).T))])
            h = math.atan2(o[1] - y, o[0] - x)
            r = Run(x, y, h, bot.FOLD)
            z0 = r.data.body("base").xpos[2]
            v = 0.15 / bot.WHEEL_R
            bot.wheels(r.data, v, v)
            rise = 0.0
            for _ in range(60):
                bot.step(r.model, r.data, 0.1)
                rise = max(rise, r.data.body("base").xpos[2] - z0)
            bot.wheels(r.data, 0, 0)
            res = r.result(section=section, at=[round(x, 2), round(y, 2)], rise_mm=round(rise * 1000, 1))
            res["pass"] = res["tilt_deg"] < 10 and rise < 0.01
            out.append(res)
    return out


def crosses(x, y, h, mm):
    t = mm / 1000
    ax, ay = x + 0.20 * math.cos(h), y + 0.20 * math.sin(h)
    sill = (f'<geom name="sill" type="box" pos="{ax:.4f} {ay:.4f} {t / 2:.4f}" size="0.025 0.30 {t / 2:.4f}" '
            f'euler="0 0 {h:.4f}" contype="1" conaffinity="1" rgba="0.55 0.4 0.25 1" friction="0.8 0.01 0.0001"/>')
    r = Run(x, y, h, CARRY, PAYLOAD, extra=sill)
    x0 = np.array(bot.base_pose(r.data)[:2])
    v = 0.12 / bot.WHEEL_R
    bot.wheels(r.data, v, v)
    moved = 0.0
    for _ in range(60):
        bot.step(r.model, r.data, 0.1)
        moved = float(np.dot(np.array(bot.base_pose(r.data)[:2]) - x0, [math.cos(h), math.sin(h)]))
        if moved > 0.50:
            break
    res = r.result()
    return moved > 0.50 and res["tilt_deg"] < 15


def case_sillmax():
    """Highest sill crossed, 1 mm steps from 1 mm, at the first open spot: a graded number for comparing designs."""
    x, y = SECTIONS["open"][0]
    h = free_heading(x, y, 0.7)
    best = 0
    for mm in range(1, 16):
        if not crosses(x, y, h, mm):
            break
        best = mm
    return [{"highest_crossed_mm": best, "pass": best >= 5, "at": [round(x, 2), round(y, 2)]}]


def case_pass():
    out = []
    tight = SECTIONS["tight"]
    pairs = [(a, b) for i, a in enumerate(tight) for b in tight[i + 1:] if 0.3 < math.dist(a, b) < 1.5]
    for a, b in pairs[:6]:
        r = Run(a[0], a[1], math.atan2(b[1] - a[1], b[0] - a[0]), bot.FOLD)
        reached = bot.drive_to(r.model, r.data, b[0], b[1], speed=0.12, stop_within=0.03, timeout=20.0)
        line_clear = min(clear_at(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])) for t in np.linspace(0, 1, 30))
        res = r.result(start=[round(a[0], 2), round(a[1], 2)], goal=[round(b[0], 2), round(b[1], 2)],
                       reached=bool(reached), narrowest_clear_m=round(line_clear, 3))
        res["pass"] = bool(reached) and res["deepest_mm"] <= 10
        out.append(res)
    return out


def size():
    """Footprint and height (arm folded, head up), and mass, from the model's own solids."""
    model, data = bot.build(arm=bot.FOLD, nod=0.0)
    base = model.body("base").id
    pts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] < base or model.geom_group[g] > 2 or model.geom_rgba[g][3] == 0:
            continue
        c, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half + c
        pts.append(corners @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
    pts = np.concatenate(pts)
    lo, hi = pts.min(0), pts.max(0)
    return {"length_mm": round(float(hi[0] - lo[0]) * 1000), "width_mm": round(float(hi[1] - lo[1]) * 1000),
            "height_mm": round(float(hi[2]) * 1000), "mass_g": round(float(model.body_subtreemass[base]) * 1000)}


def wheel_load():
    """Share of the weight on each wheel and caster, standing on the flat, arm carrying the payload close, head nodded."""
    model, data = bot.build(arm=CARRY, nod=NOD, payload=PAYLOAD)
    bot.step(model, data, 0.8)
    f6, out = np.zeros(6), {}
    names = ("wheel_l", "wheel_r", "caster_f", "caster_b", "skid")
    for i in range(data.ncon):
        c = data.contact[i]
        mujoco.mj_contactForce(model, data, i, f6)
        for g in (c.geom1, c.geom2):
            n = model.geom(g).name
            if n in names:
                out[n] = out.get(n, 0.0) + float(f6[0])
    total = float(model.body_subtreemass[model.body("base").id]) * 9.81
    share = {n: round(out.get(n, 0.0) / total, 3) for n in names}
    share["wheels"] = round(share["wheel_l"] + share["wheel_r"], 3)
    return share


def main():
    t0 = time.time()
    report = {"room": str(ROOM), "label": LABEL, "sets": SETS, "payload_kg": PAYLOAD, "size": size(), "load_share": wheel_load(),
              "spots": {k: [[round(x, 2), round(y, 2)] for x, y in v] for k, v in SECTIONS.items()}}
    print(LABEL, SETS, report["size"], "weight share:", report["load_share"], flush=True)
    for case in CASES:
        runs = globals()["case_" + case]()
        report[case] = {"passed": sum(r["pass"] for r in runs), "runs": len(runs), "detail": runs}
        if case == "sillmax":
            print(f"sillmax highest sill crossed: {runs[0]['highest_crossed_mm']} mm", flush=True)
            continue
        print(f"{case:5} {report[case]['passed']}/{len(runs)}  worst tilt {max(r['tilt_deg'] for r in runs):.1f} deg"
              f"  deepest {max(r['deepest_mm'] for r in runs):.1f} mm", flush=True)
        for r in runs:
            if not r["pass"]:
                print("   fail:", {k: v for k, v in r.items() if k != "pass"}, flush=True)
    report["wall_s"] = round(time.time() - t0)
    out = Path("logs") / time.strftime(f"room-edges-{LABEL}-%Y%m%d-%H%M%S.json")
    out.write_text(json.dumps(report, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("log:", out)


if __name__ == "__main__":
    main()
