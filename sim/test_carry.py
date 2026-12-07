#!/usr/bin/env python3
"""Fetch a thing and carry it to its place on a desk with OTHER things standing
about: does the robot knock into them? Two ways of driving, same scenes:

  .venv/bin/python sim/test_carry.py [runs]            straight against planned, true positions
  .venv/bin/python sim/test_carry.py [runs] vision     planned driving; the vision model (LFM3-VL-2B on
                                                       this Mac) points at the thing and one look measures its
                                                       place, turn and size (sim/see_thing.py)

  straight   bot.go_near (the old way: straight to the standing place)
  planned    look round with the head (3 depth pictures, phone-like depth),
             mark what stands on the desk, drive round it (avoid.go); the
             same for the drive to the put-down spot, with one more look
             towards it first
Scene: one thing to fetch (pen, eraser, glue stick or small bottle), four
others (mug, water bottle, glue stick, small bottle, marker, small box) at
random places, put-down spot 15-45 cm from the thing (near ones included).
Reported: picked, put down within 3 cm and standing, how many other things
were pushed more than 5 mm or knocked over, drive time.
Positions of the thing itself are true values (no vision model here).
"""
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import avoid
import desk_sim as sim
import objects
import robot_v3 as bot
import test_depth
import test_grasp_point

bot.set_parts("prototype")
sim.CAM_W, sim.CAM_H = bot.PHONE_W, bot.PHONE_H
GRID = (192, 256)
runs = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 10
VISION = "vision" in sys.argv[1:]
if VISION:
    import re
    import see_thing
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from PIL import Image
    vlm, processor = load("models/mac/LFM3-VL-2B-MLX-4bit")
    PROMPT = ('Point to {query}. Answer with JSON only: [{{"point_2d": [x, y], "label": "name"}}], '
              'with x and y from 0 to 1000. If it is not in the image, answer [].')
noise = np.random.default_rng(3)
FETCH = ["pen", "eraser", "glue stick", "small bottle"]
OTHERS = ["mug", "water bottle", "glue stick", "small bottle", "marker", "small box"]


def scene(rng):
    spots = []

    def free_spot(lo, hi, spread, gap):
        for _ in range(500):
            dist, ang = rng.uniform(lo, hi), rng.uniform(-spread, spread)
            p = (dist * math.cos(ang), dist * math.sin(ang))
            if all(math.dist(p, q) > gap for q in spots):
                spots.append(p)
                return p
    x, y = free_spot(0.35, 0.60, 0.7, 0.0)
    for _ in range(500):
        away, turn = rng.uniform(0.15, 0.45), rng.uniform(-math.pi, math.pi)
        goal = (x + away * math.cos(turn), y + away * math.sin(turn))
        if math.hypot(*goal) > 0.25 and goal[0] > -0.1:
            break
    spots.append(goal)
    things = [objects.thing(rng.choice(FETCH), x, y, rng.uniform(0, math.pi), name="target")]
    for n, kind in enumerate(rng.sample(OTHERS, 4)):
        p = free_spot(0.22, 0.70, 0.9, 0.13)
        things.append(objects.thing(kind, p[0], p[1], rng.uniform(0, math.pi), name=f"other{n}"))
    return things, goal


def look_round(model, data, camera, desk_map, pans, near=0.15):
    for pan in pans:
        bot.head(model, data, pan=pan, nod=math.radians(35), seconds=0.5)
        desk_map.add_look(camera, data, test_grasp_point.smear(test_depth.spoil(camera.depth(data), GRID, 2, noise), grid=GRID), near=near)


WORDS = {"pen": "the blue pen", "eraser": "the white eraser", "glue stick": "the red glue stick", "small bottle": "the small light-blue bottle"}


def see(camera, data, words):
    """Vision model points at the thing; one look measures it. Returns dict (see_thing.measure) or None."""
    picture = camera.colour(data)
    path = os.path.join(bot.BUILD, "carry-look.png")
    Image.fromarray(picture).save(path)
    prompt = apply_chat_template(processor, vlm.config, PROMPT.format(query=words), num_images=1, enable_thinking=False)
    text = generate(vlm, processor, prompt, image=[path], max_tokens=60, temperature=0.0, verbose=False).text
    found = re.search(r"point_2d\W+(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", text)
    if not found:
        return None
    u, v = float(found[1]) / 1000 * camera.W, float(found[2]) / 1000 * camera.H
    depth = test_grasp_point.smear(test_depth.spoil(camera.depth(data), GRID, 2, noise), grid=GRID)
    seen, why = see_thing.measure(picture, depth, camera.world_points(data, depth), camera.position(data), camera.ray(data), u, v)
    return seen


def one_vision(things, goal):
    """Like one(..., planned=True), but the thing's place, turn and size come from the camera."""
    model, data = bot.build(things, nod=math.radians(45))
    camera = bot.PhoneCamera(model)
    words = WORDS[things[0]["kind"]] if "plain" not in sys.argv else "the " + things[0]["kind"]
    body = data.body("target")
    bot.step(model, data, 0.5)
    start = {t["name"]: data.body(t["name"]).xpos.copy() for t in things}
    true = start["target"]
    out = {"picked": False, "placed": False, "why": "", "pushed": 0, "fell": 0, "far": None, "near": None, "turn": None, "right": False, "redrive": False}
    t0 = data.time
    desk_map, far = avoid.DeskMap(), None
    for pan in np.radians((0, -40, 40)):
        look_round(model, data, camera, desk_map, [pan])
        if far is None:
            far = see(camera, data, words)
    if far is None:
        out["why"] = "not found in three looks"
    else:
        out["far"] = 1000 * math.hypot(far["x"] - true[0], far["y"] - true[1])
        if avoid.go(model, data, desk_map, far["x"], far["y"]) is None:
            out["why"] = "no free way to the thing"
    if not out["why"]:
        bot.head(model, data, pan=bot.head_pan_towards(data, far["x"], far["y"]), nod=math.radians(55), seconds=0.5)
        near = see(camera, data, words)
        if near is not None:                                     # the close look may show the thing is not where the far look put it:
            bx, by = bot.to_base_frame(data, near["x"], near["y"])     # then drive once more, to where it is now seen, and look again
            if bot.arm_angles(bx, by, 0.06) is None or math.hypot(near["x"] - far["x"], near["y"] - far["y"]) > 0.05:
                out["redrive"] = True
                look_round(model, data, camera, desk_map, [bot.head_pan_towards(data, near["x"], near["y"])])
                if avoid.go(model, data, desk_map, near["x"], near["y"]) is not None:
                    bot.head(model, data, pan=bot.head_pan_towards(data, near["x"], near["y"]), nod=math.radians(55), seconds=0.5)
                    near = see(camera, data, words)
        if near is None:
            out["why"] = "lost sight of it close up"
        else:
            out["near"] = 1000 * math.hypot(near["x"] - true[0], near["y"] - true[1])
            out["right"] = out["near"] < 30
            spec0 = things[0]
            if spec0["shape"] == "box" or spec0.get("lying"):
                m = body.xmat.reshape(3, 3)
                axis = m[:, 2] if spec0["shape"] == "cyl" else m[:, 0]
                out["turn"] = math.degrees(abs((near["yaw"] - math.atan2(axis[1], axis[0]) + math.pi / 2) % math.pi - math.pi / 2))
            spec = see_thing.as_spec(near, "target")
            ok, why = objects.pick_thing(model, data, spec, at=(near["x"], near["y"]), yaw=near["yaw"])
            if ok:
                objects.carry_pose(model, data, spec)
                bot.step(model, data, 0.3)
            out["picked"] = bool(ok and body.xpos[2] - true[2] > 0.02)
            if not out["picked"]:
                out["why"] = why or "not lifted"
    if out["picked"]:
        avoid.forget(desk_map, near["x"], near["y"])
        look_round(model, data, camera, desk_map, [bot.head_pan_towards(data, goal[0], goal[1])], near=0.25)
        if avoid.go(model, data, desk_map, goal[0], goal[1]) is None:
            out["why"] = "no free way to the put-down spot"
        elif not objects.put_down(model, data, spec, goal[0], goal[1]):
            out["why"] = "put-down spot out of reach"
        else:
            bot.park(model, data)
            bot.step(model, data, 0.8)
            off = math.hypot(body.xpos[0] - goal[0], body.xpos[1] - goal[1])
            out["placed"] = bool(off < 0.03 and abs(body.xpos[2] - true[2]) < 0.004)
            if not out["placed"]:
                out["why"] = f"put down {off * 1000:.0f} mm off or fallen"
    out["time"] = data.time - t0
    for t in things[1:]:
        p = data.body(t["name"]).xpos
        out["pushed"] += bool(math.hypot(p[0] - start[t["name"]][0], p[1] - start[t["name"]][1]) > 0.005)
        out["fell"] += bool(abs(p[2] - start[t["name"]][2]) > 0.004)
    return out


def one(things, goal, planned):
    model, data = bot.build(things, nod=math.radians(45))
    camera = bot.PhoneCamera(model)
    spec = things[0]
    body = data.body("target")
    bot.step(model, data, 0.5)
    start = {t["name"]: data.body(t["name"]).xpos.copy() for t in things}
    out = {"picked": False, "placed": False, "why": "", "pushed": 0, "fell": 0}
    t0 = data.time
    desk_map = avoid.DeskMap()
    at = start["target"]
    if planned:
        look_round(model, data, camera, desk_map, np.radians((0, -40, 40)))
        if avoid.go(model, data, desk_map, at[0], at[1]) is None:
            out["why"] = "no free way to the thing"
    else:
        bot.go_near(model, data, at[0], at[1])
    if not out["why"]:
        ok, why = objects.pick_thing(model, data, spec)
        if ok:
            objects.carry_pose(model, data, spec)
            bot.step(model, data, 0.3)
        out["picked"] = bool(ok and body.xpos[2] - at[2] > 0.02)
        if not out["picked"]:
            out["why"] = why or "not lifted"
    if out["picked"]:
        if planned:
            avoid.forget(desk_map, at[0], at[1])
            look_round(model, data, camera, desk_map, [bot.head_pan_towards(data, goal[0], goal[1])], near=0.25)
            if avoid.go(model, data, desk_map, goal[0], goal[1]) is None:
                out["why"] = "no free way to the put-down spot"
        else:
            bot.go_near(model, data, goal[0], goal[1])
        if not out["why"]:
            if not objects.put_down(model, data, spec, goal[0], goal[1]):
                out["why"] = "put-down spot out of reach"
            else:
                bot.park(model, data)
                bot.step(model, data, 0.8)
                off = math.hypot(body.xpos[0] - goal[0], body.xpos[1] - goal[1])
                out["placed"] = bool(off < 0.03 and abs(body.xpos[2] - at[2]) < 0.004)
                if not out["placed"]:
                    out["why"] = f"put down {off * 1000:.0f} mm off or fallen"
    out["time"] = data.time - t0
    for t in things[1:]:
        p = data.body(t["name"]).xpos
        out["pushed"] += bool(math.hypot(p[0] - start[t["name"]][0], p[1] - start[t["name"]][1]) > 0.005)
        out["fell"] += bool(abs(p[2] - start[t["name"]][2]) > 0.004)
    return out


rng = random.Random(7)
if VISION:
    rs = []
    for n in range(runs):
        things, goal = scene(rng)
        spare = [k for k in OTHERS if k not in [t["kind"] for t in things]]
        for t in things[1:]:                                     # no second thing of the target's kind: "the glue stick" must mean one thing
            if t["kind"] == things[0]["kind"]:
                t.update(objects.THINGS[spare[0]], kind=spare[0])
        r = one_vision(things, goal)
        rs.append(r)
        f = lambda v, unit: "  -- " if v is None else f"{v:4.0f} {unit}"
        print(f"run {n:2d} {things[0]['kind']:12} | far look {f(r['far'], 'mm')} | near look {f(r['near'], 'mm')}, turn {f(r['turn'], 'deg')} | "
              f"{'ok  ' if r['placed'] else 'FAIL'} pushed {r['pushed']} fell {r['fell']} {r['time']:3.0f} s {'(drove twice) ' if r['redrive'] else ''}{r['why']}", flush=True)
    med = lambda k: float(np.median([r[k] for r in rs if r[k] is not None] or [float("nan")]))
    worst = lambda k: max([r[k] for r in rs if r[k] is not None] or [float("nan")])
    print(f"\nvision (LFM3-VL-2B points, one look measures; phone-like depth): found {sum(r['far'] is not None for r in rs)}/{runs}, "
          f"right thing close up {sum(r['right'] for r in rs)}/{runs}; place error far median {med('far'):.0f} mm (worst {worst('far'):.0f}), "
          f"near median {med('near'):.1f} mm (worst {worst('near'):.1f}); turn error median {med('turn'):.1f} deg (worst {worst('turn'):.1f})")
    print(f"picked {sum(r['picked'] for r in rs)}/{runs}, put down {sum(r['placed'] for r in rs)}/{runs}; runs where another thing was pushed "
          f"{sum(r['pushed'] > 0 for r in rs)}/{runs}, knocked over {sum(r['fell'] for r in rs)}; time mean {np.mean([r['time'] for r in rs]):.0f} s")
    sys.exit()
results = {"straight": [], "planned": []}
for n in range(runs):
    things, goal = scene(rng)
    line = f"run {n:2d} {things[0]['kind']:12} goal {math.dist(goal, (things[0]['x'], things[0]['y'])) * 100:3.0f} cm away | "
    for name in results:
        r = one(things, goal, name == "planned")
        results[name].append(r)
        line += f"{name}: {'ok  ' if r['placed'] else 'FAIL'} pushed {r['pushed']} fell {r['fell']} {r['time']:3.0f} s {r['why'][:38]:38} | "
    print(line, flush=True)
print()
for name, rs in results.items():
    print(f"{name:9}: picked {sum(r['picked'] for r in rs)}/{runs}, put down {sum(r['placed'] for r in rs)}/{runs}; "
          f"runs where another thing was pushed {sum(r['pushed'] > 0 for r in rs)}/{runs} ({sum(r['pushed'] for r in rs)} things), "
          f"knocked over {sum(r['fell'] for r in rs)} things; time mean {np.mean([r['time'] for r in rs]):.0f} s")
