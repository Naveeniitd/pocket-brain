#!/usr/bin/env python3
"""Driving round things. Three parts:

  1. DeskMap: from the phone's depth pictures, mark every spot where
     something stands on the desk (1 cm squares, seen from above).
  2. plan(): the cheapest path for the robot from where it is to a place from
     which the arm can reach the target, keeping clear of the marked spots.
     All approach directions round the target are tried.
  3. follow(): drive along that path.

Positions are for the middle of the wheel axle (the point the robot turns
about). Distances in metres, world frame, z up.
"""
import heapq
import math

import numpy as np

import grasp_point
import robot_v3 as bot

CELL = 0.01
X0, X1, Y0, Y1 = -0.5, 1.1, -0.8, 0.8
HARD = 0.085        # the axle never comes closer than this to anything
SOFT = 0.125        # closer than this costs extra, so paths keep a margin when they can
REACH_AHEAD, REACH_RIGHT = bot.REACH      # (0.13, 0.07) for body A      # where the target should end up, from the robot's centre
HEAD_TO_TARGET = math.atan2(-REACH_RIGHT, REACH_AHEAD - bot.HEAD_AT[0])   # head turn that faces the target when standing there


class DeskMap:
    def __init__(self):
        self.nx, self.ny = int((X1 - X0) / CELL), int((Y1 - Y0) / CELL)
        self.hits = np.zeros((self.nx, self.ny), int)

    def cell(self, x, y):
        return (int(np.clip((x - X0) / CELL, 0, self.nx - 1)), int(np.clip((y - Y0) / CELL, 0, self.ny - 1)))

    def add_look(self, camera, data, depth, min_height=0.012, max_range=0.9, near=0.15):
        """Mark what stands above the desk in one depth picture. Nothing nearer than `near`
        to the robot's centre is marked (its own body; use 0.25 while it carries a thing,
        or the thing in the gripper is taken for something in the way)."""
        points = camera.world_points(data, depth)
        a, b, c = grasp_point.fit_desk(points)
        height = points[..., 2] - (points[..., 0] * a + points[..., 1] * b + c)
        bx, by, _ = bot.base_pose(data)
        away = np.hypot(points[..., 0] - bx, points[..., 1] - by)
        around = 0.15 if getattr(bot, "OWN_SHADOW", 0.0) else near
        raised = (height > min_height) & (height < 0.25) & (away > around) & (away < max_range)   # not the robot itself or the blur at its edge
        shadow = getattr(bot, "OWN_SHADOW", 0.0)            # body B: the arm hangs in front of the camera and hides a wedge of the desk
        if shadow:
            heading = bot.base_pose(data)[2]
            off = (np.arctan2(points[..., 1] - by, points[..., 0] - bx) - heading + np.pi) % (2 * np.pi) - np.pi
            raised &= ~((np.abs(off) < 0.45) & (away < shadow + (0.10 if near > 0.2 else 0.0)))
        p = points[raised][::3]
        ix = ((p[:, 0] - X0) / CELL).astype(int)
        iy = ((p[:, 1] - Y0) / CELL).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        np.add.at(self.hits, (ix[ok], iy[ok]), 1)

    def occupied(self, min_hits=4):
        return self.hits >= min_hits

    def clearance(self):
        """For every square: distance to the nearest marked square."""
        occ = np.argwhere(self.occupied())
        gx, gy = np.meshgrid(np.arange(self.nx), np.arange(self.ny), indexing="ij")
        if len(occ) == 0:
            return np.full((self.nx, self.ny), 9.0)
        best = np.full((self.nx, self.ny), 1e9)
        for chunk in np.array_split(occ, max(1, len(occ) // 400)):
            d = (gx[..., None] - chunk[:, 0]) ** 2 + (gy[..., None] - chunk[:, 1]) ** 2
            best = np.minimum(best, d.min(axis=2))
        return np.sqrt(best) * CELL


def plan(desk_map, start, target, person=None, person_weight=25.0):
    """start: (x, y) of the axle now. target: (x, y) of the thing to pick.
    Returns (path, heading, info): path = list of (x, y) for the axle, ending
    where the target is REACH_AHEAD in front and REACH_RIGHT to the right;
    heading = which way to face there. (None, None, reason) if no way.
    person: (x, y) of the person. If given, standing places where the robot's
    BACK is towards the person are preferred, so that while the back camera
    works on the target the screen and front camera face the person."""
    clear = desk_map.clearance()
    step_cost = 1.0 + 30.0 * np.clip((SOFT - clear) / (SOFT - HARD), 0, 1)
    blocked = clear < HARD
    s = desk_map.cell(*start)
    blocked[max(s[0] - 3, 0):s[0] + 4, max(s[1] - 3, 0):s[1] + 4] = False          # where it stands is free
    cost = np.full(clear.shape, np.inf)
    came = {}
    cost[s] = 0.0
    heap = [(0.0, s)]
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    while heap:
        c, (i, j) = heapq.heappop(heap)
        if c > cost[i, j]:
            continue
        for di, dj, length in moves:
            a, b = i + di, j + dj
            if 0 <= a < desk_map.nx and 0 <= b < desk_map.ny and not blocked[a, b]:
                new = c + length * step_cost[a, b]
                if new < cost[a, b]:
                    cost[a, b] = new
                    came[(a, b)] = (i, j)
                    heapq.heappush(heap, (new, (a, b)))
    back = bot.WHEEL_BACK if bot.DESIGN["wheels"] == "back" else 0.0
    ahead = REACH_AHEAD + back
    best = None
    for k in range(36):
        h = k * math.pi / 18
        c_, s_ = math.cos(h), math.sin(h)
        ax = target[0] - (c_ * ahead - s_ * -REACH_RIGHT)          # axle position for this approach direction
        ay = target[1] - (s_ * ahead + c_ * -REACH_RIGHT)
        g = desk_map.cell(ax, ay)
        if not np.isfinite(cost[g]):
            continue
        arrive = math.atan2(ay - start[1], ax - start[0])
        turn = abs((h - arrive + math.pi) % (2 * math.pi) - math.pi)
        total = cost[g] + 8.0 * turn                               # prefer arriving already facing the right way
        if person is not None:
            behind = math.atan2(person[1] - ay, person[0] - ax) - (h + math.pi + HEAD_TO_TARGET)
            behind = abs((behind + math.pi) % (2 * math.pi) - math.pi)   # 0 = person straight behind the head when it faces the target
            total += person_weight * max(0.0, behind - 0.35)             # 20 deg either side costs nothing
        if best is None or total < best[0]:
            best = (total, g, h, (ax, ay))
    if best is None:
        return None, None, "no free place to stand near the target"
    _, g, heading, goal = best
    cells = [g]
    while cells[-1] != s:
        cells.append(came[cells[-1]])
    path = [(X0 + (i + 0.5) * CELL, Y0 + (j + 0.5) * CELL) for i, j in reversed(cells)]
    path = _smooth(path) + [goal]
    straight = math.dist(start, goal)
    length = sum(math.dist(p, q) for p, q in zip(path, path[1:]))
    return path, heading, {"length": length, "straight": straight, "squares": int(desk_map.occupied().sum())}


def _smooth(path, passes=8):
    """Round off the staircase corners of a path made of grid squares."""
    p = np.array(path, float)
    for _ in range(passes):
        p[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    return [tuple(q) for q in p]


def follow(model, data, path, heading, speed=0.12, look_ahead=0.05, timeout=40.0):
    """Drive the axle along the path, then stop on its last point and turn to `heading`."""
    pts = np.array(path)
    at, t = 0, 0.0
    while t < timeout:
        x, y, facing = bot.axle_pose(data)
        d = np.hypot(pts[at:at + 12, 0] - x, pts[at:at + 12, 1] - y)
        at += int(np.argmin(d))
        aim = at
        while aim < len(pts) - 1 and math.hypot(pts[aim, 0] - x, pts[aim, 1] - y) < look_ahead:
            aim += 1
        if aim >= len(pts) - 1 and math.hypot(pts[-1, 0] - x, pts[-1, 1] - y) < look_ahead:
            break
        err = (math.atan2(pts[aim, 1] - y, pts[aim, 0] - x) - facing + math.pi) % (2 * math.pi) - math.pi
        v = 0.0 if abs(err) > 0.6 else speed * math.cos(err) ** 2
        w = max(-1.8, min(1.8, 4.0 * err))
        bot.wheels(data, (v - w * bot.WHEEL_Y) / bot.WHEEL_R, (v + w * bot.WHEEL_Y) / bot.WHEEL_R)
        bot.step(model, data, 0.02)
        t += 0.02
    ok = bot.drive_to(model, data, pts[-1, 0], pts[-1, 1], speed=speed)
    bot.turn_to(model, data, heading)
    return ok and t < timeout


def forget(desk_map, x, y, radius=0.06):
    """Wipe the map round (x, y): the thing that stood there is now in the gripper."""
    i, j = desk_map.cell(x, y)
    r = int(radius / CELL)
    desk_map.hits[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1] = 0


def go(model, data, desk_map, x, y):
    """Drive round what is on the map to a place from which the arm reaches (x, y):
    used both to fetch a thing and to carry one to its put-down spot. Any side
    of the spot may be chosen, so a spot right next to the robot is fine too.
    Returns info dict, or None if there was no free way (then nothing moves)."""
    path, heading, info = plan(desk_map, bot.axle_pose(data)[:2], (x, y))
    if path is None:
        return None
    follow(model, data, path, heading)
    return info
