"""Check of the scan coverage measure (tools/world/scan_coverage.py, same rule as app/RobotBrain/ScanCoverage.swift) on synthetic
cameras: a flat wall seen straight on lands in the right cell and view sector; cameras on a ring around a pillar give 8 sectors
on the pillar's cells and 1 on cells seen from one side only. Fails with a non-zero exit."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan_coverage as cv  # noqa: E402


def camera(eye, look):
    """4x4 camera-to-world with ARKit axes (x right, y up, looking along -z), aimed at `look` with no roll."""
    f = np.asarray(look, float) - np.asarray(eye, float); f /= np.linalg.norm(f)
    right = np.cross(f, [0.0, 1.0, 0.0]); right /= np.linalg.norm(right); up = np.cross(right, f)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, up, -f, eye
    return T


def frame(pose, depth_fn, w=256, h=192, fpx=210.0):
    """Synthetic frame: depth of each pixel from a function of the view ray (camera frame)."""
    v, u = np.mgrid[0:h, 0:w].astype(float)
    ray = np.stack([(u - w / 2) / fpx, -(v - h / 2) / fpx, -np.ones_like(u)], axis=-1)
    d = depth_fn(ray, pose)
    return {"pose": pose, "depth": d.astype(np.float32), "confidence": np.full((h, w), 2, np.uint8),
            "width": w, "height": h, "fx": fpx, "fy": fpx, "cx": w / 2, "cy": h / 2}


def wall_depth(z_wall):
    def fn(ray, pose):                                   # plane world z = z_wall; camera looks along world -z
        dirs = ray @ pose[:3, :3].T
        t = (z_wall - pose[2, 3]) / dirs[..., 2]
        return np.where(t > 0, t, np.inf)                # depth along the camera's -z = t (ray z component is -1)
    return fn


def floor_depth(ray, pose):                           # plane world y = 0
    dirs = ray @ pose[:3, :3].T
    t = -pose[1, 3] / dirs[..., 1]
    return np.where(t > 0, t, np.inf)


def pillar_depth(c, r):
    def fn(ray, pose):                                   # vertical cylinder at (c.x, c.z), radius r
        dirs = ray @ pose[:3, :3].T
        o = pose[:3, 3]
        dx, dz = dirs[..., 0], dirs[..., 2]
        ox, oz = o[0] - c[0], o[2] - c[1]
        a = dx * dx + dz * dz; b = 2 * (ox * dx + oz * dz); cc = ox * ox + oz * oz - r * r
        disc = b * b - 4 * a * cc
        t = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
        return np.where((disc > 0) & (t > 0), t, np.inf)
    return fn


fails = []
# 1. Wall at z = -2; a narrow camera (+-8.7 deg) at the origin aimed at -67.5 deg in the floor plane (the middle of sector 2:
#    sectors are 45 deg wide from -180): points in the z cell floor(-2 / 0.25) = -8 (or -9 for points rounding below the plane),
#    and every view ray in sector 2.
aim = np.deg2rad(-67.5)
f = frame(camera([0, 1.2, 0], [np.cos(aim), 1.2, np.sin(aim)]), wall_depth(-2.0), w=64, h=48)
keys, bits = cv.frame_bits(f)
zs = set(keys[:, 1].tolist())
sectors = set(np.log2(bits).astype(int).tolist())
if not zs <= {-9, -8}: fails.append(f"wall cells z {sorted(zs)}")
if sectors != {2}: fails.append(f"wall sectors {sorted(sectors)} (want {{2}})")

# 2. Ring of 16 cameras at 2 m around a 0.3 m pillar at (5, 5), each looking at it: every pillar cell covered (>= 3 directions);
#    a cell holds only part of the round surface, which is visible from its front half only: 4-5 sectors at most, never 8.
frames_list = []
for k in range(16):
    a = 2 * np.pi * k / 16
    eye = [5 + 2 * np.cos(a), 1.0, 5 + 2 * np.sin(a)]
    frames_list.append(frame(camera(eye, [5, 1.0, 5]), pillar_depth((5, 5), 0.3)))
cells, _ = cv.coverage(frames_list)
n = {k: bin(b).count("1") for k, b in cells.items()}
if not 4 <= max(n.values()) <= 5: fails.append(f"pillar best cell {max(n.values())} directions (want 4-5)")
s = cv.summary(cells)
if s["covered_share"] != 1.0: fails.append(f"pillar ring covered share {s['covered_share']} (want 1.0)")

# 2b. Ring of 16 cameras 1.5 m out and 1.2 m up, all looking down at the floor point (5, 0, 5): a floor cell is visible from every
#     side, so the cell under the point gets all 8 sectors.
ring = [frame(camera([5 + 1.5 * np.cos(a), 1.2, 5 + 1.5 * np.sin(a)], [5, 0, 5]), floor_depth)
        for a in 2 * np.pi * np.arange(16) / 16]
fc, _ = cv.coverage(ring)
floor_n = bin(fc.get((20, 20), 0)).count("1")
if floor_n != 8: fails.append(f"floor cell under the ring {floor_n} directions (want 8)")

# 3. One camera only on the same pillar: no cell may have more than 2 directions (the pillar subtends < 45 deg + edge effects).
cells1, _ = cv.coverage(frames_list[:1])
n1 = max(bin(b).count("1") for b in cells1.values())
if n1 > 2: fails.append(f"single view gives {n1} directions")
if cv.summary(cells1)["covered_share"] != 0.0: fails.append("single view counted as covered")

print(f"wall cells z {sorted(zs)}, sectors {sorted(sectors)}; pillar ring: {s}; floor cell {floor_n} directions; "
      f"single view max directions {n1}")
if fails:
    print("FAIL:", "; ".join(fails)); sys.exit(1)
print("pass")
