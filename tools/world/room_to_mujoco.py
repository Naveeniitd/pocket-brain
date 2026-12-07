"""Turn a room scanned by the phone (world mode, BRAIN_WORLD_SCAN=1) into a MuJoCo scene.

    .venv/bin/python tools/world/room_to_mujoco.py <scan folder> [out folder, default build/twin/<scan name>] [--voxel 0.05]

Input (written by app/RobotBrain/WorldSense.swift): mesh-vertices.bin (float32 x y z, ARKit world frame: metres, y up,
gravity aligned), mesh-faces.bin (uint32 a b c), mesh-face-classes.bin (uint8 per triangle: 0 none, 1 wall, 2 floor,
3 ceiling, 4 table, 5 seat, 6 window, 7 door). Optional: mesh-face-colours.bin (uint8 r g b per triangle, from
tools/world/depth_to_mesh.py); then room.obj carries texture coordinates and room-texture.png holds the colours.

Output in the out folder:
  room.obj        the whole mesh, MuJoCo frame (z up, floor at z = 0), for looks only (MuJoCo would collide with its hull)
  room.xml        a MuJoCo body: the mesh (no collision), a floor plane, and boxes filling every occupied voxel above the
                  floor (collision). Ceiling triangles are left out of the collision boxes and of the mesh.
  room.json       numbers: floor height found, size, triangles per class, voxels, boxes
  room-top.png    the occupied cells seen from above, to check against the room
  room-grid.npz   the same from above as arrays: occupied (any box over the cell), floor (floor seen by the scan),
                  origin (x, y of cell 0,0 corner) and cell size, in the MuJoCo frame

MuJoCo treats a mesh geom as its convex hull when colliding, so a room cannot collide as one mesh; boxes on a grid are the
simple, robust stand-in. A wheeled robot only needs the floor and what stands on it.
"""
import json
import sys
from pathlib import Path

import numpy as np

CLASSES = ["none", "wall", "floor", "ceiling", "table", "seat", "window", "door"]


def load(folder):
    folder = Path(folder)
    v = np.fromfile(folder / "mesh-vertices.bin", dtype=np.float32).reshape(-1, 3)
    f = np.fromfile(folder / "mesh-faces.bin", dtype=np.uint32).reshape(-1, 3)
    c = np.fromfile(folder / "mesh-face-classes.bin", dtype=np.uint8)
    if len(c) != len(f) or (len(f) and f.max() >= len(v)):
        raise SystemExit(f"mesh files do not agree: {len(v)} vertices, {len(f)} faces, {len(c)} face classes")
    return v, f, c


def to_mujoco(v):
    """ARKit (x right, y up, z towards the viewer) -> MuJoCo (x, y, z up), keeping a right-handed frame."""
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)


def floor_height(v, f, c):
    """Median height of the floor triangles (area weighted); the lowest 5 % of all corners if no floor class was found."""
    floor = f[c == 2]
    if len(floor) >= 20:
        tri = v[floor]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        z = tri[:, :, 2].mean(axis=1)
        order = np.argsort(z)
        cum = np.cumsum(area[order])
        return float(z[order][np.searchsorted(cum, cum[-1] / 2)]), "floor class"
    return float(np.percentile(v[:, 2], 5)), "lowest corners"


def sample_surface(v, f, spacing):
    """Points on every triangle, no farther apart than about `spacing`."""
    tri = v[f]
    edge = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
    n = np.clip(np.ceil(edge / spacing).astype(int), 1, 200)
    points = [tri.mean(axis=1), tri.reshape(-1, 3)]
    for k in np.unique(n):
        if k < 2:
            continue
        sel = tri[n == k]
        a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = a + b <= k
        a, b = a[keep] / k, b[keep] / k
        w = np.stack([1 - a - b, a, b], axis=1)                  # barycentric weights
        points.append(np.einsum("pw,twd->tpd", w, sel).reshape(-1, 3))
    return np.concatenate(points)


def merge_boxes(occ):
    """Greedy merge of occupied cells into boxes: runs along x, then equal runs stacked along y, per z layer.
    Returns (i0, j0, k, ni, nj) per box, in cells."""
    boxes = []
    nx, ny, nz = occ.shape
    used = np.zeros_like(occ)
    for k in range(nz):
        for j in range(ny):
            i = 0
            while i < nx:
                if not occ[i, j, k] or used[i, j, k]:
                    i += 1
                    continue
                i1 = i
                while i1 < nx and occ[i1, j, k] and not used[i1, j, k]:
                    i1 += 1
                j1 = j + 1
                while j1 < ny and occ[i:i1, j1, k].all() and not used[i:i1, j1, k].any():
                    j1 += 1
                used[i:i1, j:j1, k] = True
                boxes.append((i, j, k, i1 - i, j1 - j))
                i = i1
    return boxes


def convert(scan, out, voxel=0.05):
    v, f, c = load(scan)
    v = to_mujoco(v.astype(np.float64))
    z0, how = floor_height(v, f, c)
    v[:, 2] -= z0
    keep = c != 3                                                 # no ceiling: it would hide the room from above
    fk, ck = f[keep], c[keep]

    # Collision: occupied voxels from 1 cm above the floor (the floor itself is the plane) up to 2 m.
    solid = fk[ck != 2]
    pts = sample_surface(v, solid, voxel / 2) if len(solid) else np.zeros((0, 3))
    pts = pts[(pts[:, 2] > 0.01) & (pts[:, 2] < 2.0)]
    lo = np.floor(v[:, :2].min(axis=0) / voxel) * voxel
    hi = v[:, :2].max(axis=0)
    shape = (int(np.ceil((hi[0] - lo[0]) / voxel)) + 1, int(np.ceil((hi[1] - lo[1]) / voxel)) + 1, int(np.ceil(2.0 / voxel)))
    occ = np.zeros(shape, dtype=bool)
    if len(pts):
        idx = np.floor((pts - [lo[0], lo[1], 0.0]) / voxel).astype(int)
        idx = idx[(idx >= 0).all(axis=1) & (idx < shape).all(axis=1)]
        occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    boxes = merge_boxes(occ)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    colour_file = Path(scan) / "mesh-face-colours.bin"
    fcol = np.fromfile(colour_file, dtype=np.uint8).reshape(-1, 3)[keep] if colour_file.exists() else None
    if fcol is not None and len(fcol) != len(fk):
        raise SystemExit(f"{colour_file.name} has {len(fcol)} colours for {len(fk)} kept triangles")
    with open(out / "room.obj", "w") as fh:
        fh.write("# room mesh from a phone scan, MuJoCo frame (z up, floor at 0)\n")
        fh.write("".join(f"v {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in v))
        if fcol is None:
            fh.write("".join(f"f {a + 1} {b + 1} {d + 1}\n" for a, b, d in fk))
        else:
            # one 2 x 2 texel block per triangle, all three corners at the block's middle: the triangle is drawn in one colour
            # and neither filtering nor the first mipmap level mixes in a neighbour's colour
            side = int(np.ceil(np.sqrt(len(fk))))
            tex = np.zeros((side * 2, side * 2, 3), np.uint8)
            n = np.arange(len(fk))
            r, q = n // side, n % side
            for dy in (0, 1):
                for dx in (0, 1):
                    tex[2 * r + dy, 2 * q + dx] = fcol
            from PIL import Image
            Image.fromarray(tex).save(out / "room-texture.png")
            us, vs = (2 * q + 1) / (2 * side), 1 - (2 * r + 1) / (2 * side)
            fh.write("".join(f"vt {a:.7f} {b:.7f}\n" for a, b in zip(us, vs)))
            fh.write("".join(f"f {a + 1}/{i + 1} {b + 1}/{i + 1} {d + 1}/{i + 1}\n" for i, (a, b, d) in enumerate(fk)))
    look = 'material="room_mat" rgba="1 1 1 1"' if fcol is not None else 'rgba="0.82 0.80 0.76 1"'
    geoms = [f'      <geom name="room_look" type="mesh" mesh="room" contype="0" conaffinity="0" group="1" {look}/>',
             f'      <geom name="room_floor" type="plane" size="0 0 0.05" rgba="0.6 0.6 0.6 0" group="3"/>']
    for n, (i, j, k, ni, nj) in enumerate(boxes):
        cx = lo[0] + (i + ni / 2) * voxel
        cy = lo[1] + (j + nj / 2) * voxel
        cz = (k + 0.5) * voxel
        geoms.append(f'      <geom name="room_box{n}" type="box" pos="{cx:.4f} {cy:.4f} {cz:.4f}" '
                     f'size="{ni * voxel / 2:.4f} {nj * voxel / 2:.4f} {voxel / 2:.4f}" group="3" rgba="0.9 0.3 0.2 0.25"/>')
    (out / "room.xml").write_text(
        '<mujoco model="room">\n  <asset>\n    <mesh name="room" file="room.obj"/>\n' + (
        '    <texture name="room_tex" type="2d" file="room-texture.png"/>\n    <material name="room_mat" texture="room_tex" specular="0" shininess="0"/>\n'
        if fcol is not None else '') + '  </asset>\n  <worldbody>\n'
        '    <body name="room">\n' + "\n".join(geoms) + "\n    </body>\n  </worldbody>\n</mujoco>\n")

    counts = {CLASSES[k] if k < len(CLASSES) else str(k): int((c == k).sum()) for k in np.unique(c)}
    info = {"scan": str(scan), "voxel_m": voxel, "floor_found_by": how, "floor_arkit_y_m": round(z0, 4),
            "size_m": [round(float(x), 3) for x in (hi - lo)], "height_m": round(float(v[:, 2].max()), 3),
            "triangles": int(len(f)), "triangles_per_class": counts, "occupied_voxels": int(occ.sum()), "boxes": len(boxes)}
    (out / "room.json").write_text(json.dumps(info, indent=1))
    top = occ.any(axis=2)
    # floor seen by the scan, on the same grid (where a robot may be placed)
    floor_tri = fk[ck == 2]
    floor_seen = np.zeros(top.shape, dtype=bool)
    if len(floor_tri):
        fp = sample_surface(v, floor_tri, voxel / 2)
        fi = np.floor((fp[:, :2] - lo) / voxel).astype(int)
        fi = fi[(fi >= 0).all(axis=1) & (fi < top.shape).all(axis=1)]
        floor_seen[fi[:, 0], fi[:, 1]] = True
    np.savez(out / "room-grid.npz", occupied=top, floor=floor_seen, origin=lo, cell=voxel)
    try:
        from PIL import Image
        img = np.where(top.T[::-1], 40, 235).astype(np.uint8)
        Image.fromarray(img).resize((top.shape[0] * 6, top.shape[1] * 6), Image.NEAREST).save(out / "room-top.png")
    except ImportError:
        pass
    return info


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    voxel = float(sys.argv[sys.argv.index("--voxel") + 1]) if "--voxel" in sys.argv else 0.05
    if "--voxel" in sys.argv:
        args.remove(sys.argv[sys.argv.index("--voxel") + 1])
    if not args:
        raise SystemExit(__doc__)
    scan = Path(args[0])
    out = Path(args[1]) if len(args) > 1 else Path("build/twin") / scan.name
    print(json.dumps(convert(scan, out, voxel)))
