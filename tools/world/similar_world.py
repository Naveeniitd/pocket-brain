"""A SIMILAR room (E29): the scanned room's layout, with its big furniture swapped for open 3D models of the same kind and size.

    .venv/bin/python tools/world/similar_world.py build <scan folder> [--room build/twin/<scan>] [--out <room>-similar] [--seed 0]
    .venv/bin/python tools/world/similar_world.py judge <similar folder>        # claim 3: does the Mac model name each object?

Needs the scan's room copy (tools/world/room_to_mujoco.py) and its landmarks (tools/world/landmarks.py: names + places).
1. Object voxels: scan triangles that are not wall/floor/ceiling/door/window, 5 cm, room_to_mujoco's grid; connected parts.
2. Each landmark of a furniture kind takes the part under or nearest its point (<= 0.3 m). The part's box: footprint by the
   smallest rotated rectangle, floor to top = the measured size.
3. Models: Objaverse 1.0 (huggingface.co/datasets/allenai/objaverse), LVIS categories for the kind, ONLY licence CC-BY 4.0 or
   CC0, <= 150k faces; up to 6 candidates (seeded); the one whose proportions fit the box best is scaled into it. Its front
   (glTF +Z) faces the side of the box with the most free floor.
4. Output folder (same files as a room copy, so every robot test runs in it): room.obj = the scan's mesh without the swapped
   furniture; room.xml = that mesh, the models (look only) and collision boxes (room_to_mujoco's rule for the rest, one box
   per swapped object); room-grid.npz; similar.json = objects, sizes, models, licences, authors, links; credits.txt.
Downloads are cached in build/assets/objaverse/ (not in git).
"""
import gzip
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import room_to_mujoco as rm  # noqa: E402

HF = "https://huggingface.co/datasets/allenai/objaverse/resolve/main/"
CACHE = Path(__file__).resolve().parents[2] / "build" / "assets" / "objaverse"
SHELL = {"wall", "floor", "ceiling", "door", "window"}
LICENCES = {"by": "CC-BY 4.0", "cc0": "CC0 1.0"}
MAX_FACES, MAX_GLB_MB, CANDIDATES, TRIES = 150_000, 40, 6, 30
# landmark word -> Objaverse LVIS categories (first = preferred)
KINDS = {"bed": ["bed"], "wardrobe": ["wardrobe", "armoire"], "almirah": ["wardrobe", "armoire"], "armoire": ["armoire", "wardrobe"],
         "cupboard": ["cupboard", "wardrobe"], "cabinet": ["cabinet", "cupboard"], "dresser": ["cabinet"], "drawers": ["cabinet"],
         "shelf": ["bookcase"], "shelves": ["bookcase"], "bookshelf": ["bookcase"], "bookcase": ["bookcase"], "rack": ["bookcase"],
         "desk": ["desk", "table"], "table": ["table", "desk"], "chair": ["chair"], "stool": ["stool"], "sofa": ["sofa"],
         "couch": ["sofa"], "bench": ["bench"], "tv": ["television_set"], "television": ["television_set"]}


# --------------------------------------------------------------------------------------------------------- Objaverse access
def fetch(rel, dest=None):
    dest = Path(dest or CACHE / rel)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(HF + rel, timeout=300) as r, open(tmp, "wb") as fh:
            while chunk := r.read(1 << 20):
                fh.write(chunk)
        tmp.rename(dest)
    return dest


class Objaverse:
    def __init__(self):
        self.lvis = json.load(gzip.open(fetch("lvis-annotations.json.gz")))
        self.paths = json.load(gzip.open(fetch("object-paths.json.gz")))
        self.meta = {}

    def info(self, uid):
        group = self.paths[uid].split("/")[1]                       # glbs/000-023/<uid>.glb -> 000-023
        if group not in self.meta:
            self.meta[group] = json.load(gzip.open(fetch(f"metadata/{group}.json.gz")))
        return self.meta[group][uid]

    def candidates(self, categories, rng):
        uids = [u for c in categories for u in self.lvis.get(c, [])]
        uids = list(dict.fromkeys(uids))
        rng.shuffle(uids)
        out, tried = [], 0
        for uid in uids:
            if len(out) >= CANDIDATES or tried >= TRIES:
                break
            tried += 1
            m = self.info(uid)
            size = (m.get("archives", {}).get("glb") or {}).get("size", 0)
            if m.get("license") in LICENCES and 0 < (m.get("faceCount") or 0) <= MAX_FACES and size <= MAX_GLB_MB * 2 ** 20:
                out.append({"uid": uid, "name": m.get("name"), "licence": LICENCES[m["license"]], "faces": m.get("faceCount"),
                            "author": (m.get("user") or {}).get("displayName"), "link": m.get("viewerUrl"),
                            "glb": str(fetch(self.paths[uid]))})
        return out, tried


# ------------------------------------------------------------------------------------------------------------- 3D models
def gltf_to_mujoco(v):
    """glTF (y up, +z = front) -> MuJoCo (z up); the front becomes -y."""
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)


def load_model(glb):
    """Parts of a GLB in MuJoCo axes: [{"v", "f", "uv" or None, "image" or None, "rgba"}]."""
    import trimesh
    scene = trimesh.load(glb, force="scene")
    meshes = scene.dump(concatenate=False) if hasattr(scene, "dump") else [scene]
    parts = []
    for m in meshes:
        if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
            continue
        part = {"v": gltf_to_mujoco(np.asarray(m.vertices, float)), "f": np.asarray(m.faces, int), "uv": None, "image": None,
                "rgba": [0.7, 0.7, 0.7, 1.0]}
        vis = m.visual
        if getattr(vis, "kind", None) == "texture":
            mat = vis.material
            img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            factor = getattr(mat, "baseColorFactor", None)
            if factor is not None:
                part["rgba"] = list(np.asarray(factor, float)[:4] / 255.0)
            elif getattr(mat, "main_color", None) is not None:
                part["rgba"] = list(np.asarray(mat.main_color, float)[:4] / 255.0)
            if img is not None and vis.uv is not None and len(vis.uv) == len(m.vertices):
                part["uv"], part["image"] = np.asarray(vis.uv, float), img
        elif getattr(vis, "kind", None) == "vertex":
            part["rgba"] = list(np.asarray(vis.vertex_colors, float).mean(axis=0)[:4] / 255.0)
        part["rgba"][3] = 1.0
        parts.append(part)
    return parts


def extents(parts):
    v = np.concatenate([p["v"] for p in parts])
    lo, hi = v.min(0), v.max(0)
    return lo, hi


def fit_score(size_asset, box):
    """Proportion mismatch (scale-free): long side, short side and height, asset vs box (both footprints sorted)."""
    a = sorted(size_asset[:2], reverse=True) + [size_asset[2]]
    b = sorted(box[:2], reverse=True) + [box[2]]
    return abs(math.log((a[0] / a[2]) / (b[0] / b[2]))) + abs(math.log((a[1] / a[2]) / (b[1] / b[2])))


# ---------------------------------------------------------------------------------------------------------------- the scan
def scan_mesh(scan):
    v, f, c = rm.load(scan)
    v = rm.to_mujoco(v.astype(np.float64))
    z0, _ = rm.floor_height(v, f, c)
    v[:, 2] -= z0
    return v, f, c


def voxels(v, faces, origin, shape, voxel):
    occ = np.zeros(shape, dtype=bool)
    if len(faces) == 0:
        return occ
    pts = rm.sample_surface(v, faces, voxel / 2)
    pts = pts[(pts[:, 2] > 0.01) & (pts[:, 2] < 2.0)]
    idx = np.floor((pts - [origin[0], origin[1], 0.0]) / voxel).astype(int)
    idx = idx[(idx >= 0).all(axis=1) & (idx < shape).all(axis=1)]
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return occ


def min_area_rect(xy):
    """Smallest rotated rectangle around 2D points: centre, yaw (rad, of the first side), size (along yaw, across)."""
    best = None
    for deg in np.arange(0, 90, 0.5):
        t = math.radians(deg)
        R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        q = xy @ R
        lo, hi = q.min(0), q.max(0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            best = (area, t, R @ ((lo + hi) / 2), hi - lo)
    _, t, centre, size = best
    return centre, t, size


def extent(x, q=0.03):
    """Edges of an about uniform spread, robust to stray points: the q and 1-q quantiles lie q of the width inside the edges."""
    a, b = np.quantile(x, [q, 1 - q])
    w = (b - a) / (1 - 2 * q)
    return a - q * w, b + q * w


def robust_rect(xy, q=0.03):
    """Smallest rotated rectangle by the robust extent (stray voxels do not stretch it): centre, yaw, size."""
    best = None
    for deg in np.arange(0, 90, 0.5):
        t = math.radians(deg)
        R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        qq = xy @ R
        (l0, h0), (l1, h1) = extent(qq[:, 0], q), extent(qq[:, 1], q)
        area = (h0 - l0) * (h1 - l1)
        if best is None or area < best[0]:
            best = (area, t, R @ np.array([(l0 + h0) / 2, (l1 + h1) / 2]), np.array([h0 - l0, h1 - l1]))
    _, t, centre, size = best
    return centre, t, size


def box_corners_cells(centre, yaw, size, origin, voxel, shape):
    """Grid cells (i, j) whose centres lie inside a rotated rectangle."""
    i, j = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    p = np.stack([origin[0] + (i + 0.5) * voxel, origin[1] + (j + 0.5) * voxel], -1) - centre
    c, s = math.cos(yaw), math.sin(yaw)
    u, w = p[..., 0] * c + p[..., 1] * s, -p[..., 0] * s + p[..., 1] * c
    return (np.abs(u) <= size[0] / 2) & (np.abs(w) <= size[1] / 2)


# ---------------------------------------------------------------------------------------------------------------- building
def place(parts, centre, yaw, size, height, free_side):
    """Scale and turn the model into the box. Front (-y after gltf_to_mujoco) goes to box side `free_side` (unit vector in the
    box frame: (+-1, 0) or (0, +-1)). Returns parts with world vertices."""
    lo, hi = extents(parts)
    c0 = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    best = None
    for k in range(4):                                             # quarter turns of the model
        a = k * math.pi / 2
        Rk = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        ext = np.abs(Rk[:2, :2]) @ (hi - lo)[:2]
        front = Rk[:2, :2] @ np.array([0.0, -1.0])
        long_ok = (ext[0] >= ext[1]) == (size[0] >= size[1])
        score = (0 if long_ok else 10) - float(front @ free_side)
        if best is None or score < best[0]:
            best = (score, Rk, ext)
    _, Rk, ext = best
    S = np.array([size[0] / max(ext[0], 1e-6), size[1] / max(ext[1], 1e-6), height / max(hi[2] - lo[2], 1e-6)])
    Rb = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    out = []
    for p in parts:
        w = ((p["v"] - c0) @ Rk.T) * S
        out.append(dict(p, v=w @ Rb.T + [centre[0], centre[1], 0.0]))
    return out, S.tolist()


def free_side(centre, yaw, size, free, origin, voxel, reach=0.5):
    """Which side of the box faces the most free floor within `reach` (box frame unit vector)."""
    best, side = -1, np.array([0.0, -1.0])
    for d in ([1, 0], [-1, 0], [0, 1], [0, -1]):
        d = np.array(d, float)
        half = size[0] / 2 if d[0] else size[1] / 2
        c, s = math.cos(yaw), math.sin(yaw)
        world = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
        n = 0
        for r in np.arange(0.05, reach, voxel):
            for t in np.linspace(-0.4, 0.4, 9):
                along = (size[1] if d[0] else size[0]) * t
                perp = np.array([-world[1], world[0]])
                p = centre + world * (half + r) + perp * along
                i, j = np.floor((p - origin) / voxel).astype(int)
                if 0 <= i < free.shape[0] and 0 <= j < free.shape[1] and free[i, j]:
                    n += 1
        if n > best:
            best, side = n, d
    return side


def write_obj(path, v, f, uv=None):
    with open(path, "w") as fh:
        fh.write("".join(f"v {a:.5f} {b:.5f} {c:.5f}\n" for a, b, c in v))
        if uv is not None:
            fh.write("".join(f"vt {a:.6f} {b:.6f}\n" for a, b in uv))
            fh.write("".join(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n" for a, b, c in f))
        else:
            fh.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f))


def build(scan, room, out, seed=0):
    scan, room, out = Path(scan), Path(room), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "assets").mkdir(exist_ok=True)
    grid = np.load(room / "room-grid.npz")
    origin, voxel = grid["origin"], float(grid["cell"])
    shape = (*grid["occupied"].shape, int(np.ceil(2.0 / voxel)))
    v, f, c = scan_mesh(scan)
    names = np.array(rm.CLASSES + [str(i) for i in range(len(rm.CLASSES), 256)])
    cls = names[c]
    keep_tri = cls != "ceiling"
    obj_tri = ~np.isin(cls, list(SHELL))
    occ_obj = voxels(v, f[obj_tri], origin, shape, voxel)
    parts_lab, n_parts = ndimage.label(occ_obj, structure=np.ones((3, 3, 3)))
    free_scan = grid["floor"] & ~grid["occupied"]

    marks = json.loads((room / "landmarks.json").read_text())["landmarks"]
    ov = Objaverse()
    rng = np.random.default_rng(seed)
    objects, skipped, groups = [], [], {}
    occ_idx = np.argwhere(parts_lab > 0)
    for lm in marks:
        word = lm["name"].split(" by ")[0].split()[-1].lower()
        if word not in KINDS:
            skipped.append({"name": lm["name"], "why": "not a furniture kind"})
            continue
        ijk = np.floor((np.array([lm["x"], lm["y"], lm["z"]]) - [origin[0], origin[1], 0]) / voxel).astype(int)
        d = np.linalg.norm((occ_idx - ijk) * voxel, axis=1)
        if len(d) == 0 or d.min() > 0.3:
            skipped.append({"name": lm["name"], "why": f"no object voxels within 0.3 m (nearest {d.min():.2f} m)"})
            continue
        label = int(parts_lab[tuple(occ_idx[np.argmin(d)])])
        groups.setdefault(label, {}).setdefault(word, []).append(lm)
    for label, kinds in groups.items():
        # one part, several furniture landmarks: each voxel goes to the nearest landmark point (same kind = one object)
        cells = np.argwhere(parts_lab == label)
        pos = (cells + 0.5) * voxel + [origin[0], origin[1], 0.0]
        words = list(kinds)
        seeds = [np.array([[m["x"], m["y"], m["z"]] for m in kinds[w]]) for w in words]
        dist = np.stack([np.linalg.norm(pos[:, None, :] - sd[None], axis=2).min(axis=1) for sd in seeds], 1)
        owner = np.argmin(dist, axis=1)
        for gi, word in enumerate(words):
            sub = cells[owner == gi]
            names = [m["name"] for m in kinds[word]]
            if len(sub) < 8:
                skipped.append({"name": " + ".join(names), "why": f"only {len(sub)} voxels after splitting the part"})
                continue
            centre, yaw, size = robust_rect(origin + (sub[:, :2] + 0.5) * voxel)
            size = size + voxel                                    # cell centres -> cell edges
            height = min(2.0, extent((sub[:, 2] + 0.5) * voxel)[1] + voxel / 2)
            objects.append({"name": " + ".join(names), "kind": word, "categories": KINDS[word], "part": label,
                            "shared_part_with": [w for w in words if w != word], "voxels": int(len(sub)),
                            "centre": [round(float(x), 3) for x in centre], "yaw_deg": round(math.degrees(yaw), 1),
                            "size_m": [round(float(size[0]), 3), round(float(size[1]), 3), round(float(height), 3)]})

    # swapped parts leave the scan's look and collision; their boxes come back as single boxes
    swapped = np.isin(parts_lab, [o["part"] for o in objects])
    tri_c = v[f].mean(axis=1)
    ti = np.floor((tri_c - [origin[0], origin[1], 0]) / voxel).astype(int)
    inside = (ti >= 0).all(axis=1) & (ti < shape).all(axis=1)
    drop = np.zeros(len(f), bool)
    hit = np.zeros(len(f), bool)
    hit[inside] = swapped[ti[inside, 0], ti[inside, 1], ti[inside, 2]]
    near = ndimage.binary_dilation(swapped, iterations=1)
    hit2 = np.zeros(len(f), bool)
    hit2[inside] = near[ti[inside, 0], ti[inside, 1], ti[inside, 2]]
    drop = obj_tri & (hit | hit2)
    rest_occ = voxels(v, f[keep_tri & ~drop & (cls != "floor")], origin, shape, voxel)

    xml_assets, xml_geoms, credits = [], [], []
    occ_top_boxes = np.zeros(grid["occupied"].shape, bool)
    for n, o in enumerate(objects):
        cands, tried = ov.candidates(o["categories"], rng)
        o["candidates_tried"], o["candidates"] = tried, []
        best = None
        for cnd in cands:
            try:
                parts = load_model(cnd["glb"])
                lo, hi = extents(parts)
                sz = hi - lo
                if min(sz) <= 0:
                    raise ValueError("flat model")
                score = fit_score(sz, o["size_m"])
            except Exception as e:                                 # a model that does not load is noted and skipped
                o["candidates"].append({"uid": cnd["uid"], "error": type(e).__name__})
                continue
            o["candidates"].append({"uid": cnd["uid"], "name": cnd["name"], "fit": round(score, 3)})
            if best is None or score < best[0]:
                best = (score, cnd, parts)
        if best is None:
            o["model"] = None
            continue
        score, cnd, parts = best
        size = o["size_m"]
        side = free_side(np.array(o["centre"]), math.radians(o["yaw_deg"]), size, free_scan, origin, voxel)
        placed, scale = place(parts, o["centre"], math.radians(o["yaw_deg"]), size, size[2], side)
        o["model"] = {k: cnd[k] for k in ("uid", "name", "licence", "author", "link", "faces")}
        o["model"].update(fit=round(score, 3), scale=[round(s, 3) for s in scale], parts=len(placed))
        credits.append(f'"{cnd["name"]}" by {cnd["author"]} ({cnd["link"]}), {cnd["licence"]}, scaled and placed')
        folder = out / "assets" / f"obj{n}"
        folder.mkdir(exist_ok=True)
        for k, p in enumerate(placed):
            mesh = f"obj{n}_p{k}"
            write_obj(folder / f"p{k}.obj", p["v"], p["f"], p["uv"] if p["image"] is not None else None)
            xml_assets.append(f'    <mesh name="{mesh}" file="assets/obj{n}/p{k}.obj" inertia="shell"/>')
            if p["image"] is not None:
                img = p["image"].convert("RGB")
                img.thumbnail((1024, 1024))
                img.save(folder / f"t{k}.png")
                xml_assets.append(f'    <texture name="{mesh}_t" type="2d" file="assets/obj{n}/t{k}.png"/>'
                                  f'<material name="{mesh}_m" texture="{mesh}_t" specular="0.1" shininess="0.1"/>')
                look = f'material="{mesh}_m"'
            else:
                look = 'rgba="{:.3f} {:.3f} {:.3f} 1"'.format(*p["rgba"][:3])
            xml_geoms.append(f'      <geom name="{mesh}" type="mesh" mesh="{mesh}" {look} contype="0" conaffinity="0" group="1"/>')
        cx, cy = o["centre"]
        # a quaternion, not euler: the robot scene compiles with angle="radian", a lone room.xml with degrees
        qw, qz = math.cos(math.radians(o["yaw_deg"]) / 2), math.sin(math.radians(o["yaw_deg"]) / 2)
        xml_geoms.append(f'      <geom name="obj{n}_box" type="box" pos="{cx:.4f} {cy:.4f} {size[2] / 2:.4f}" '
                         f'size="{size[0] / 2:.4f} {size[1] / 2:.4f} {size[2] / 2:.4f}" quat="{qw:.6f} 0 0 {qz:.6f}" '
                         f'group="3" rgba="0.2 0.4 0.9 0.25"/>')
        occ_top_boxes |= box_corners_cells(np.array(o["centre"]), math.radians(o["yaw_deg"]), size[:2], origin, voxel,
                                           occ_top_boxes.shape)

    # room mesh without the swapped furniture, collision boxes for the rest
    fk = f[keep_tri & ~drop]
    with open(out / "room.obj", "w") as fh:
        fh.write("# room mesh from a phone scan without the swapped furniture, MuJoCo frame\n")
        fh.write("".join(f"v {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in v))
        fh.write("".join(f"f {a + 1} {b + 1} {d + 1}\n" for a, b, d in fk))
    boxes = rm.merge_boxes(rest_occ)
    geoms = ['      <geom name="room_look" type="mesh" mesh="room" contype="0" conaffinity="0" group="1" rgba="0.82 0.80 0.76 1"/>',
             '      <geom name="room_floor" type="plane" size="0 0 0.05" rgba="0.6 0.6 0.6 0" group="3"/>']
    for k, (i, j, kk, ni, nj) in enumerate(boxes):
        geoms.append(f'      <geom name="room_box{k}" type="box" pos="{origin[0] + (i + ni / 2) * voxel:.4f} '
                     f'{origin[1] + (j + nj / 2) * voxel:.4f} {(kk + 0.5) * voxel:.4f}" size="{ni * voxel / 2:.4f} '
                     f'{nj * voxel / 2:.4f} {voxel / 2:.4f}" group="3" rgba="0.9 0.3 0.2 0.25"/>')
    (out / "room.xml").write_text('<mujoco model="room-similar">\n  <asset>\n    <mesh name="room" file="room.obj"/>\n'
                                  + "\n".join(xml_assets) + '\n  </asset>\n  <worldbody>\n    <body name="room">\n'
                                  + "\n".join(geoms + xml_geoms) + "\n    </body>\n  </worldbody>\n</mujoco>\n")
    shell_top = rest_occ.any(axis=2)
    occupied = shell_top | occ_top_boxes
    np.savez(out / "room-grid.npz", occupied=occupied, floor=grid["floor"], origin=origin, cell=voxel)
    img = np.where(occupied.T[::-1], 40, 235).astype(np.uint8)
    rgb = np.stack([img] * 3, -1)
    rgb[occ_top_boxes.T[::-1]] = [60, 100, 220]
    Image.fromarray(rgb).resize((occupied.shape[0] * 6, occupied.shape[1] * 6), Image.NEAREST).save(out / "room-top.png")

    # claim 2: free floor vs the scan copy, and the empty shell as the baseline
    def iou(a, b):
        return float((a & b).sum() / max((a | b).sum(), 1))
    floor = grid["floor"]
    layout = {"free_iou_similar_vs_scan": round(iou(floor & ~occupied, free_scan), 4),
              "free_iou_empty_shell_vs_scan": round(iou(floor & ~shell_top, free_scan), 4),
              "free_cells_scan": int(free_scan.sum()), "free_cells_similar": int((floor & ~occupied).sum())}
    info = {"scan": str(scan), "room": str(room), "seed": seed, "object_parts_in_scan": int(n_parts), "objects": objects,
            "skipped_landmarks": skipped, "layout": layout, "triangles_dropped": int(drop.sum()), "collision_boxes": len(boxes)}
    (out / "similar.json").write_text(json.dumps(info, indent=1))
    (out / "credits.txt").write_text("3D models from Objaverse 1.0 (ODC-By 1.0); each model's own licence:\n" + "\n".join(credits) + "\n")
    (out / "room.json").write_text(json.dumps({"similar_of": str(room), "objects": len(objects)}, indent=1))
    print(json.dumps({"objects": [(o["name"], o["size_m"], (o.get("model") or {}).get("name"), (o.get("model") or {}).get("fit"))
                                  for o in objects], "skipped": skipped, "layout": layout}, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = {k: a[a.index(k) + 1] for k in ("--room", "--out", "--seed") if k in a}
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    if pos[0] == "build":
        scan = Path(pos[1])
        room = Path(opt.get("--room", f"build/twin/{scan.name}"))
        build(scan, room, opt.get("--out", f"{room}-similar"), int(opt.get("--seed", 0)))
    else:
        raise SystemExit(__doc__)
