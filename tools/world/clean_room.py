"""A CLEAN room (E30): a scanned room's size and layout rebuilt from parts and open 3D models, with its lights. No scan mesh.

    .venv/bin/python tools/world/clean_room.py measure logs/phone/world-<time> [--out build/twin/<scan>-clean]
    .venv/bin/python tools/world/clean_room.py build build/twin/<scan>-clean [--seed 0]
    .venv/bin/python tools/world/clean_room.py light build/twin/<scan>-clean     (E30 claim 3: where the light lands)

measure: the room in its own axes (u, w; the dominant wall direction of the scan, so walls run along u and w):
  wall lines = area-weighted peaks of wall/door/window triangles that face along u or w; floor polygon = 5 cm cells covered by
  floor or ceiling triangles, made rectilinear on those lines; ceiling height = area median of ceiling triangles; doors and
  windows = clusters of door/window triangles, each on its nearest wall (extent 2-98 %, height range); lights = fittings picked
  by eye in photos (judged.json "picks"), lifted to 3D by the photo's LiDAR depth and ARKit pose. -> measured.json
build: judged.json (what each thing is, written by a person or a model from the photos; private) + measured.json ->
  room.obj        the floor (polygon with tile UVs), the look the robot scene draws as "room"
  room-texture.png  one floor tile; textures/*.png made here (plaster, wood, paint, fabric); sky = a gradient skybox: no outside licences
  room.xml        walls as slabs with the openings cut (collide), door, cupboard doors + loft, window frame and bars, curtains, fan, tube
                  light (emissive tube + 2 spots into the room + 3 at its own wall), daylight (directional sun + a sky light outside the window, both
                  casting shadows, so light comes in through the window), a fill light: 8 lights, the most MuJoCo draws; furniture = Objaverse CC-BY/CC0 models
                  (tools/world/similar_world.py) scaled into the judged sizes, collision = each model's own 5 cm voxels
  room-grid.npz   occupied / floor cells from above (same meaning as tools/world/room_to_mujoco.py), origin, cell
  clean.json      everything placed, sizes, models, licences; credits.txt; room-top.png
Every room test runs in it (sim/test_twin_drive.py, sim/show_twin_tasks.py). Coordinates: room axes, metres, floor z = 0.
The transform back to the scan's MuJoCo frame (rotation by the measured yaw) is in measured.json.
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import room_to_mujoco as rm  # noqa: E402
import similar_world as sw  # noqa: E402

CELL = 0.05
WALL_T = 0.12            # m, wall slab thickness (outside the floor polygon)
MAX_LIGHTS = 8       # lights MuJoCo 4.1's renderer draws, the headlight included (checked)
SURFACE = ("wall", "door", "window")


# ------------------------------------------------------------------------------------------------------------------ measure
def triangles(scan):
    v, f, c = sw.scan_mesh(scan)
    tri = v[f]
    cen = tri.mean(1)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    cls = np.array(rm.CLASSES + ["?"] * 250)[c]
    return v, f, cen, n, area, cls


def dominant_yaw(n, area, cls, cen):
    """Wall direction (deg, 0-90) from the area-weighted histogram of horizontal wall normals."""
    m = np.isin(cls, SURFACE) & (np.abs(n[:, 2]) < 0.3) & (cen[:, 2] > 0.3) & (cen[:, 2] < 2.5)
    ang = np.degrees(np.arctan2(n[m, 1], n[m, 0])) % 90
    h, e = np.histogram(ang, bins=180, range=(0, 90), weights=area[m])
    k = int(np.argmax(np.convolve(np.r_[h[-3:], h, h[:3]], np.ones(7), "valid")))
    return float(e[k] + 0.25)


def rot(yaw_deg):
    t = math.radians(yaw_deg)
    return np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])      # scan (x, y) -> room (u, w)


def peaks(x, wts, min_area=0.15, sep=0.12):
    """Positions of wall lines: 1 cm histogram smoothed over 5 cm, local maxima holding >= min_area m2, >= sep apart."""
    lo, hi = np.floor(x.min() * 100) / 100 - 0.1, np.ceil(x.max() * 100) / 100 + 0.1
    h, e = np.histogram(x, bins=np.arange(lo, hi + 0.01, 0.01), weights=wts)
    s = np.convolve(h, np.ones(5), "same")
    order = np.argsort(s)[::-1]
    out = []
    for i in order:
        if s[i] < min_area:
            break
        c = e[i] + 0.005
        if all(abs(c - p) >= sep for p, _ in out):
            out.append((float(c), float(s[i])))
    return sorted(out)


def mask_lines(inside, origin, axis):
    """Edges of the inside mask along one axis (cell boundaries where many cells change): extra polygon line candidates."""
    d = np.diff(inside.astype(int), axis=axis)
    counts = np.abs(d).sum(axis=1 - axis)
    out = []
    for i in np.nonzero(counts >= 10)[0]:
        out.append(float(origin[axis] + (i + 1) * CELL))
    return out


def merge_lines(peaks_, extra, sep=0.25):
    """Wall peaks first (strongest first), then mask edges, each kept only if >= sep from every line kept so far (a strip
    thinner than sep is a niche or a recess, not a part of the floor)."""
    kept = []
    for x, _ in sorted(peaks_, key=lambda p: -p[1]):
        if all(abs(x - y) >= sep for y in kept):
            kept.append(x)
    for x in extra:
        if all(abs(x - y) >= sep for y in kept):
            kept.append(x)
    return sorted(kept)


def polygon_cells(lines_u, lines_w, inside, origin):
    """Partition by the lines; a partition rectangle is inside if >= 50 % of its cells are. Returns the inside rectangles."""
    us, ws = sorted(set(round(x, 3) for x in lines_u)), sorted(set(round(x, 3) for x in lines_w))
    rects = []
    for a, b in zip(us[:-1], us[1:]):
        for c, d in zip(ws[:-1], ws[1:]):
            i0, i1 = int(round((a - origin[0]) / CELL)), int(round((b - origin[0]) / CELL))
            j0, j1 = int(round((c - origin[1]) / CELL)), int(round((d - origin[1]) / CELL))
            block = inside[max(i0, 0):max(i1, 0), max(j0, 0):max(j1, 0)]
            if block.size and block.mean() >= 0.5:
                rects.append((a, b, c, d))
    return us, ws, rects


def boundary(us, ws, rects):
    """Wall segments of the union of grid rectangles: [(p0, p1, inward normal)], collinear pieces joined."""
    inside = {(r[0], r[2]) for r in rects}
    ui, wi = {u: k for k, u in enumerate(us)}, {w: k for k, w in enumerate(ws)}
    segs = []
    for a, b, c, d in rects:
        ia, ic = ui[a], wi[c]
        nb = {"-u": (us[ia - 1], c) if ia > 0 else None, "+u": (b, c) if ia + 1 < len(us) - 1 else None,
              "-w": (a, ws[ic - 1]) if ic > 0 else None, "+w": (a, d) if ic + 1 < len(ws) - 1 else None}
        for side, key in nb.items():
            if key is not None and key in inside:
                continue
            if side == "-u":
                segs.append(((a, c), (a, d), (1.0, 0.0)))
            elif side == "+u":
                segs.append(((b, c), (b, d), (-1.0, 0.0)))
            elif side == "-w":
                segs.append(((a, c), (b, c), (0.0, 1.0)))
            else:
                segs.append(((a, d), (b, d), (0.0, -1.0)))
    # join collinear touching pieces with the same normal
    joined = True
    while joined:
        joined = False
        for i in range(len(segs)):
            for j in range(len(segs)):
                if i == j:
                    continue
                (p0, p1, n0), (q0, q1, n1) = segs[i], segs[j]
                if n0 == n1 and p1 == q0:
                    segs[i] = (p0, q1, n0)
                    segs.pop(j)
                    joined = True
                    break
            if joined:
                break
    return [{"p0": list(s[0]), "p1": list(s[1]), "inward": list(s[2])} for s in segs]


def lift_picks(scan, picks):
    """[{"photo", "px": [x, y] in an 800 x 600 view of the lying picture}] -> 3D points (ARKit frame) from LiDAR + pose."""
    import landmarks as lmk
    out = []
    for pk in picks:
        p = lmk.Photo(f"{scan}/{pk['photo']}")
        u, v = pk["px"][0] / 800 * p.W, pk["px"][1] / 600 * p.H
        q = p.lift((p.H - v) / p.H, u / p.W)
        out.append(None if q is None else [float(x) for x in q])
    return out


def measure(scan, out):
    scan, out = Path(scan), Path(out)
    judged = json.loads((out / "judged.json").read_text())
    room_json = json.loads((Path("build/twin") / scan.name / "room.json").read_text())
    v, f, cen, n, area, cls = triangles(scan)
    yaw = dominant_yaw(n, area, cls, cen)
    R = rot(yaw)
    uv = cen[:, :2] @ R.T
    nr = n[:, :2] @ R.T
    vert = np.isin(cls, SURFACE) & (np.abs(n[:, 2]) < 0.3) & (cen[:, 2] > 0.3) & (cen[:, 2] < 2.5)
    fu = vert & (np.abs(nr[:, 0]) > 0.9)
    fw = vert & (np.abs(nr[:, 1]) > 0.9)
    pu, pw = peaks(uv[fu, 0], area[fu]), peaks(uv[fw, 1], area[fw])

    # inside: the floor and what stands on it (anything but wall / ceiling / door / window below 1.2 m), seen from above on
    # 5 cm cells, holes filled. Not the ceiling: a closet behind closed doors has a ceiling too.
    # (E30 amendment 1: the registration said floor + ceiling; that cover is still scored, as "registered_cover")
    cover = (cls == "floor") | (~np.isin(cls, ("wall", "ceiling", "door", "window")) & (cen[:, 2] < 1.2))
    cover_reg = np.isin(cls, ("floor", "ceiling"))
    q = rm.sample_surface(v, f[cover], CELL / 2)[:, :2] @ R.T
    q_reg = rm.sample_surface(v, f[cover_reg], CELL / 2)[:, :2] @ R.T
    both = np.vstack([q, q_reg])
    origin = np.floor(both.min(axis=0) / CELL) * CELL - 0.5
    shape = tuple(np.ceil((both.max(axis=0) - origin + 0.5) / CELL).astype(int))

    def cover_mask(qq):
        m_ = np.zeros(shape, bool)
        ij = np.floor((qq - origin) / CELL).astype(int)
        m_[ij[:, 0], ij[:, 1]] = True
        m_ = ndimage.binary_fill_holes(ndimage.binary_closing(m_, iterations=2))
        lab, k = ndimage.label(m_)
        return lab == (1 + int(np.argmax(ndimage.sum(m_, lab, range(1, k + 1)))))
    inside, inside_reg = cover_mask(q), cover_mask(q_reg)

    lines_u = merge_lines(pu, mask_lines(inside, origin, 0))
    lines_w = merge_lines(pw, mask_lines(inside, origin, 1))
    us, ws, rects = polygon_cells(lines_u, lines_w, inside, origin)
    # cleaner: drop parts thinner than ~0.2 m and pieces cut off from the main floor, then decide the rectangles again
    pm = rect_mask(rects, origin, inside.shape)
    pm = ndimage.binary_opening(pm, iterations=2)
    lab, k = ndimage.label(pm)
    pm = lab == (1 + int(np.argmax(ndimage.sum(pm, lab, range(1, k + 1)))))
    us, ws, rects = polygon_cells(us, ws, pm, origin)
    walls = boundary(us, ws, rects)

    # each wall's offset to the nearest scan peak of its own direction (claim 1)
    for wl in walls:
        along_u = wl["inward"][0] != 0
        x = wl["p0"][0] if along_u else wl["p0"][1]
        cands = pu if along_u else pw
        wl["scan_peak_offset_m"] = round(min((abs(x - p) for p, _ in cands), default=99.0), 3)

    cz, ca = cen[cls == "ceiling", 2], area[cls == "ceiling"]
    o = np.argsort(cz)
    height = float(cz[o][np.searchsorted(np.cumsum(ca[o]) / ca.sum(), 0.5)])

    # openings: clusters of door / window triangles on their nearest wall
    openings = []
    for name in ("door", "window"):
        m = cls == name
        p, z, a = uv[m], cen[m, 2], area[m]
        g = np.zeros((int(10 / 0.1),) * 2, bool)
        gij = np.clip(np.floor((p + 5) / 0.1).astype(int), 0, g.shape[0] - 1)
        g[gij[:, 0], gij[:, 1]] = True
        lab, k = ndimage.label(ndimage.binary_dilation(g, iterations=1))
        li = lab[gij[:, 0], gij[:, 1]]
        for c in range(1, k + 1):
            s = li == c
            if a[s].sum() < 0.08:
                continue
            centre = p[s].mean(axis=0)
            wi = int(np.argmin([seg_dist(centre, wl) for wl in walls]))
            wl = walls[wi]
            d = np.subtract(wl["p1"], wl["p0"])
            d = d / np.linalg.norm(d)
            t = (p[s] - wl["p0"]) @ d
            openings.append({"class": name, "wall": wi, "area_m2": round(float(a[s].sum()), 3),
                             "centre": [round(float(x), 3) for x in centre],
                             "along_m": [round(float(np.percentile(t, 2)), 3), round(float(np.percentile(t, 98)), 3)],
                             "z_m": [round(float(np.percentile(z[s], 2)), 3), round(float(np.percentile(z[s], 98)), 3)],
                             "wall_distance_m": round(seg_dist(centre, wl), 3)})

    floor_y = room_json["floor_arkit_y_m"]
    lights = {}
    for name, ends in judged.get("picks", {}).items():
        pts3 = []
        for group in ends:
            got = [q for q in lift_picks(scan, group) if q is not None]
            arr = np.array([[q[0], -q[2]] for q in got])              # ARKit -> scan MuJoCo x, y
            room = arr @ R.T
            hz = np.array([q[1] - floor_y for q in got])
            pts3.append({"room_uw": [round(float(x), 3) for x in room.mean(axis=0)], "height_m": round(float(hz.mean()), 3),
                         "spread_m": round(float(np.linalg.norm(room - room.mean(axis=0), axis=1).max() if len(room) > 1 else 0), 3),
                         "photos": [g["photo"] for g in group], "lifted": len(got)})
        lights[name] = pts3

    area_poly = sum((r[1] - r[0]) * (r[3] - r[2]) for r in rects)
    poly_mask = rect_mask(rects, origin, inside.shape)
    iou = float((poly_mask & inside).sum() / max((poly_mask | inside).sum(), 1))
    ii = np.argwhere(inside)
    bb = np.zeros_like(inside)
    bb[ii[:, 0].min():ii[:, 0].max() + 1, ii[:, 1].min():ii[:, 1].max() + 1] = True
    iou_bb = float((bb & inside).sum() / max((bb | inside).sum(), 1))
    iou_reg = float((poly_mask & inside_reg).sum() / max((poly_mask | inside_reg).sum(), 1))
    # independent wall check (the lines above are chosen from the scan's peaks, so their offset is 0 by construction):
    # area-weighted median distance of the scan's vertical wall triangles to the nearest clean wall of the same direction
    dists, wts = [], []
    for sel, axis in ((fu, 0), (fw, 1)):
        par = [w_ for w_ in walls if (w_["inward"][axis] != 0)]
        for (x_, y_), a_ in zip(uv[sel], area[sel]):
            dd_ = [abs((x_, y_)[axis] - w_["p0"][axis]) + max(0.0, abs((x_, y_)[1 - axis] - (w_["p0"][1 - axis] + w_["p1"][1 - axis]) / 2)
                   - abs(w_["p1"][1 - axis] - w_["p0"][1 - axis]) / 2) for w_ in par]
            dists.append(min(dd_)); wts.append(a_)
    o_ = np.argsort(dists)
    cw = np.cumsum(np.array(wts)[o_]) / np.sum(wts)
    wall_tri_med = float(np.array(dists)[o_][np.searchsorted(cw, 0.5)])
    wall_tri_p90 = float(np.array(dists)[o_][np.searchsorted(cw, 0.9)])
    info = {"scan": str(scan), "yaw_deg": round(yaw, 2), "about": "room (u, w) = R @ scan MuJoCo (x, y), R = [[c, s], [-s, c]]",
            "height_m": round(height, 3), "floor_area_m2": round(area_poly, 3), "rects": rects, "walls": walls,
            "openings": openings, "lights": lights, "wall_peaks_u": pu, "wall_peaks_w": pw,
            "claim1": {"floor_iou_polygon_vs_scan_cover": round(iou, 4), "floor_iou_bounding_rect_vs_scan_cover": round(iou_bb, 4),
                       "floor_iou_polygon_vs_registered_cover_floor_ceiling": round(iou_reg, 4),
                       "wall_triangles_to_clean_walls_median_m": round(wall_tri_med, 3), "wall_triangles_p90_m": round(wall_tri_p90, 3),
                       "wall_offset_median_m": round(float(np.median([w["scan_peak_offset_m"] for w in walls])), 3),
                       "wall_offsets_m": [w["scan_peak_offset_m"] for w in walls], "ceiling_m": round(height, 3)},
            "cover_origin": origin.tolist(), "cell": CELL}
    np.save(out / "scan-cover.npy", inside)
    np.save(out / "scan-cover-registered.npy", inside_reg)
    (out / "measured.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("yaw_deg", "height_m", "floor_area_m2", "claim1")}, indent=1))
    for wl in walls:
        print("wall", wl)
    for op in openings:
        print("opening", op)
    print("lights", json.dumps(lights))


def seg_dist(p, wl):
    a, b = np.array(wl["p0"]), np.array(wl["p1"])
    t = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a))))


def rect_mask(rects, origin, shape):
    m = np.zeros(shape, bool)
    for a, b, c, d in rects:
        i0, i1 = int(round((a - origin[0]) / CELL)), int(round((b - origin[0]) / CELL))
        j0, j1 = int(round((c - origin[1]) / CELL)), int(round((d - origin[1]) / CELL))
        m[max(i0, 0):max(i1, 0), max(j0, 0):max(j1, 0)] = True
    return m


# ------------------------------------------------------------------------------------------------------------- textures
def noise(h, w, scale, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(h // scale + 2, w // scale + 2))
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize((w, h), Image.BICUBIC))


def make_textures(folder):
    """Plain textures drawn here (no outside licence): floor tile, plaster, wood, blue paint, curtain fabric."""
    folder.mkdir(exist_ok=True)
    s = 512
    # floor tile: off-white glazed tile, a soft speckle, grout on two edges (the texture repeats once per 0.60 m tile)
    t = 236 + 4 * noise(s, s, 32, 1) + 2 * noise(s, s, 4, 2)
    img = np.stack([t, t - 2, t - 7], -1)
    img[:6, :], img[:, :6] = [176, 172, 165], [176, 172, 165]
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(folder.parent / "room-texture.png")
    # plaster: cream, low-frequency unevenness
    t = 226 + 5 * noise(s, s, 64, 3) + 3 * noise(s, s, 6, 4)
    Image.fromarray(np.clip(np.stack([t + 4, t, t - 22], -1), 0, 255).astype(np.uint8)).save(folder / "plaster.png")
    # wood: warm brown with grain along the first axis
    y = np.arange(s)[:, None]
    grain = 12 * np.sin(y / 3.0 + 6 * noise(s, s, 64, 5)) + 6 * noise(s, s, 8, 6)
    t = 120 + grain
    Image.fromarray(np.clip(np.stack([t + 45, t + 10, t - 30], -1), 0, 255).astype(np.uint8)).save(folder / "wood.png")
    # blue paint (cupboard doors, window frame)
    t = 4 * noise(s, s, 16, 7)
    Image.fromarray(np.clip(np.stack([88 + t, 112 + t, 128 + t], -1), 0, 255).astype(np.uint8)).save(folder / "bluepaint.png")
    # curtain: beige with small flower dots
    rng = np.random.default_rng(8)
    im = Image.fromarray(np.clip(np.stack([np.full((s, s), 214.0), np.full((s, s), 196.0), np.full((s, s), 160.0)], -1)
                                 + 5 * noise(s, s, 8, 9)[..., None], 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(90):
        x, yy, r = rng.integers(0, s), rng.integers(0, s), rng.integers(6, 14)
        col = [(190, 120, 110), (150, 120, 90), (120, 140, 100)][rng.integers(0, 3)]
        d.ellipse([x - r, yy - r, x + r, yy + r], fill=col)
    im.filter(ImageFilter.GaussianBlur(1.2)).save(folder / "curtain.png")


# ----------------------------------------------------------------------------------------------------------------- build
def box(name, centre, half, material=None, rgba=None, group=1, collide=True, yaw=0.0, extra=""):
    look = f'material="{material}"' if material else f'rgba="{rgba}"'
    col = "" if collide else ' contype="0" conaffinity="0"'
    q = "" if not yaw else f' quat="{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"'
    return (f'      <geom name="{name}" type="box" pos="{centre[0]:.4f} {centre[1]:.4f} {centre[2]:.4f}" '
            f'size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}"{q} {look} group="{group}"{col}{extra}/>')


def wall_pieces(wl, height, holes):
    """A wall slab outside the polygon edge, minus rectangular holes [(t0, t1, z0, z1)] (t along the edge from p0).
    Returns [(t0, t1, z0, z1)] solid pieces."""
    L = float(np.linalg.norm(np.subtract(wl["p1"], wl["p0"])))
    pieces = []
    cuts = sorted(holes)
    t = -WALL_T                                                    # slabs run past the corners by one thickness
    for t0, t1, z0, z1 in cuts:
        if t0 > t:
            pieces.append((t, t0, 0.0, height))
        if z0 > 0:
            pieces.append((t0, t1, 0.0, z0))
        if z1 < height:
            pieces.append((t0, t1, z1, height))
        t = t1
    if t < L + WALL_T:
        pieces.append((t, L + WALL_T, 0.0, height))
    return [p for p in pieces if p[1] - p[0] > 1e-3 and p[3] - p[2] > 1e-3]


def on_wall(wl, t, off=0.0):
    a, b = np.array(wl["p0"], float), np.array(wl["p1"], float)
    d = (b - a) / np.linalg.norm(b - a)
    nin = np.array(wl["inward"], float)
    return a + d * t + nin * off, d, nin


def yaw_of(d):
    return math.atan2(d[1], d[0])


def curtain_mesh(width, height, folds, depth=0.05, nu=48, nv=8):
    """A hanging curtain: a sheet with sine folds; x across, y = fold depth (towards the room), z up. Vertices, faces, uvs."""
    xs = np.linspace(0, width, nu)
    zs = np.linspace(0, height, nv)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    Y = depth / 2 * np.sin(X / width * folds * 2 * math.pi)
    v = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    uv = np.stack([X.ravel() / 0.5, Z.ravel() / 0.5], 1)
    f = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            a, b, c, d = i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1
            f += [(a, b, c), (a, c, d), (a, c, b), (a, d, c)]       # both faces drawn
    return v, np.array(f), uv


def build(out, seed=0):
    out = Path(out)
    J = json.loads((out / "judged.json").read_text())
    M = json.loads((out / "measured.json").read_text())
    H = J.get("ceiling_m", M["height_m"])
    tex = out / "textures"
    make_textures(tex)
    (out / "assets").mkdir(exist_ok=True)
    walls = M["walls"]
    assets = ['    <mesh name="room" file="room.obj" inertia="shell"/>',
              '    <texture name="room_tex" type="2d" file="room-texture.png"/><material name="room_mat" texture="room_tex" '
              'specular="0.3" shininess="0.4" reflectance="0.05"/>']
    # boxes take cube textures (a 2d texture is projected from above and streaks on upright faces); texuniform false = the
    # picture repeats with the box's real size. The curtain mesh has its own UVs (2d).
    for name, kind, spec in (("plaster", "cube", 0.05), ("wood", "cube", 0.2), ("bluepaint", "cube", 0.2), ("curtain", "2d", 0.0)):
        assets.append(f'    <texture name="{name}_t" type="{kind}" file="textures/{name}.png"/><material name="{name}" '
                      f'texture="{name}_t" texuniform="false" specular="{spec}" shininess="0.2"/>')
    # the sky outside the window: a skybox (drawn behind everything, casts no shadow; a box out there would shade the sun).
    # sim/test_twin_drive.py puts it in place of the robot scene's own skybox
    assets.append('    <texture name="sky_box" type="skybox" builtin="gradient" rgb1="0.55 0.72 0.92" rgb2="0.96 0.97 0.98" '
                  'width="256" height="1536"/>')
    assets.append('    <material name="tube_glow" rgba="1 1 1 1" emission="1"/>')
    assets.append('    <material name="ceiling" rgba="0.93 0.92 0.88 1" specular="0"/>')
    assets.append('    <material name="metal" rgba="0.75 0.75 0.75 1" specular="0.6" shininess="0.6"/>')
    geoms = ['      <geom name="room_look" type="mesh" mesh="room" material="room_mat" contype="0" conaffinity="0" group="1"/>',
             '      <geom name="room_floor" type="plane" size="0 0 0.05" rgba="0.6 0.6 0.6 0" group="3"/>']
    lights, placed, credits = [], [], []

    # floor look: the polygon's rectangles, UVs in tiles of 0.60 m
    vs, fs, uvs = [], [], []
    for a, b, c, d in M["rects"]:
        k = len(vs)
        for p in ((a, c), (b, c), (b, d), (a, d)):
            vs.append((p[0], p[1], 0.0))
            uvs.append((p[0] / 0.6, p[1] / 0.6))
        fs += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    with open(out / "room.obj", "w") as fh:
        fh.write("# floor of a clean room (tools/world/clean_room.py)\n")
        fh.write("".join(f"v {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in vs))
        fh.write("".join(f"vt {x:.4f} {y:.4f}\n" for x, y in uvs))
        fh.write("".join(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n" for a, b, c in fs))

    # openings judged real (doors, cupboard doors, window): matched to the measured clusters by the judged point
    holes = {i: [] for i in range(len(walls))}
    items = []
    for op in J["openings"]:
        m = min(M["openings"], key=lambda o: np.linalg.norm(np.subtract(o["centre"], op["near"])))
        wl = walls[m["wall"]]
        t0, t1 = m["along_m"]
        w = op.get("width_m", t1 - t0)
        tc = (t0 + t1) / 2
        z0 = 0.0 if op["kind"] in ("door", "cupboard_doors") else op.get("sill_m", m["z_m"][0])
        z1 = op.get("top_m", m["z_m"][1])
        holes[m["wall"]].append((tc - w / 2, tc + w / 2, z0, z1))
        items.append(dict(op, wall=m["wall"], t=(tc - w / 2, tc + w / 2), z=(z0, z1), measured=m))

    for wi, wl in enumerate(walls):
        for k, (t0, t1, z0, z1) in enumerate(wall_pieces(wl, H, holes[wi])):
            c, d, nin = on_wall(wl, (t0 + t1) / 2, -WALL_T / 2)
            geoms.append(box(f"room_box_wall{wi}_{k}", (c[0], c[1], (z0 + z1) / 2), ((t1 - t0) / 2, WALL_T / 2, (z1 - z0) / 2),
                             material="plaster", yaw=yaw_of(d)))
    # ceiling (group 4: drawn in the phone's views, left out of views from above)
    us = [x for r in M["rects"] for x in r[:2]]
    ws = [x for r in M["rects"] for x in r[2:]]
    cu, cw = (min(us) + max(us)) / 2, (min(ws) + max(ws)) / 2
    geoms.append(box("ceiling", (cu, cw, H + 0.05), ((max(us) - min(us)) / 2 + WALL_T, (max(ws) - min(ws)) / 2 + WALL_T, 0.05),
                     material="ceiling", group=4, collide=False))

    for n_it, it in enumerate(items):
        wl = walls[it["wall"]]
        t0, t1 = it["t"]
        z0, z1 = it["z"]
        tc, w = (t0 + t1) / 2, t1 - t0
        c, d, nin = on_wall(wl, tc, 0.0)
        yw = yaw_of(d)
        fr = 0.05                                                   # frame width
        # frame: two sides + top (+ bottom for a window), flush with the inner wall face
        parts = [((tc - w / 2 + fr / 2, (z0 + z1) / 2), (fr / 2, (z1 - z0) / 2)), ((tc + w / 2 - fr / 2, (z0 + z1) / 2), (fr / 2, (z1 - z0) / 2)),
                 ((tc, z1 - fr / 2), (w / 2, fr / 2))]
        if it["kind"] == "window":
            parts.append(((tc, z0 + fr / 2), (w / 2, fr / 2)))
        mat = "bluepaint" if it["kind"] in ("window", "cupboard_doors") else "wood"
        for k, ((tt, zz), (ht, hz)) in enumerate(parts):
            p, _, _ = on_wall(wl, tt, -WALL_T / 2)
            geoms.append(box(f"open{n_it}_frame{k}", (p[0], p[1], zz), (ht, WALL_T / 2 + 0.01, hz), material=mat, yaw=yw))
        inner = w - 2 * fr
        if it["kind"] == "door":
            p, _, _ = on_wall(wl, tc, -0.03)
            geoms.append(box(f"open{n_it}_leaf", (p[0], p[1], (z0 + z1 - fr) / 2), (inner / 2, 0.02, (z1 - fr - z0) / 2), material="wood", yaw=yw))
            h, _, _ = on_wall(wl, tc + inner / 2 - 0.08, 0.0)
            geoms.append(box(f"open{n_it}_handle", (h[0], h[1], 1.0), (0.06, 0.02, 0.012), material="metal", yaw=yw, collide=False))
        elif it["kind"] == "cupboard_doors":
            for s in (-1, 1):
                p, _, _ = on_wall(wl, tc + s * inner / 4, -0.03)
                geoms.append(box(f"open{n_it}_leaf{s + 1}", (p[0], p[1], (z0 + z1 - fr) / 2), (inner / 4 - 0.005, 0.02, (z1 - fr - z0) / 2),
                                 material="bluepaint", yaw=yw))
                h, _, _ = on_wall(wl, tc + s * 0.06, 0.0)
                geoms.append(box(f"open{n_it}_knob{s + 1}", (h[0], h[1], 1.05), (0.012, 0.02, 0.05), material="metal", yaw=yw, collide=False))
            if it.get("loft"):                                      # a plaster shelf slab above the doors, into the room
                lf = it["loft"]
                p, _, _ = on_wall(wl, tc, lf["depth_m"] / 2)
                geoms.append(box(f"open{n_it}_loft", (p[0], p[1], z1 + 0.05 + lf["thickness_m"] / 2),
                                 (w / 2 + 0.05, lf["depth_m"] / 2, lf["thickness_m"] / 2), material="plaster", yaw=yw))
        elif it["kind"] == "window":
            # bars and a middle rail, glassless; outside: the sky (skybox); daylight comes in through the opening
            nb = max(2, int(inner / 0.12))
            for k in range(1, nb):
                p, _, _ = on_wall(wl, tc - inner / 2 + k * inner / nb, -WALL_T / 2)
                geoms.append(box(f"open{n_it}_bar{k}", (p[0], p[1], (z0 + z1) / 2), (0.006, 0.006, (z1 - z0) / 2 - fr), material="metal", yaw=yw, collide=False))
            p, _, _ = on_wall(wl, tc, -WALL_T / 2)
            geoms.append(box(f"open{n_it}_rail", (p[0], p[1], (z0 + z1) / 2), (inner / 2, WALL_T / 2, 0.02), material="bluepaint", yaw=yw, collide=False))
            # daylight: a sky light just outside, pointing in and a little down, and the sun from the judged direction
            sl, _, _ = on_wall(wl, tc, -0.9)
            dsky = nin * 1.0 + np.array([0, 0])
            lights.append(f'      <light name="sky{n_it}" type="spot" pos="{sl[0]:.3f} {sl[1]:.3f} {z1 + 0.3:.3f}" '
                          f'dir="{dsky[0]:.3f} {dsky[1]:.3f} -0.45" cutoff="65" exponent="2" castshadow="true" '
                          f'diffuse="{J.get("sky_diffuse", 0.55)} {J.get("sky_diffuse", 0.55)} {J.get("sky_diffuse", 0.55) * 1.05:.3f}" '
                          f'specular="0.05 0.05 0.05" attenuation="1 0 0"/>')
            sun = J.get("sun", {"azimuth_into_room_deg": 20, "elevation_deg": 35, "diffuse": 0.6})
            a = math.radians(sun["azimuth_into_room_deg"])
            dn = nin * math.cos(a) + d * math.sin(a)
            e = math.radians(sun["elevation_deg"])
            sd = np.array([dn[0] * math.cos(e), dn[1] * math.cos(e), -math.sin(e)])
            # a directional light's shadow camera sits at its pos: put it 8 m upstream of the room, or walls and ceiling cast nothing
            rc = np.array([np.mean([(r[0] + r[1]) / 2 for r in M["rects"]]), np.mean([(r[2] + r[3]) / 2 for r in M["rects"]]), H / 2])
            sp = rc - sd * 8.0
            lights.append(f'      <light name="sun{n_it}" type="directional" pos="{sp[0]:.3f} {sp[1]:.3f} {sp[2]:.3f}" '
                          f'dir="{sd[0]:.3f} {sd[1]:.3f} {sd[2]:.3f}" castshadow="true" '
                          f'diffuse="{sun["diffuse"]} {sun["diffuse"] * 0.97:.3f} {sun["diffuse"] * 0.9:.3f}" specular="0.1 0.1 0.1"/>')

    # curtains: hanging sheets with folds (contype 0: cloth, the robot pushes through)
    cassets = []
    for n_c, cu_ in enumerate(J.get("curtains", [])):
        wl = walls[int(np.argmin([seg_dist(np.array(cu_["at"]), w_) for w_ in walls]))]
        a = np.array(wl["p0"], float)
        dd = np.subtract(wl["p1"], wl["p0"]) / np.linalg.norm(np.subtract(wl["p1"], wl["p0"]))
        t = float((np.array(cu_["at"]) - a) @ dd)
        v, fcs, uvc = curtain_mesh(cu_["width_m"], cu_["height_m"], cu_.get("folds", 6))
        nin = np.array(wl["inward"], float)
        base = a + dd * (t - cu_["width_m"] / 2) + nin * 0.08
        R3 = np.array([[dd[0], nin[0], 0], [dd[1], nin[1], 0], [0, 0, 1]])
        vw = v @ R3.T + [base[0], base[1], cu_.get("bottom_m", 0.02)]
        name = f"curtain{n_c}"
        sw.write_obj(out / "assets" / f"{name}.obj", vw, fcs, uvc)
        cassets.append(f'    <mesh name="{name}" file="assets/{name}.obj" inertia="shell"/>')
        geoms.append(f'      <geom name="{name}" type="mesh" mesh="{name}" material="curtain" contype="0" conaffinity="0" group="1"/>')
        rod_c = a + dd * t + nin * 0.08
        geoms.append(box(f"curtain{n_c}_rod", (rod_c[0], rod_c[1], cu_.get("bottom_m", 0.02) + cu_["height_m"] + 0.03),
                         (cu_["width_m"] / 2 + 0.1, 0.012, 0.012), rgba="0.35 0.2 0.15 1", yaw=yaw_of(dd), collide=False))
    assets += cassets

    # tube light: the measured ends on the nearest wall; emissive tube + spot lights along it
    for name, ends in M["lights"].items():
        if len(ends) != 2:
            continue
        p0, p1 = np.array(ends[0]["room_uw"]), np.array(ends[1]["room_uw"])
        z = (ends[0]["height_m"] + ends[1]["height_m"]) / 2
        wl = walls[int(np.argmin([seg_dist((p0 + p1) / 2, w_) for w_ in walls]))]
        a = np.array(wl["p0"], float)
        dd = np.subtract(wl["p1"], wl["p0"]) / np.linalg.norm(np.subtract(wl["p1"], wl["p0"]))
        nin = np.array(wl["inward"], float)
        t0, t1 = sorted([float((p0 - a) @ dd), float((p1 - a) @ dd)])
        L = t1 - t0
        c = a + dd * (t0 + t1) / 2
        geoms.append(box(f"{name}_holder", (c[0] + nin[0] * 0.03, c[1] + nin[1] * 0.03, z + 0.03), (L / 2 + 0.03, 0.03, 0.02),
                         rgba="0.92 0.92 0.9 1", yaw=yaw_of(dd), collide=False))
        geoms.append(box(f"{name}_tube", (c[0] + nin[0] * 0.05, c[1] + nin[1] * 0.05, z), (L / 2, 0.015, 0.015), material="tube_glow",
                         yaw=yaw_of(dd), collide=False))
        # MuJoCo 4.1's renderer draws spot and directional lights only (point lights have no effect), so a tube is three wide
        # spots into the room and down, plus spots turned back at the wall for the glow around the fitting. Every spot casts
        # shadows: a spot without shadows turns every surface outside its cone black, emissive ones included (checked)
        # Two spots into the room (not three): the renderer draws 8 lights in all, see MAX_LIGHTS
        dv = J.get("tube_diffuse", 0.45)
        for k, s in enumerate((-0.25, 0.25)):
            p = c + dd * s * L + nin * 0.10
            dr = nin * math.cos(math.radians(45))
            lights.append(f'      <light name="{name}{k}" type="spot" pos="{p[0]:.3f} {p[1]:.3f} {z - 0.02:.3f}" '
                          f'dir="{dr[0]:.3f} {dr[1]:.3f} {-math.sin(math.radians(45)):.3f}" cutoff="70" exponent="1" '
                          f'castshadow="true" diffuse="{dv * 1.5:.3f} {dv * 1.5:.3f} {dv * 1.56:.3f}" specular="0.1 0.1 0.1" '
                          f'attenuation="1 0.05 0.02"/>')
        # the wall around a bare tube is the brightest thing near it (the scan's photos): two spots 0.35 m out, aimed back at
        # the wall 0.7 m below the tube
        for k, s in enumerate((-0.25, 0.25)):
            p = c + dd * s * L + nin * 0.35
            dw = np.array([-nin[0] * 0.35, -nin[1] * 0.35, -0.65])
            dw /= np.linalg.norm(dw)
            lights.append(f'      <light name="{name}_down{k}" type="spot" pos="{p[0]:.3f} {p[1]:.3f} {z - 0.05:.3f}" '
                          f'dir="{dw[0]:.3f} {dw[1]:.3f} {dw[2]:.3f}" cutoff="70" exponent="1" castshadow="true" '
                          f'diffuse="{dv * 0.8:.3f} {dv * 0.8:.3f} {dv * 0.83:.3f}" specular="0 0 0" attenuation="1 0 0"/>')
        p = c + nin * 0.6
        lights.append(f'      <light name="{name}_wall" type="spot" pos="{p[0]:.3f} {p[1]:.3f} {z - 0.35:.3f}" '
                      f'dir="{-nin[0]:.3f} {-nin[1]:.3f} 0.55" cutoff="55" exponent="2" castshadow="true" '
                      f'diffuse="{dv * 0.6:.3f} {dv * 0.6:.3f} {dv * 0.62:.3f}" specular="0 0 0" attenuation="1 0 0"/>')
    # ceiling fan (judged: blades seen in photos, position not measured, see judged.json "fan"): rod, hub, three blades
    fan = J.get("fan")
    if fan:
        fx, fy = fan["centre_uw"]
        zh = H - fan.get("drop_m", 0.45)
        nc = ' contype="0" conaffinity="0" group="1"'
        geoms.append(f'      <geom name="fan_rod" type="cylinder" pos="{fx:.3f} {fy:.3f} {(H + zh) / 2:.3f}" size="0.012 {(H - zh) / 2:.3f}" '
                     f'material="metal"{nc}/>')
        geoms.append(f'      <geom name="fan_hub" type="cylinder" pos="{fx:.3f} {fy:.3f} {zh:.3f}" size="0.09 0.04" rgba="0.95 0.95 0.93 1"{nc}/>')
        bl = fan.get("blade_m", 0.5)
        for k in range(3):
            ang = math.radians(fan.get("yaw_deg", 0) + 120 * k)
            r_ = 0.09 + bl / 2
            geoms.append(box(f"fan_blade{k}", (fx + r_ * math.cos(ang), fy + r_ * math.sin(ang), zh - 0.01), (bl / 2, 0.06, 0.004),
                             rgba="0.93 0.92 0.88 1", yaw=ang, collide=False))
    lights.append(f'      <light name="fill" type="directional" dir="0 0 -1" castshadow="false" diffuse="{J.get("fill", 0.12)} '
                  f'{J.get("fill", 0.12)} {J.get("fill", 0.12)}" ambient="{J.get("ambient", 0.25)} {J.get("ambient", 0.25)} {J.get("ambient", 0.25)}" specular="0 0 0"/>')
    # exposure: MuJoCo has no camera exposure, so every light of the room (and the headlight, in room.xml's <visual>) is scaled by
    # one number, which leaves the ratios between places unchanged. 0.5 keeps the brightest floor (all lights on, seen from above
    # by the wall with the tube) under white: the film's top view at 0.5 has median grey 186, p90 209, nothing clipped; at 0.7,
    # 63 % of it is clipped white
    ex = float(J.get("exposure", 0.5))
    # MuJoCo 4.1 draws at most 8 lights, the headlight included (checked: with 9 room lights on, turning off the 9th changed no
    # pixel). The room has exactly 8 and the headlight is off (room.xml <visual>; sim/test_twin_drive.py also drops the robot
    # scene's own light in such a room)
    assert len(lights) <= MAX_LIGHTS, f"{len(lights)} lights: MuJoCo draws only {MAX_LIGHTS}; fewer tube spots or windows"
    lights = [re.sub(r'(diffuse|ambient)="([^"]+)"', lambda m_: m_.group(1) + '="' + " ".join(f"{float(x) * ex:.3f}" for x in m_.group(2).split()) + '"', ln)
              for ln in lights]

    # furniture: Objaverse models into judged boxes, back to the wall, yaw on the walls; collision = the model's voxels
    origin = np.array([min(us) - WALL_T - 0.1, min(ws) - WALL_T - 0.1])
    shape = (int(math.ceil((max(us) - min(us) + 2 * WALL_T + 0.2) / CELL)), int(math.ceil((max(ws) - min(ws) + 2 * WALL_T + 0.2) / CELL)),
             int(math.ceil(2.0 / CELL)))
    occ_all = np.zeros(shape, bool)
    ov = sw.Objaverse() if J["furniture"] else None                 # (its index files are fetched once; none needed for an empty room)
    rng = np.random.default_rng(seed)
    fronts = {"+u": (1, 0), "-u": (-1, 0), "+w": (0, 1), "-w": (0, -1)}
    for n, it in enumerate(J["furniture"]):
        fx, fw_ = fronts[it["front"]]
        width, depth, height = it["size_m"]
        size = [depth, width] if fx else [width, depth]             # along u, along w
        centre = snap(np.array(it["centre_hint"], float), size, it.get("against", []), walls)
        cands, tried = ov.candidates(it["categories"], rng)
        best = None
        for cnd in cands:
            try:
                parts = sw.load_model(cnd["glb"])
                lo, hi = sw.extents(parts)
                sz = hi - lo
                if min(sz) <= 0:
                    raise ValueError("flat model")
                want = [width, depth, height]
                score = sw.fit_score(np.array([max(sz[0], sz[1]), min(sz[0], sz[1]), sz[2]]), sorted(want[:2], reverse=True) + [height])
            except Exception as e:                                  # noted, skipped
                it.setdefault("errors", []).append(type(e).__name__)
                continue
            if best is None or score < best[0]:
                best = (score, cnd, parts)
        rec = {"name": it["name"], "categories": it["categories"], "centre": [round(float(x), 3) for x in centre],
               "size_uw_h": [round(size[0], 3), round(size[1], 3), height], "front": it["front"], "photos": it.get("photos", [])}
        if best is None:
            rec["model"] = None
            placed.append(rec)
            continue
        score, cnd, parts = best
        pl, scale = sw.place(parts, centre, 0.0, size, height, np.array([fx, fw_], float))
        rec["model"] = {k: cnd[k] for k in ("uid", "name", "licence", "author", "link", "faces")}
        rec["model"].update(fit=round(score, 3), scale=[round(s, 3) for s in scale])
        credits.append(f'"{cnd["name"]}" by {cnd["author"]} ({cnd["link"]}), {cnd["licence"]}, scaled and placed')
        folder = out / "assets" / f"obj{n}"
        folder.mkdir(exist_ok=True)
        occ = np.zeros(shape, bool)
        for k, p in enumerate(pl):
            mesh = f"obj{n}_p{k}"
            sw.write_obj(folder / f"p{k}.obj", p["v"], p["f"], p["uv"] if p["image"] is not None else None)
            assets.append(f'    <mesh name="{mesh}" file="assets/obj{n}/p{k}.obj" inertia="shell"/>')
            if p["image"] is not None:
                img = p["image"].convert("RGB")
                img.thumbnail((1024, 1024))
                img.save(folder / f"t{k}.png")
                assets.append(f'    <texture name="{mesh}_t" type="2d" file="assets/obj{n}/t{k}.png"/>'
                              f'<material name="{mesh}_m" texture="{mesh}_t" specular="0.1" shininess="0.1"/>')
                look = f'material="{mesh}_m"'
            else:
                look = 'rgba="{:.3f} {:.3f} {:.3f} 1"'.format(*p["rgba"][:3])
            geoms.append(f'      <geom name="{mesh}" type="mesh" mesh="{mesh}" {look} contype="0" conaffinity="0" group="1"/>')
            occ |= sw.voxels(p["v"], p["f"], [origin[0], origin[1]], shape, CELL)
        occ = ndimage.binary_closing(occ, iterations=1) | occ
        for k, (i, j, kk, ni, nj) in enumerate(rm.merge_boxes(occ)):
            geoms.append(f'      <geom name="obj{n}_box{k}" type="box" pos="{origin[0] + (i + ni / 2) * CELL:.4f} '
                         f'{origin[1] + (j + nj / 2) * CELL:.4f} {(kk + 0.5) * CELL:.4f}" size="{ni * CELL / 2:.4f} '
                         f'{nj * CELL / 2:.4f} {CELL / 2:.4f}" group="3" rgba="0.2 0.4 0.9 0.25"/>')
        rec["collision_voxels"] = int(occ.sum())
        occ_all |= occ
        placed.append(rec)

    # shadowscale 1: MuJoCo's default 0.6 gives a spot light's shadow map only 0.6 of its cone, and light in the rim of the
    # cone goes through walls (checked: a covered window still lit the floor by the wall). Spots stay <= 70 deg for it
    (out / "room.xml").write_text('<mujoco model="room-clean">\n  <visual><headlight active="0"/>'
                                  '<map shadowscale="1"/><quality shadowsize="4096"/></visual>\n  <asset>\n' + "\n".join(assets) + '\n  </asset>\n  <worldbody>\n'
                                  '    <body name="room">\n' + "\n".join(lights + geoms) + "\n    </body>\n  </worldbody>\n</mujoco>\n")

    # grid from above: floor = inside the polygon; occupied = furniture voxels + walls
    floor = np.zeros(shape[:2], bool)
    for a, b, c, d in M["rects"]:
        floor[int(round((a - origin[0]) / CELL)):int(round((b - origin[0]) / CELL)), int(round((c - origin[1]) / CELL)):int(round((d - origin[1]) / CELL))] = True
    occupied = occ_all.any(axis=2) | (ndimage.binary_dilation(floor, iterations=3) & ~floor)     # walls: a 15 cm band outside
    np.savez(out / "room-grid.npz", occupied=occupied, floor=floor, origin=origin, cell=CELL)
    img = np.full(floor.shape + (3,), 255, np.uint8)
    img[~floor] = [200, 200, 200]
    img[occupied] = [60, 100, 220]
    Image.fromarray(img.transpose(1, 0, 2)[::-1]).resize((floor.shape[0] * 6, floor.shape[1] * 6), Image.NEAREST).save(out / "room-top.png")
    (out / "credits.txt").write_text("3D models from Objaverse 1.0 (ODC-By 1.0); each model's own licence:\n" + "\n".join(credits)
                                     + "\nTextures, walls, doors, window, curtains and the tube light: made by tools/world/clean_room.py.\n")
    info = {"furniture": placed, "openings": [{k: v for k, v in it.items() if k != "measured"} for it in items],
            "lights": [ln.split('name="')[1].split('"')[0] for ln in lights], "exposure": ex, "ceiling_m": H,
            "free_cells": int((floor & ~occupied).sum()), "floor_cells": int(floor.sum())}
    (out / "clean.json").write_text(json.dumps(info, indent=1))
    (out / "room.json").write_text(json.dumps({"clean_of": M["scan"], "yaw_deg": M["yaw_deg"]}, indent=1))
    print(json.dumps({"furniture": [(p["name"], (p.get("model") or {}).get("name"), (p.get("model") or {}).get("fit")) for p in placed],
                      "lights": info["lights"], "free_cells": info["free_cells"], "floor_cells": info["floor_cells"]}, indent=1))


def snap(centre, size, against, walls):
    """Move the box (size along u, w) so its sides named in `against` ("+u", "-w", ...) touch the nearest wall that way."""
    c = centre.copy()
    for side in against:
        ax = 0 if side[1] == "u" else 1
        sgn = 1 if side[0] == "+" else -1
        best = None
        for wl in walls:
            nin = wl["inward"]
            if nin[ax] != -sgn:                                     # a wall facing back at this side
                continue
            x = wl["p0"][ax]
            other = sorted([wl["p0"][1 - ax], wl["p1"][1 - ax]])
            if not (other[0] - 0.05 <= c[1 - ax] <= other[1] + 0.05):
                continue
            gap = sgn * (x - c[ax])
            if gap > -0.3 and (best is None or gap < best[0]):
                best = (gap, x)
        if best is not None:
            c[ax] = best[1] - sgn * size[ax] / 2
    return c


# ------------------------------------------------------------------------------------------------------------------ light
def light(out, size=(480, 640), fovy=70.0, cam_z=0.30):
    """E30 claim 3 (amendment A3): where daylight and the tube light land, read from cameras at robot phone height.
    Only the named lights are on (no fill, no ambient, no headlight). A pixel belongs to a region by which geom it shows
    (segmentation) and where it is (depth, room axes). Brightness = mean grey. -> light.json, renders/light-regions.png"""
    import mujoco
    out = Path(out)
    M = json.loads((out / "measured.json").read_text())
    C = json.loads((out / "clean.json").read_text())
    walls, grid = M["walls"], np.load(out / "room-grid.npz")
    free = grid["floor"] & ~grid["occupied"]
    fij = np.argwhere(free)
    fxy = grid["origin"] + (fij + 0.5) * float(grid["cell"])

    def frame(wl):
        a = np.array(wl["p0"], float)
        d = np.subtract(wl["p1"], wl["p0"]) / np.linalg.norm(np.subtract(wl["p1"], wl["p0"]))
        return a, d, np.array(wl["inward"], float)

    win = next(o for o in C["openings"] if o["kind"] == "window")
    wa, wd, wn = frame(walls[win["wall"]])
    wt0, wt1 = win["t"]
    win_c = wa + wd * (wt0 + wt1) / 2
    ends = M["lights"]["tube"]
    tc_ = np.mean([e["room_uw"] for e in ends], axis=0)
    ti = int(np.argmin([seg_dist(tc_, w_) for w_ in walls]))
    ta, td, tn = frame(walls[ti])
    tt = sorted(float((np.array(e["room_uw"]) - ta) @ td) for e in ends)
    # the facing wall: inward opposite to the tube wall's, the largest overlap with the tube's length
    ax = 0 if tn[0] != 0 else 1                                       # the axis the tube wall faces along
    lo, hi = sorted(float((ta + td * t)[1 - ax]) for t in tt)
    best, oi = 0.0, None
    for i, w_ in enumerate(walls):
        if w_["inward"][ax] == -tn[ax]:
            a0, a1 = sorted((w_["p0"][1 - ax], w_["p1"][1 - ax]))
            ov = min(hi, a1) - max(lo, a0)
            if ov > best:
                best, oi = ov, i
    oa, od, on_ = frame(walls[oi])
    olo, ohi = max(lo, min(walls[oi]["p0"][1 - ax], walls[oi]["p1"][1 - ax])), min(hi, max(walls[oi]["p0"][1 - ax], walls[oi]["p1"][1 - ax]))
    # far corner: polygon corners far from the window first; the first whose 0.6 m floor disc is mostly free floor
    us = sorted({x for r in M["rects"] for x in r[:2]})
    ws = sorted({x for r in M["rects"] for x in r[2:]})
    corners = [(u, w) for u in (us[0], us[-1]) for w in (ws[0], ws[-1])
               if any(r[0] - 1e-6 <= u <= r[1] + 1e-6 and r[2] - 1e-6 <= w <= r[3] + 1e-6 for r in M["rects"])]
    corners.sort(key=lambda c: -np.hypot(c[0] - win_c[0], c[1] - win_c[1]))
    fl = grid["floor"]
    fl_xy = grid["origin"] + (np.argwhere(fl) + 0.5) * float(grid["cell"])
    corner = None
    for c in corners:
        disc_floor = (np.hypot(*(fl_xy - c).T) <= 0.6).sum()
        disc_free = (np.hypot(*(fxy - c).T) <= 0.6).sum()
        if disc_floor and disc_free / disc_floor >= 0.5:
            corner = np.array(c)
            break

    win_floor_c = win_c + wn * 0.5
    opp_c = np.eye(2)[1 - ax] * ((olo + ohi) / 2) + np.eye(2)[ax] * oa[ax]
    regions = {
        "window_floor": dict(lights=("sun", "sky"), floor=True, look=(*win_floor_c, 0.0),
                             test=lambda q: ((q[:, :2] - wa) @ wn >= 0) & ((q[:, :2] - wa) @ wn <= 1.0)
                             & ((q[:, :2] - wa) @ wd >= wt0) & ((q[:, :2] - wa) @ wd <= wt1)),
        "far_corner": dict(lights=("sun", "sky"), floor=True, look=(*corner, 0.0),
                           test=lambda q: np.hypot(q[:, 0] - corner[0], q[:, 1] - corner[1]) <= 0.6),
        "under_tube": dict(lights=("tube",), wall=ti, look=(*(ta + td * np.mean(tt)), 2.05),
                           test=lambda q: ((q[:, :2] - ta) @ td >= tt[0]) & ((q[:, :2] - ta) @ td <= tt[1]) & (q[:, 2] >= 1.6) & (q[:, 2] <= 2.5)),
        "opposite_wall": dict(lights=("tube",), wall=oi, look=(*opp_c, 2.05),
                              test=lambda q: (q[:, 1 - ax] >= olo) & (q[:, 1 - ax] <= ohi) & (q[:, 2] >= 1.6) & (q[:, 2] <= 2.5)),
    }

    def set_lights(model, names):
        model.vis.global_.fovy = fovy
        model.vis.headlight.active = 0
        model.vis.headlight.ambient[:] = 0
        for i in range(model.nlight):
            model.light_active[i] = int((model.light(i).name or "").startswith(names))

    def shoot(model, r, pos, tgt, rgb=True):
        """RGB (lights as set), world points per pixel (from depth) and geom names per pixel, camera at pos looking at tgt."""
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        v = tgt - pos
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = tgt
        cam.distance = float(np.linalg.norm(v))
        cam.azimuth = math.degrees(math.atan2(v[1], v[0]))
        cam.elevation = math.degrees(math.atan2(v[2], np.hypot(v[0], v[1])))
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = (1, 1, 1, 0, 1, 0)
        img = None
        if rgb:
            r.update_scene(data, cam, opt)
            img = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(data, cam, opt)
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(data, cam, opt)
        seg = r.render()[..., 0].copy()
        r.disable_segmentation_rendering()
        f = v / np.linalg.norm(v)
        right = np.cross(f, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, f)
        H_, W_ = size
        ty = math.tan(math.radians(fovy) / 2)
        jj, ii = np.meshgrid((2 * (np.arange(W_) + 0.5) / W_ - 1) * ty * W_ / H_, (1 - 2 * (np.arange(H_) + 0.5) / H_) * ty)
        pts = pos + depth[..., None] * (f + jj[..., None] * right + ii[..., None] * up)
        names = np.array([model.geom(g).name or "" for g in range(model.ngeom)] + [""])
        return img, pts.reshape(-1, 3), names[np.where(seg >= 0, seg, model.ngeom)].reshape(-1)

    def region_mask(reg, pts, gname):
        if reg.get("floor"):
            on = np.isin(gname, ("room_look", "room_floor"))
        else:
            on = np.char.startswith(gname.astype(str), f"room_box_wall{reg['wall']}_")
        return on & reg["test"](pts), on

    # the camera for each region: of the free floor cells (every 25 cm, 0.8-3.0 m from the region), the one that sees the
    # most region pixels (chosen on geometry only, before any light is read)
    sub = fij[(fij[:, 0] % 5 == 0) & (fij[:, 1] % 5 == 0)]
    cxy = grid["origin"] + (sub + 0.5) * float(grid["cell"])
    model = mujoco.MjModel.from_xml_path(str(out / "room.xml"))
    set_lights(model, ())
    rend = mujoco.Renderer(model, *size)
    for key, reg in regions.items():
        tgt = np.array(reg["look"], float)
        dist = np.hypot(*(cxy - tgt[:2]).T)
        best = (-1, None)
        for c in cxy[(dist >= 0.8) & (dist <= 3.0)]:
            pos = np.array([*c, cam_z])
            _, pts, gname = shoot(model, rend, pos, tgt, rgb=False)
            n_ = int(region_mask(reg, pts, gname)[0].sum())
            if n_ > best[0]:
                best = (n_, pos)
        reg["cam"] = best[1]
        reg["cam_candidates"] = int(((dist >= 0.8) & (dist <= 3.0)).sum())

    res, panels = {}, []
    for key, reg in regions.items():
        set_lights(model, reg["lights"])
        rgb, pts, gname = shoot(model, rend, reg["cam"], np.array(reg["look"], float))
        mask, on = region_mask(reg, pts, gname)
        grey = rgb.reshape(-1, 3) @ np.array([0.299, 0.587, 0.114])
        res[key] = {"mean_grey": round(float(grey[mask].mean()) if mask.any() else float("nan"), 2), "pixels": int(mask.sum()),
                    "camera": [round(float(x), 3) for x in reg["cam"]], "camera_candidates": reg["cam_candidates"],
                    "look_at": [round(float(x), 3) for x in reg["look"]], "lights_on": list(reg["lights"])}
        if reg.get("floor"):
            res[key]["floor_z_check_m"] = round(float(np.median(np.abs(pts[on, 2]))) if on.any() else float("nan"), 4)
        else:
            res[key]["wall_check_m"] = round(float(np.median(np.abs((pts[on, :2] - np.array(walls[reg["wall"]]["p0"])) @ np.array(walls[reg["wall"]]["inward"], float)))), 4)
        panels.append((key, rgb, mask.reshape(size)))
    rend.close()
    # the window covered by an opaque panel: daylight only, window floor read again from the same camera (a light leak check)
    wl = walls[win["wall"]]
    pc, _, _ = on_wall(wl, (wt0 + wt1) / 2, -WALL_T / 2)
    z0, z1 = win["z"]
    panel = box("cover_panel", (pc[0], pc[1], (z0 + z1) / 2), ((wt1 - wt0) / 2 + 0.03, WALL_T / 2 + 0.02, (z1 - z0) / 2 + 0.03),
                rgba="0.5 0.5 0.5 1", yaw=yaw_of(wd), collide=False)
    xml = (out / "room.xml").read_text().replace("    </body>\n  </worldbody>", panel + "\n    </body>\n  </worldbody>")
    tmp = out / "room-covered.xml"
    tmp.write_text(xml)
    try:
        model_c = mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink()
    reg = regions["window_floor"]
    set_lights(model_c, reg["lights"])
    rend = mujoco.Renderer(model_c, *size)
    rgb, pts, gname = shoot(model_c, rend, reg["cam"], np.array(reg["look"], float))
    rend.close()
    mask, _ = region_mask(reg, pts, gname)
    grey = rgb.reshape(-1, 3) @ np.array([0.299, 0.587, 0.114])
    res["window_floor_covered"] = {"mean_grey": round(float(grey[mask].mean()), 2), "pixels": int(mask.sum())}
    panels.append(("window_floor_covered", rgb, mask.reshape(size)))

    def ratio(a, b):
        return round(a / b, 2) if b > 0.5 else (float("inf") if a > 0.5 else float("nan"))
    r1 = ratio(res["window_floor"]["mean_grey"], res["far_corner"]["mean_grey"])
    r2 = ratio(res["under_tube"]["mean_grey"], res["opposite_wall"]["mean_grey"])
    r3 = round(res["window_floor_covered"]["mean_grey"] / max(res["window_floor"]["mean_grey"], 1e-6), 3)
    claim = {"daylight_window_over_far_corner": r1, "tube_wall_over_opposite_wall": r2, "covered_over_open_window": r3,
             "pass": bool(r1 >= 1.5 and r2 >= 1.5 and r3 <= 0.2), "far_corner_uw": [float(x) for x in corner],
             "tube_wall": ti, "opposite_wall": oi}
    info = {"regions": res, "claim3": claim, "fovy": fovy, "camera_height_m": cam_z, "size": list(size)}
    (out / "light.json").write_text(json.dumps(info, indent=1))
    # figure: each camera, region pixels tinted, mean grey written
    tiles = []
    for key, rgb, mk in panels:
        im = rgb.astype(float)
        im[mk] = im[mk] * 0.55 + np.array([255, 60, 60]) * 0.45
        t = Image.fromarray(im.astype(np.uint8))
        dr = ImageDraw.Draw(t)
        g = res[key]["mean_grey"]
        dr.rectangle((0, 0, 330, 22), fill=(0, 0, 0))
        dr.text((6, 5), f"{key}: mean grey {g} ({res[key]['pixels']} px)", fill=(255, 255, 255))
        tiles.append(t)
    W_, H_ = size[1], size[0]
    sheet = Image.new("RGB", (W_ * 3, H_ * 2), (0, 0, 0))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % 3) * W_, (k // 3) * H_))
    (out / "renders").mkdir(exist_ok=True)
    sheet.save(out / "renders" / "light-regions.png")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("measure", "build", "light"):
        raise SystemExit(__doc__)
    opt = {k: a[a.index(k) + 1] for k in ("--out", "--seed") if k in a}
    if a[0] == "measure":
        scan = Path(a[1])
        measure(scan, opt.get("--out", f"build/twin/{scan.name}-clean"))
    elif a[0] == "light":
        light(a[1])
    else:
        build(a[1], int(opt.get("--seed", 0)))
