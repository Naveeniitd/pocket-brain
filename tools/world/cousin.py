"""A "digital cousin" of one object from one scan photo (E28): an image-to-3D mesh, placed and sized in metres by the phone's
ARKit pose and LiDAR depth, compared with the LiDAR points and with the simplest stand-in (a box), then dropped and pushed in
MuJoCo. Written for an open laptop: two flat parts (base and lid) joined at a hinge.

    .venv/bin/python tools/world/cousin.py mask  <crop.json> <cutout.png> <out mask.png>
    .venv/bin/python tools/world/cousin.py lidar <scan folder> <frame, e.g. k262> <mask.png> <out.npz> [--min-conf 1|2]
    .venv/bin/python tools/world/cousin.py fit   <lidar.npz> <mesh.npz> <out folder>
    .venv/bin/python tools/world/cousin.py sim   <out folder>

mask:  the generator's cut-out (RGBA, upright crop of the photo; crop.json says how it was cut and turned) -> a mask of the full
       stored photo. lidar: depth pixels whose whole footprint lies inside the mask (confidence >= 1) -> world points; two planes
       (base, lid) -> hinge axis and hinge width. fit: the mesh's own two planes give a first placement, then a similarity fit
       (scale, rotation, shift); the box gets the same measure and the same optimiser with more freedom (three sizes).
       Measure: from the photo's camera, only surfaces that face it and are not hidden; median distance LiDAR -> model and
       model -> LiDAR (model points inside the same mask), symmetric = mean of the two medians. sim: the placed mesh as two convex
       parts (base, lid) with the spec mass, dropped 10 times and pushed 10 times.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan_frames as sf  # noqa: E402

# apple.com/macbook-pro/specs (16-inch): width, depth, height (closed), weight
SPEC_W, SPEC_D, SPEC_H, SPEC_KG = 0.3557, 0.2481, 0.0168, 2.14
SPACING = 0.002                     # model surface points about every 2 mm (metres, world scale)


# ----------------------------------------------------------------------------------------------------- mask of the full photo
def cutout_to_mask(crop, cutout, full_size, threshold=0.5):
    """crop: {"crop_box_xyxy": [x0, y0, x1, y1]} of the stored photo, turned 90 deg clockwise after cutting (upright view).
    cutout: RGBA image of the upright crop. Returns an L image (0/255) of the full stored photo."""
    x0, y0, x1, y1 = crop["crop_box_xyxy"]
    a = cutout.getchannel("A").transpose(Image.Transpose.ROTATE_90)       # undo the clockwise turn
    if a.size != (x1 - x0, y1 - y0):
        raise SystemExit(f"cut-out {a.size} does not match the crop box {(x1 - x0, y1 - y0)}")
    full = Image.new("L", full_size, 0)
    full.paste(a.point(lambda p: 255 if p > threshold * 255 else 0), (x0, y0))
    return full


# ------------------------------------------------------------------------------------------------------------- LiDAR points
def select_pixels(f, mask, min_conf=1, fill=0.9):
    """Depth pixels whose footprint in the photo is at least `fill` inside the mask (keeps edge pixels that mix object and
    background out), with valid depth and confidence >= min_conf."""
    d, conf = f["depth"], f.get("confidence")
    h, w = d.shape
    frac = np.asarray(mask.convert("L").resize((w, h), Image.BOX), np.float64) / 255
    sel = (frac >= fill) & np.isfinite(d) & (d > 0.1) & (d < 5.0)
    if conf is not None:
        sel &= conf >= min_conf
    return sel


def points_at(f, sel):
    """World points of the selected depth pixels (same equations as scan_frames.depth_points)."""
    d = f["depth"]
    k = f["width"] / d.shape[1]
    v, u = np.nonzero(sel)
    z = d[v, u].astype(np.float64)
    x = ((u + 0.5) * k - f["cx"]) / f["fx"] * z
    y = -((v + 0.5) * k - f["cy"]) / f["fy"] * z
    return (f["pose"] @ np.stack([x, y, -z, np.ones_like(z)], 1).T).T[:, :3]


# ------------------------------------------------------------------------------------------------------- two planes, a hinge
def fit_plane(p):
    c = p.mean(0)
    n = np.linalg.svd(p - c, full_matrices=False)[2][2]
    return n / np.linalg.norm(n), c


def ransac_plane(p, thr, rng, iters=3000, not_parallel_to=None, min_angle_deg=30.0):
    sub = p if len(p) <= 20000 else p[rng.choice(len(p), 20000, replace=False)]
    cos_max = np.cos(np.radians(min_angle_deg))
    best, best_count = None, -1
    for _ in range(iters):
        a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-12:
            continue
        n /= length
        if not_parallel_to is not None and abs(n @ not_parallel_to) > cos_max:
            continue
        count = int((np.abs((sub - a) @ n) < thr).sum())
        if count > best_count:
            best_count, best = count, (n, a)
    n, c = best
    inl = np.abs((p - c) @ n) < thr
    for _ in range(3):                                                    # least squares on the inliers
        n, c = fit_plane(p[inl])
        inl = np.abs((p - c) @ n) < thr
    return n, c, inl


def extent(x, q=0.02):
    """Edges of a spread of positions that is about uniform between two edges, robust to noise and stray points: the q and
    1-q quantiles lie q of the width inside the edges."""
    a, b = np.quantile(x, [q, 1 - q])
    w = (b - a) / (1 - 2 * q)
    return a - q * w, b + q * w


def laptop_frame(p, thr, up, seed=0):
    """Base and lid planes of an open laptop -> frame. up: rough up direction in p's coordinates. Normals: base towards up,
    lid towards the base (the screen side). Axes: a = hinge (n_base x n_lid), n_base, b = a x n_base (across the base)."""
    rng = np.random.default_rng(seed)
    n1, c1, in1 = ransac_plane(p, thr, rng)
    n2, c2, _ = ransac_plane(p[~in1], thr, rng, not_parallel_to=n1)
    in2 = np.abs((p - c2) @ n2) < thr
    if abs(n2 @ up) > abs(n1 @ up):
        n1, c1, in1, n2, c2, in2 = n2, c2, in2, n1, c1, in1
    nb, cb, inb, nl, cl, inl = n1, c1, in1, n2, c2, in2
    if nb @ up < 0:
        nb = -nb
    if (p[inb].mean(0) - p[inl & ~inb].mean(0)) @ nl < 0:
        nl = -nl
    a = np.cross(nb, nl)
    a /= np.linalg.norm(a)
    b = np.cross(a, nb)
    p0 = np.linalg.solve(np.array([nb, nl, a]), np.array([nb @ cb, nl @ cl, a @ p.mean(0)]))   # on the hinge line
    keep = inb | inl
    lo, hi = extent((p[keep] - p0) @ a)
    mid = p0 + a * (lo + hi) / 2
    lid_angle = float(np.degrees(np.arccos(np.clip(-(nb @ nl), -1, 1))))  # opening angle between base top and screen
    return {"a": a, "nb": nb, "nl": nl, "b": b, "R": np.stack([a, nb, b], 1), "cb": cb, "cl": cl, "p0": p0, "mid": mid,
            "inb": inb, "inl": inl, "keep": keep, "width": float(hi - lo), "open_deg": lid_angle,
            "base_up_deg": float(np.degrees(np.arccos(np.clip(nb @ up, -1, 1))))}


def footprint(p, n, F, flat=0.9, rise=0.02):
    """Width (along the hinge) and depth (across) of the underside the laptop stands on: surface points facing down (normal
    within ~25 deg of -n_base) and within `rise` x hinge width of the lowest point. The open lid never reaches the underside."""
    h = (p - p[np.argmin(p @ F["nb"])]) @ F["nb"]
    under = (n @ F["nb"] < -flat) & (h <= rise * F["width"])
    q = (p[under] - F["p0"]) @ F["R"]
    wa, wb = extent(q[:, 0])
    da, db = extent(q[:, 2])
    return wb - wa, db - da, int(under.sum())


# --------------------------------------------------------------------------------------------------------- surface points
def sample_mesh(v, faces, n, seed=0):
    rng = np.random.default_rng(seed)
    tri = v[faces]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cr, axis=1)
    good = area > 0
    tri, cr, area = tri[good], cr[good], area[good]
    idx = rng.choice(len(tri), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    pts = tri[idx, 0] * (1 - s)[:, None] + tri[idx, 1] * (s * (1 - r2))[:, None] + tri[idx, 2] * (s * r2)[:, None]
    return pts, cr[idx] / area[idx][:, None], float(area.sum() / 2)


def box_surface(centre, R, size, spacing=SPACING):
    """Points on the six faces of a box (grid, `spacing` apart) and their outward normals. R columns = box axes."""
    pts, nrm = [], []
    h = np.asarray(size) / 2
    for ax in range(3):
        o1, o2 = [i for i in range(3) if i != ax]
        g1 = np.linspace(-h[o1], h[o1], max(2, int(np.ceil(2 * h[o1] / spacing)) + 1))
        g2 = np.linspace(-h[o2], h[o2], max(2, int(np.ceil(2 * h[o2] / spacing)) + 1))
        G1, G2 = np.meshgrid(g1, g2)
        for sign in (-1, 1):
            q = np.zeros((G1.size, 3))
            q[:, o1], q[:, o2], q[:, ax] = G1.ravel(), G2.ravel(), sign * h[ax]
            nn = np.zeros(3)
            nn[ax] = sign
            pts.append(q)
            nrm.append(np.repeat(nn[None], len(q), 0))
    pts, nrm = np.concatenate(pts), np.concatenate(nrm)
    return pts @ R.T + centre, nrm @ R.T


# ------------------------------------------------------------------------------------------------------ the shared measure
def seen_from(f, pts, nrm, sel, grid=2, tol=0.01):
    """Indices of the model points the photo's camera sees: facing it, and within `tol` of the nearest model point along the
    same ray (a z-buffer of points on a grid `grid` times finer than the depth image); and which of them land on selected
    depth pixels."""
    cam = f["pose"][:3, 3]
    front = np.nonzero(np.einsum("ij,ij->i", nrm, cam - pts) > 0)[0]
    u, v, z = sf.project(f, pts[front])
    h, w = f["depth"].shape
    W, H = w * grid, h * grid
    U, V = np.floor((u + 0.5) * grid).astype(np.int64), np.floor((v + 0.5) * grid).astype(np.int64)
    ok = (z > 0.05) & (U >= 0) & (U < W) & (V >= 0) & (V < H)
    cell = np.where(ok, V * W + U, 0)
    zmin = np.full(W * H, np.inf)
    np.minimum.at(zmin, cell[ok], z[ok])
    vis = ok & (z <= zmin[cell] + tol)
    iu = np.clip(np.round(u[vis]).astype(np.int64), 0, w - 1)
    iv = np.clip(np.round(v[vis]).astype(np.int64), 0, h - 1)
    return front[vis], sel[iv, iu]


def chamfer(f, sel, lidar, pts, nrm, lidar_tree=None):
    idx, inside = seen_from(f, pts, nrm, sel)
    seen = pts[idx]
    if len(seen) < 50 or inside.sum() < 50:
        return {"sym_median_cm": 1e3}
    d1 = cKDTree(seen).query(lidar)[0]
    d2 = (lidar_tree or cKDTree(lidar)).query(seen[inside])[0]
    return {"sym_median_cm": 100 * (np.median(d1) + np.median(d2)) / 2, "lidar_to_model_median_cm": 100 * np.median(d1),
            "model_to_lidar_median_cm": 100 * np.median(d2), "lidar_to_model_mean_cm": 100 * d1.mean(),
            "model_to_lidar_mean_cm": 100 * d2.mean(), "model_points_seen": int(len(seen)),
            "model_points_in_mask": int(inside.sum())}


def umeyama(src, dst):
    """Similarity (s, R, t) with dst ~ s R src + t, least squares."""
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / ((xs ** 2).sum() / len(src))
    return s, R, md - s * R @ ms


def fit_mesh(f, sel, lidar, X, N, s, R, t, iters=40, trim=0.8, maxfev=1500):
    """ICP with scale from the first placement (trimmed: closest 80 % of pairs), then Nelder-Mead on the shared measure."""
    tree = cKDTree(lidar)
    for _ in range(iters):
        W, Wn = s * X @ R.T + t, N @ R.T
        idx, _ = seen_from(f, W, Wn, sel)
        if len(idx) < 50:
            break
        d, j = cKDTree(W[idx]).query(lidar)
        k = idx[j]
        good = d <= np.quantile(d, trim)
        s2, R2, t2 = umeyama(X[k[good]], lidar[good])
        if abs(s2 / s - 1) < 1e-5 and np.allclose(R2, R, atol=1e-6) and np.allclose(t2, t, atol=1e-6):
            s, R, t = s2, R2, t2
            break
        s, R, t = s2, R2, t2

    def cost(x):
        Rx = Rotation.from_rotvec(x[:3]).as_matrix() @ R
        return chamfer(f, sel, lidar, np.exp(x[6]) * s * X @ Rx.T + t + x[3:6], N @ Rx.T, tree)["sym_median_cm"]

    x0 = np.zeros(7)
    simplex = np.vstack([x0] + [x0 + np.eye(7)[i] * st for i, st in enumerate([0.035] * 3 + [0.01] * 3 + [0.02])])
    res = minimize(cost, x0, method="Nelder-Mead", options={"initial_simplex": simplex, "maxfev": maxfev, "xatol": 1e-4,
                                                            "fatol": 1e-3})
    x = res.x
    R = Rotation.from_rotvec(x[:3]).as_matrix() @ R
    return float(np.exp(x[6]) * s), R, t + x[3:6], int(res.nfev)


def fit_box(f, sel, lidar, L, maxfev=1500):
    """Best box: start from the tight box of the points in the laptop's own frame, then Nelder-Mead on the shared measure
    (centre, rotation, three sizes)."""
    tree = cKDTree(lidar)
    q = (lidar - L["mid"]) @ L["R"]
    lo, hi = q.min(0), q.max(0)
    c0, R0, size0 = L["mid"] + L["R"] @ ((lo + hi) / 2), L["R"], hi - lo

    def unpack(x):
        return c0 + x[:3], Rotation.from_rotvec(x[3:6]).as_matrix() @ R0, size0 * np.exp(x[6:9])

    def cost(x):
        c, Rb, size = unpack(x)
        p, n = box_surface(c, Rb, size)
        return chamfer(f, sel, lidar, p, n, tree)["sym_median_cm"]

    x0 = np.zeros(9)
    simplex = np.vstack([x0] + [x0 + np.eye(9)[i] * st for i, st in enumerate([0.01] * 3 + [0.035] * 3 + [0.05] * 3)])
    res = minimize(cost, x0, method="Nelder-Mead", options={"initial_simplex": simplex, "maxfev": maxfev, "xatol": 1e-4,
                                                            "fatol": 1e-3})
    c, Rb, size = unpack(res.x)
    return c, Rb, size, int(res.nfev)


# ------------------------------------------------------------------------------------------------------------- MuJoCo check
def to_mujoco(v):
    """ARKit (x right, y up, z towards the viewer) -> MuJoCo (z up); same as room_to_mujoco.to_mujoco."""
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)


def convex_parts(v, faces, nb, base_height=0.03, lid_from=0.02, n=20000):
    """Split the placed mesh (surface samples) into base and lid by height above its lowest point along the base normal; each
    part becomes its convex hull (MuJoCo collides with hulls). The parts overlap near the hinge, so there is no gap."""
    p, _, _ = sample_mesh(v, faces, n, seed=5)
    h = (p - p[np.argmin(p @ nb)]) @ nb
    return [p[h <= base_height], p[h >= lid_from]]


def mujoco_xml(parts, mass, pusher=False):
    vols = [ConvexHull(p).volume for p in parts]
    density = mass / sum(vols)
    centre = np.concatenate(parts).mean(0)
    meshes = "".join(f'<mesh name="part{i}" vertex="{" ".join(f"{x:.5f}" for x in (p[ConvexHull(p).vertices] - centre).ravel())}"/>'
                     for i, p in enumerate(parts))
    geoms = "".join(f'<geom type="mesh" mesh="part{i}" density="{density:.3f}" rgba="0.3 0.3 0.33 1"/>' for i in range(len(parts)))
    push = ('<body name="pusher" mocap="true" pos="0 0 -1"><geom type="box" size="0.03 0.03 0.03" rgba="0.9 0.4 0.2 1"/>'
            '</body>') if pusher else ""
    return (f'<mujoco model="cousin"><option timestep="0.002"/><asset>{meshes}</asset><worldbody>'
            f'<geom type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/><body name="laptop" pos="0 0 0.5"><freejoint/>{geoms}'
            f'</body>{push}</worldbody></mujoco>'), centre, vols


def sim_checks(parts, mass=SPEC_KG):
    """10 drops (2-10 cm, turned 36 deg each) and 10 pushes (a 6 cm block from 10 directions at 0.2 m/s)."""
    import mujoco
    xml, centre, vols = mujoco_xml(parts, mass, pusher=True)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    hull = np.concatenate([p[ConvexHull(p).vertices] for p in parts]) - centre
    lowest0 = hull[:, 2].min()
    body = m.body("laptop").id

    def lowest_now():
        R = d.xmat[body].reshape(3, 3)
        return float((hull @ R.T + d.xpos[body])[:, 2].min())

    def start(height, yaw):
        mujoco.mj_resetData(m, d)
        d.qpos[:3] = [0, 0, height - lowest0]
        d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.mocap_pos[0] = [0, 0, -1]
        mujoco.mj_forward(m, d)

    drops = []
    for i in range(10):
        h, yaw = 0.02 + 0.08 * i / 9, np.radians(36 * i)
        start(h, yaw)
        low_min = 1.0
        while d.time < 3.0:
            mujoco.mj_step(m, d)
            low_min = min(low_min, lowest_now())
        speed = float(np.linalg.norm(d.qvel[:3]))
        up = d.xmat[body].reshape(3, 3)[:, 2]
        drops.append({"height_m": round(h, 3), "lowest_end_m": round(lowest_now(), 4), "lowest_during_m": round(low_min, 4),
                      "speed_end_mps": round(speed, 4), "tilt_end_deg": round(float(np.degrees(np.arccos(up[2]))), 1),
                      "pass": bool(lowest_now() > -0.005 and speed < 0.01)})
    pushes = []
    for i in range(10):
        th = np.radians(36 * i)
        start(0.005, 0.0)
        while d.time < 1.5:                                                # settle first
            mujoco.mj_step(m, d)
        p0 = d.xpos[body].copy()
        direction = np.array([np.cos(th), np.sin(th), 0.0])
        t0 = d.time
        while d.time < t0 + 3.0:
            d.mocap_pos[0] = p0 * [1, 1, 0] + [0, 0, 0.035] + direction * (0.35 - 0.2 * (d.time - t0))
            mujoco.mj_step(m, d)
        moved = float(np.linalg.norm((d.xpos[body] - p0)[:2]))
        pushes.append({"from_deg": 36 * i, "moved_m": round(moved, 3), "pass": bool(moved >= 0.02)})
    return {"mass_kg": mass, "hull_volumes_l": [round(1000 * x, 3) for x in vols], "drops": drops, "pushes": pushes,
            "drops_pass": sum(x["pass"] for x in drops), "pushes_pass": sum(x["pass"] for x in pushes)}, xml


# ---------------------------------------------------------------------------------------------------------------- commands
def cmd_mask(crop_json, cutout_png, out_png):
    crop = json.loads(Path(crop_json).read_text())
    full_size = Image.open(crop["source"]).size
    mask = cutout_to_mask(crop, Image.open(cutout_png), full_size)
    mask.save(out_png)
    print(json.dumps({"mask": out_png, "pixels_in_mask": int((np.asarray(mask) > 0).sum())}))


def cmd_lidar(scan, name, mask_png, out_npz, min_conf=1):
    f = next(x for x in sf.frames(scan) if x["name"] == name)
    sel = select_pixels(f, Image.open(mask_png), min_conf=min_conf)
    p = points_at(f, sel)
    L = laptop_frame(p, thr=0.01, up=np.array([0.0, 1.0, 0.0]))
    base_q = (p[L["inb"]] - L["p0"]) @ L["R"]
    out = {"frame": name, "pixels": int(sel.sum()), "min_confidence": min_conf, "points": int(len(p)),
           "kept_on_planes": int(L["keep"].sum()), "base_points": int(L["inb"].sum()), "lid_points": int(L["inl"].sum()),
           "hinge_width_cm": round(100 * L["width"], 2), "spec_width_cm": 100 * SPEC_W,
           "width_error_cm": round(100 * (L["width"] - SPEC_W), 2), "base_extent_across_cm": round(100 * np.ptp(base_q[:, 2]), 2),
           "open_angle_deg": round(L["open_deg"], 1), "base_tilt_from_level_deg": round(L["base_up_deg"], 1)}
    np.savez(out_npz, points=p[L["keep"]], all_points=p, sel=sel, scan=str(scan), name=name,
             **{k: L[k] for k in ("a", "nb", "nl", "b", "R", "p0", "mid")}, width=L["width"])
    Path(out_npz).with_suffix(".json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_fit(lidar_npz, mesh_npz, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Ld = np.load(lidar_npz)
    f = next(x for x in sf.frames(str(Ld["scan"])) if x["name"] == str(Ld["name"]))
    sel, lidar = Ld["sel"], Ld["points"]
    L = {k: Ld[k] for k in ("a", "nb", "nl", "b", "R", "p0", "mid")}
    L["width"] = float(Ld["width"])
    Md = np.load(mesh_npz)
    v, faces = Md["vertices"].astype(np.float64), Md["faces"].astype(np.int64)
    up = np.asarray(Md["up"], float) if "up" in Md else np.array([0.0, 1.0, 0.0])   # GLB meshes are y-up
    diag = float(np.linalg.norm(np.ptp(v, axis=0)))
    probe, probe_n, area = sample_mesh(v, faces, 60000, seed=1)
    M = laptop_frame(probe, thr=0.004 * diag, up=up, seed=1)

    # claim 2: width : depth of the underside footprint (mesh units; scale does not matter)
    base_w, base_d, n_under = footprint(probe, probe_n, M)
    ratio = base_w / base_d
    claim2 = {"base_width_mesh": round(base_w, 4), "base_depth_mesh": round(base_d, 4), "ratio": round(ratio, 4),
              "underside_points": n_under, "spec_ratio": round(SPEC_W / SPEC_D, 4), "error_pct": round(100 * (ratio / (SPEC_W / SPEC_D) - 1), 2),
              "pass": bool(abs(ratio / (SPEC_W / SPEC_D) - 1) <= 0.05), "mesh_open_deg": round(M["open_deg"], 1),
              "mesh_base_vs_up_deg": round(M["base_up_deg"], 1)}

    # first placement from the two frames, then the fit
    R0 = L["R"] @ M["R"].T
    s0 = L["width"] / M["width"]
    t0 = L["mid"] - s0 * R0 @ M["mid"]
    n = int(min(300000, max(20000, s0 ** 2 * area / SPACING ** 2)))
    X, N, _ = sample_mesh(v, faces, n, seed=2)
    first = chamfer(f, sel, lidar, s0 * X @ R0.T + t0, N @ R0.T)
    s, R, t, nfev_mesh = fit_mesh(f, sel, lidar, X, N, s0, R0, t0)
    mesh_score = chamfer(f, sel, lidar, s * X @ R.T + t, N @ R.T)
    bc, bR, bsize, nfev_box = fit_box(f, sel, lidar, L)
    bp, bn = box_surface(bc, bR, bsize)
    box_score = chamfer(f, sel, lidar, bp, bn)
    placed = s * v @ R.T + t
    claim4 = {"mesh": {k: (round(x, 3) if isinstance(x, float) else x) for k, x in mesh_score.items()},
              "box": {k: (round(x, 3) if isinstance(x, float) else x) for k, x in box_score.items()},
              "mesh_first_placement_sym_median_cm": round(first["sym_median_cm"], 3),
              "pass": bool(mesh_score["sym_median_cm"] < box_score["sym_median_cm"]),
              "mesh_scale": round(s, 5), "mesh_width_placed_cm": round(100 * s * M["width"], 2),
              "box_size_cm": [round(100 * x, 2) for x in bsize], "evaluations": {"mesh": nfev_mesh, "box": nfev_box},
              "model_points": n}
    np.savez(out_dir / "placed.npz", vertices=placed, faces=faces, nb=R @ M["nb"], box_centre=bc, box_R=bR, box_size=bsize)
    with open(out_dir / "placed.obj", "w") as fh:
        fh.writelines(f"v {a:.5f} {b:.5f} {c:.5f}\n" for a, b, c in to_mujoco(placed))
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces)
    overlay(f, sel, lidar, s * X @ R.T + t, N @ R.T, bp, bn, out_dir / "fit-overlay.png")
    out = {"claim2_proportions": claim2, "claim4_shape_vs_box": claim4}
    (out_dir / "fit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def overlay(f, sel, lidar, mp, mn, bp, bn, path):
    """Photo of the depth-image area around the object with LiDAR points (white), the fitted mesh (cyan) and box (orange)
    as seen from the photo's camera, turned upright."""
    img = Image.open(f["colour"]).convert("RGB")
    h, w = f["depth"].shape
    k = f["width"] / w
    vv, uu = np.nonzero(sel)
    pad = 12
    u0, u1, v0, v1 = max(uu.min() - pad, 0), min(uu.max() + pad, w - 1), max(vv.min() - pad, 0), min(vv.max() + pad, h - 1)
    crop = img.crop((int(u0 * k), int(v0 * k), int((u1 + 1) * k), int((v1 + 1) * k)))
    scale = 900 / crop.width
    crop = crop.resize((900, int(crop.height * scale)))
    arr = np.asarray(crop).copy()

    def draw(pts, colour, every=1):
        u, v, _ = sf.project(f, pts[::every])
        x = ((u + 0.5) * k - u0 * k) * scale
        y = ((v + 0.5) * k - v0 * k) * scale
        ok = (x >= 0) & (y >= 0) & (x < arr.shape[1] - 1) & (y < arr.shape[0] - 1)
        arr[y[ok].astype(int), x[ok].astype(int)] = colour

    ms, bs = mp[seen_from(f, mp, mn, sel)[0]], bp[seen_from(f, bp, bn, sel)[0]]
    panels = []
    for pts, colour in ((ms, (0, 230, 255)), (bs, (255, 140, 0))):
        arr = np.asarray(crop).copy()
        draw(pts, colour, every=max(1, len(pts) // 40000))
        draw(lidar, (255, 255, 255))
        panels.append(Image.fromarray(arr).transpose(Image.Transpose.ROTATE_270))
    out = Image.new("RGB", (panels[0].width * 2 + 10, panels[0].height), (255, 255, 255))
    out.paste(panels[0], (0, 0))
    out.paste(panels[1], (panels[0].width + 10, 0))
    out.save(path)


def cmd_sim(out_dir):
    out_dir = Path(out_dir)
    P = np.load(out_dir / "placed.npz")
    v = to_mujoco(P["vertices"])
    nb = to_mujoco(P["nb"][None])[0]
    # stand the laptop on its base: turn the base normal onto +z
    R = Rotation.align_vectors([[0, 0, 1]], [nb])[0].as_matrix()
    v = v @ R.T
    parts = convex_parts(v, P["faces"], np.array([0.0, 0.0, 1.0]))
    res, xml = sim_checks(parts)
    (out_dir / "cousin.xml").write_text(xml)
    res["claim5_pass"] = bool(res["drops_pass"] == 10 and res["pushes_pass"] == 10)
    (out_dir / "sim.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("mass_kg", "hull_volumes_l", "drops_pass", "pushes_pass", "claim5_pass")}))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    kw = {}
    if "--min-conf" in args:                             # lidar: confidence class to keep (1 = medium and high, 2 = high)
        i = args.index("--min-conf")
        kw["min_conf"] = int(args[i + 1])
        del args[i:i + 2]
    {"mask": cmd_mask, "lidar": cmd_lidar, "fit": cmd_fit, "sim": cmd_sim}[cmd](*args, **kw)
