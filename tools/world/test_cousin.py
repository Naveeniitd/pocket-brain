"""Check of tools/world/cousin.py on a synthetic open laptop (two boxes, known size and opening) seen by a known camera:
the hinge width comes back from noisy "LiDAR" points, a copy of the laptop in another frame and scale (as a generator would give
it) is placed back at the right scale and fits closer than the best box, the base proportions are read off the copy, the
cut-out -> full-photo mask round trip is exact, and the placed laptop rests and can be pushed in MuJoCo. Fails with a non-zero
exit."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cousin as cz  # noqa: E402

W_, D_, H_, LID_D, LID_T, OPEN = 0.3557, 0.2481, 0.0168, 0.235, 0.006, 110.0


def box_mesh(centre, R, size):
    s = np.asarray(size) / 2
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                      [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    v = c @ R.T + centre
    # outward winding check
    tri = v[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert np.all(np.einsum("ij,ij->i", n, tri.mean(1) - centre) > 0), "box faces must wind outwards"
    return v, faces


def laptop_mesh():
    """Laptop in its own frame: y up, x along the hinge, base from z = 0 (hinge) to z = +D (front edge)."""
    vb, fb = box_mesh(np.array([0, H_ / 2, D_ / 2]), np.eye(3), [W_, H_, D_])
    tilt = np.radians(OPEN - 90)                                   # lid leans back from upright
    Rl = Rotation.from_euler("x", -tilt).as_matrix()
    lid_centre = np.array([0, H_, 0]) + Rl @ np.array([0, LID_D / 2, -LID_T / 2])
    vl, fl = box_mesh(lid_centre, Rl, [W_, LID_D, LID_T])
    return np.vstack([vb, vl]), np.vstack([fb, fl + 8])


def camera_frame(eye, look):
    f = np.asarray(look, float) - eye
    f /= np.linalg.norm(f)
    right = np.cross(f, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, up, -f, eye
    return {"pose": T, "depth": np.zeros((192, 256), np.float32), "width": 4032, "height": 3024,
            "fx": 2821.0, "fy": 2821.0, "cx": 2016.0, "cy": 1512.0}


def main():
    fails = []
    rng = np.random.default_rng(3)
    # the real laptop: on a bed 0.5 m up, turned 30 deg, seen from 1.2 m in front and 0.6 m above
    v_local, faces = laptop_mesh()
    Rw = Rotation.from_euler("y", 30, degrees=True).as_matrix()
    tw = np.array([0.2, 0.5, -1.0])
    v_world = v_local @ Rw.T + tw
    eye = tw + Rw @ np.array([0.0, 0.6, 1.2])
    f = camera_frame(eye, tw + Rw @ np.array([0.0, 0.08, 0.1]))
    dense, dn, _ = cz.sample_mesh(v_world, faces, 400000, seed=4)
    idx, _ = cz.seen_from(f, dense, dn, np.ones((192, 256), bool))
    seen = dense[idx]
    u, v, _ = cz.sf.project(f, seen)
    sel = np.zeros((192, 256), bool)
    sel[np.clip(np.round(v).astype(int), 0, 191), np.clip(np.round(u).astype(int), 0, 255)] = True
    pick = seen[rng.choice(len(seen), 4000, replace=False)]
    ray = pick - f["pose"][:3, 3]
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    lidar = pick + ray * rng.normal(0, 0.003, (4000, 1)) + rng.normal(0, 0.001, (4000, 3))   # depth noise along the ray

    L = cz.laptop_frame(lidar, thr=0.01, up=np.array([0.0, 1.0, 0.0]))
    width_err = abs(L["width"] - W_)
    print(f"hinge width {100 * L['width']:.2f} cm (true {100 * W_:.2f}), opening {L['open_deg']:.1f} deg (true {OPEN})")
    if width_err > 0.01:
        fails.append(f"hinge width off by {100 * width_err:.2f} cm")
    if abs(L["open_deg"] - OPEN) > 3:
        fails.append(f"opening {L['open_deg']:.1f} deg")

    # the "generated" copy: same shape, 2.5 x larger, turned and shifted (generator frame, y up)
    Rg = Rotation.from_euler("y", -70, degrees=True).as_matrix()
    v_gen = 2.5 * v_local @ Rg.T + np.array([0.01, -0.3, 0.02])
    probe, probe_n, area = cz.sample_mesh(v_gen, faces, 60000, seed=1)
    diag = float(np.linalg.norm(np.ptp(v_gen, axis=0)))
    M = cz.laptop_frame(probe, thr=0.004 * diag, up=np.array([0.0, 1.0, 0.0]), seed=1)
    bw, bd, _ = cz.footprint(probe, probe_n, M)
    ratio = bw / bd
    print(f"base width:depth on the copy {ratio:.3f} (true {W_ / D_:.3f})")
    if abs(ratio / (W_ / D_) - 1) > 0.02:
        fails.append(f"proportions {ratio:.3f}")

    R0 = L["R"] @ M["R"].T
    s0 = L["width"] / M["width"]
    t0 = L["mid"] - s0 * R0 @ M["mid"]
    X, N, _ = cz.sample_mesh(v_gen, faces, int(s0 ** 2 * area / cz.SPACING ** 2), seed=2)
    truth = cz.chamfer(f, sel, lidar, 0.4 * (X - np.array([0.01, -0.3, 0.02])) @ Rg @ Rw.T + tw, N @ Rg @ Rw.T)
    s, R, t, _ = cz.fit_mesh(f, sel, lidar, X, N, s0, R0, t0, maxfev=150)
    mesh = cz.chamfer(f, sel, lidar, s * X @ R.T + t, N @ R.T)
    print(f"first placement scale {s0:.4f}; measure at the true placement {truth['sym_median_cm']:.3f} cm")
    bc, bR, bsize, _ = cz.fit_box(f, sel, lidar, L, maxfev=150)
    bp, bn = cz.box_surface(bc, bR, bsize)
    box = cz.chamfer(f, sel, lidar, bp, bn)
    print(f"scale {s:.4f} (true 0.4), mesh {mesh['sym_median_cm']:.3f} cm, box {box['sym_median_cm']:.3f} cm")
    if abs(s / 0.4 - 1) > 0.02:
        fails.append(f"scale {s:.4f}")
    if mesh["sym_median_cm"] > 0.4:
        fails.append(f"true shape fits at {mesh['sym_median_cm']:.3f} cm")
    if not box["sym_median_cm"] > mesh["sym_median_cm"] + 0.3:
        fails.append("a box fits as well as the true shape: the measure cannot tell shapes apart")

    # cut-out <-> full-photo mask round trip
    full = Image.new("L", (4032, 3024), 0)
    full.paste(255, (1700, 1900, 2100, 2600))
    box_xy = (1450, 1700, 2400, 2950)
    up_crop = full.crop(box_xy).transpose(Image.Transpose.ROTATE_270)
    rgba = Image.merge("RGBA", [up_crop] * 3 + [up_crop])
    back = cz.cutout_to_mask({"crop_box_xyxy": box_xy}, rgba, full.size)
    if not np.array_equal(np.asarray(back), np.asarray(full)):
        fails.append("mask round trip differs")

    # MuJoCo: the true laptop at its true size and spec mass rests and can be pushed
    vm = cz.to_mujoco(v_local)
    res, _ = cz.sim_checks(cz.convex_parts(vm, faces, np.array([0.0, 0.0, 1.0])))
    print(f"sim: drops {res['drops_pass']}/10, pushes {res['pushes_pass']}/10")
    if res["drops_pass"] != 10 or res["pushes_pass"] != 10:
        fails.append(f"sim {res['drops_pass']}/10 drops, {res['pushes_pass']}/10 pushes")

    if fails:
        print("FAIL:", "; ".join(fails))
        sys.exit(1)
    print("ok")


if __name__ == "__main__":
    main()
