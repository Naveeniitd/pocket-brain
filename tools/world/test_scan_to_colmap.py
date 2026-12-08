"""Checks of tools/world/scan_to_colmap.py on SYNTHETIC cameras (no scan needed; runs in tools/check.sh). Fails (exit 1) when:
  - a point seen by a random ARKit camera lands more than 0.01 px away from where the COLMAP model (room frame, OpenCV camera,
    world-to-camera quaternion and translation) puts it;
  - the quaternion does not give back the rotation (1e-9), or its w is negative (COLMAP's convention);
  - the room frame is not z up with the floor at 0 (a point on the ARKit floor plane must get z = 0, ARKit up must be room +z).
    .venv/bin/python tools/world/test_scan_to_colmap.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import scan_to_colmap as sc

fails = []


def check(ok, what):
    print(("pass  " if ok else "FAIL  ") + what)
    if not ok:
        fails.append(what)


def random_rotation(rng):
    q = rng.normal(size=4)
    return sc.rotation(q / np.linalg.norm(q))


rng = np.random.default_rng(7)
floor_y = -1.234
fx, fy, cx, cy = 2882.6, 2882.6, 2003.6, 1511.2                     # an iPhone 16 Pro still (E21 bench numbers)
worst, worst_q = 0.0, 0.0
for _ in range(200):
    pose = np.eye(4)
    pose[:3, :3] = random_rotation(rng)
    pose[:3, 3] = rng.uniform(-3, 3, 3)
    cam_pt = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), -rng.uniform(0.5, 4)])   # in front: ARKit camera looks along -z
    world = pose @ np.r_[cam_pt, 1]
    u_ark = cam_pt[0] / -cam_pt[2] * fx + cx                         # the projection the rest of the project uses
    v_ark = -cam_pt[1] / -cam_pt[2] * fy + cy
    q, t = sc.colmap_pose(pose, floor_y)
    R = sc.rotation(q)
    worst_q = max(worst_q, np.abs(R - sc.rotation(sc.quaternion(R))).max())
    room = sc.ark_to_room_matrix(floor_y) @ world
    X = R @ room[:3] + t
    u, v = fx * X[0] / X[2] + cx, fy * X[1] / X[2] + cy
    worst = max(worst, abs(u - u_ark), abs(v - v_ark))
    if q[0] < 0 or X[2] <= 0:
        worst = np.inf
print(f"      200 random cameras: worst pixel difference {worst:.2e}, worst quaternion round trip {worst_q:.1e}")
check(worst < 0.01, "COLMAP model projects every point where the ARKit camera sees it (< 0.01 px), in front of the camera")
check(worst_q < 1e-9, "quaternion gives back the rotation, w >= 0")

M = sc.ark_to_room_matrix(floor_y)
on_floor = M @ np.array([0.7, floor_y, -2.0, 1])
up = M[:3, :3] @ np.array([0, 1, 0])
check(abs(on_floor[2]) < 1e-12 and np.allclose(up, [0, 0, 1]), "room frame: ARKit floor -> z = 0, ARKit up -> +z")

# Resampling to the common camera: blurred dots drawn at the projections of fixed 3D directions in a photo with its own focal
# length and principal point must land, after warp_to_common (with a 2x downsample), where the common camera projects the same
# directions (dot centroids within 0.15 output px), and the mask must cover exactly the part of the view the photo does not have.
from PIL import Image  # noqa: E402

W, H = 800, 600
dirs = np.array([[x, y] for x in np.linspace(-0.11, 0.11, 5) for y in np.linspace(-0.08, 0.08, 4)])   # X/Z, Y/Z (OpenCV)
f_c, cxc, cyc = 700.0, 401.0, 298.5                                   # common camera, full size
worst_dot, mask_ok = 0.0, True
for f_s, cxs, cys in ((700.0, 401.0, 298.5), (735.0, 397.2, 302.9), (751.3, 404.6, 296.1)):
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    pic = np.zeros((H, W))
    for dx, dy in dirs:
        u, v = cxs + f_s * dx, cys + f_s * dy
        pic += np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * 3.0 ** 2))
    img = Image.fromarray(np.clip(pic * 255, 0, 255).astype(np.uint8)).convert("RGB")
    out, mask = sc.warp_to_common(img, f_s, cxs, cys, f_c / 2, cxc / 2, cyc / 2, (W // 2, H // 2))
    o = np.asarray(out)[:, :, 0].astype(float)
    oy, ox = np.mgrid[0:H // 2, 0:W // 2] + 0.5
    for dx, dy in dirs:
        u, v = cxc / 2 + f_c / 2 * dx, cyc / 2 + f_c / 2 * dy
        win = (np.abs(ox - u) < 6) & (np.abs(oy - v) < 6)
        wgt = o * win
        cu, cv = (wgt * ox).sum() / wgt.sum(), (wgt * oy).sum() / wgt.sum()
        worst_dot = max(worst_dot, np.hypot(cu - u, cv - v))
    # expected valid region: output pixel centres whose ray falls inside the source photo
    xs = cxs + f_s * ((np.arange(W // 2) + 0.5 - cxc / 2) / (f_c / 2))
    ys = cys + f_s * ((np.arange(H // 2) + 0.5 - cyc / 2) / (f_c / 2))
    want = np.outer((ys >= 0) & (ys <= H), (xs >= 0) & (xs <= W))
    got = np.ones_like(want) if mask is None else np.asarray(mask) > 127
    mask_ok &= bool((got == want).all()) and ((mask is None) == bool(want.all()))
print(f"      common camera: worst dot position {worst_dot:.3f} output px")
check(worst_dot < 0.15, "photos with other focal lengths land where the common camera projects them (< 0.15 px)")
check(mask_ok, "mask marks exactly the part of the common view the photo lacks (none when the photo covers it)")

# Whole export on a tiny synthetic scan (3 photos, no depth): images.txt must read the way 3dgrut reads it (non-comment lines
# in PAIRS: image line, then a 2D-points line whose item count is a multiple of 3), one camera in cameras.txt, masks only for
# photos whose focal length is above the common one.
import json, shutil, tempfile  # noqa: E401,E402
tmp = Path(tempfile.mkdtemp())
try:
    scan = tmp / "scan"; scan.mkdir()
    for j, fj in enumerate((1000.0, 1040.0, 1000.0)):
        pose = np.eye(4); pose[:3, 3] = [0.1 * j, 0.0, 0.0]
        meta = {"fx": fj, "fy": fj, "cx": 160.0, "cy": 120.0, "image_width": 320, "image_height": 240, "t_s": float(j),
                "saved_scale": 1, "camera_transform": pose.T.tolist()}
        (scan / f"k{j:03d}-meta.json").write_text(json.dumps(meta))
        Image.fromarray((rng.uniform(0, 255, (240, 320, 3))).astype(np.uint8)).save(scan / f"k{j:03d}-colour.jpg")
    info = sc.export(scan, tmp / "out", floor_y=-1.0, downsample=2)
    rows = [l.strip() for l in (tmp / "out/sparse/0/images.txt").read_text().splitlines()]
    rows = [l for l in rows if l == "" or not l.startswith("#")]
    pairs_ok = len(rows) == 6 and all(len(rows[i].split()) == 10 and len(rows[i + 1].split()) % 3 == 0 for i in range(0, 6, 2))
    cams = [l for l in (tmp / "out/sparse/0/cameras.txt").read_text().splitlines() if l and not l.startswith("#")]
    masks = sorted(p.name for p in (tmp / "out/images_2").glob("*_mask.png"))
    check(pairs_ok, "images.txt reads in pairs like 3dgrut's reader (image line + empty 2D-points line)")
    check(len(cams) == 1 and cams[0].split()[1] == "PINHOLE" and float(cams[0].split()[4]) == 1000.0,
          "cameras.txt: one PINHOLE camera with the smallest focal length")
    check(masks == ["k001-colour_mask.png"] and info["photos_with_mask"] == 1, "a mask only for the photo with the longer focal length")
finally:
    shutil.rmtree(tmp)

print(f"{len(fails)} failed")
sys.exit(1 if fails else 0)
