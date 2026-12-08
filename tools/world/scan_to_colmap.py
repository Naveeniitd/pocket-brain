"""Write a scan (world mode, see app/RobotBrain/WorldSense.swift) as a COLMAP text model built from the phone's own ARKit poses,
the input NVIDIA's 3DGUT trainer reads (nv-tlabs/3dgrut, threedgrut/datasets/dataset_colmap.py; apps/colmap_3dgut_mcmc.yaml).

    .venv/bin/python tools/world/scan_to_colmap.py <scan folder> [out folder, default build/twin/<scan>/colmap]
        [--floor-y <ARKit y of the floor, m>]   default: build/twin/<scan>/room.json "floor_arkit_y_m", else LiDAR 2nd percentile
        [--points-per-frame 1500] [--downsample 2]

No structure-from-motion: ARKit's poses are already metric and checked (tools/world/check_poses.py, E21: median 0.42 cm).
The world is the room frame used everywhere else in this project (x, -z, y - floor of ARKit): metres, z up, floor at z = 0,
so the trained splat lines up with the LiDAR mesh (tools/world/room_to_mujoco.py) without any scaling. Train with
export_usdz.apply_normalizing_transform=false to keep that frame in the USDZ.

ONE common camera: the phone refocuses while it moves, so the focal length differs from photo to photo (old room walk: 2812 to
3017 px, 7 %), but 3dgrut keeps a full-size ray table on the GPU for every camera model (561 models at half size = ~41 GB).
So each photo is resampled (Lanczos, one step together with the downsample) to one pinhole camera with the SMALLEST focal length
of the walk and the median principal point: nothing is cut off; where the common view is wider than a photo, that border has no
picture and is marked in <name>_mask.png (3dgrut multiplies the loss by it; its own held-out PSNR does NOT use it, so score
held-out photos with the mask, the same way for every trainer). This is the "undistort to a common camera" step of COLMAP.

Written: images_<d>/ (resampled photos, d = downsample; images/ when d = 1) and their masks where needed,
sparse/0/cameras.txt (the one PINHOLE camera, full-size numbers; 3dgrut divides by d), sparse/0/images.txt (world-to-camera,
OpenCV camera axes: x right, y down, z forward), sparse/0/points3D.txt (coloured LiDAR points, starting cloud), export.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import scan_frames as sf

C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)      # ARKit world (y up) -> room (z up)
GL_TO_CV = np.diag([1.0, -1.0, -1.0])                         # ARKit/OpenGL camera (y up, looks along -z) -> OpenCV camera


def ark_to_room_matrix(floor_y):
    M = np.eye(4)
    M[:3, :3] = C
    M[:3, 3] = -C @ np.array([0.0, floor_y, 0.0])
    return M


def colmap_pose(pose_ark, floor_y):
    """ARKit camera-to-world (4x4) -> COLMAP (qw, qx, qy, qz), t: world (room frame) to OpenCV camera."""
    c2w = ark_to_room_matrix(floor_y) @ pose_ark
    c2w[:3, :3] = c2w[:3, :3] @ GL_TO_CV
    R = c2w[:3, :3].T
    t = -R @ c2w[:3, 3]
    return quaternion(R), t


def quaternion(R):
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0 (COLMAP's order)."""
    m = R
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q) / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def floor_from(scan, given=None):
    if given is not None:
        return float(given), "given"
    room = Path("build/twin") / Path(scan).name / "room.json"
    if room.exists():
        return float(json.loads(room.read_text())["floor_arkit_y_m"]), str(room)
    ys = np.concatenate([sf.depth_points(f)[:, 1] for f in sf.frames(scan) if "depth" in f][:400])
    return float(np.percentile(ys, 2)), "LiDAR 2nd percentile"


def warp_to_common(img, f_src, cx_src, cy_src, f_out, cx_out, cy_out, size_out):
    """Resample a pinhole photo (focal f_src, principal point cx_src, cy_src; square pixels) to another pinhole camera with the
    same pose (f_out, cx_out, cy_out, size_out). Continuous pixel coordinates (pixel i spans [i, i+1)), as in COLMAP.
    Returns (picture, mask or None): mask 255 where the output pixel's centre falls inside the source photo, 0 where not."""
    W, H = img.size
    Wo, Ho = size_out
    s = f_src / f_out                                                 # source pixels per output pixel
    x0, y0 = cx_src - s * cx_out, cy_src - s * cy_out
    x1, y1 = x0 + s * Wo, y0 + s * Ho
    pad = int(np.ceil(max(0.0, -x0, -y0, x1 - W, y1 - H)))
    src = img.convert("RGB")
    if pad:
        pad += int(np.ceil(3 * s)) + 2                                # room for the Lanczos kernel
        src = Image.fromarray(np.pad(np.asarray(src), ((pad, pad), (pad, pad), (0, 0)), mode="edge"))
    out = src.resize((Wo, Ho), Image.LANCZOS, box=(x0 + pad, y0 + pad, x1 + pad, y1 + pad))
    xs = x0 + s * (np.arange(Wo) + 0.5)
    ys = y0 + s * (np.arange(Ho) + 0.5)
    ok = np.outer((ys >= 0) & (ys <= H), (xs >= 0) & (xs <= W))
    return out, (None if ok.all() else Image.fromarray((ok * 255).astype(np.uint8)))


def export(scan, out, floor_y=None, points_per_frame=1500, downsample=2, seed=0):
    out = Path(out)
    sparse = out / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)
    folder = out / ("images" if downsample == 1 else f"images_{downsample}")
    folder.mkdir(exist_ok=True)
    floor_y, floor_src = floor_from(scan, floor_y)
    M = ark_to_room_matrix(floor_y)
    rng = np.random.default_rng(seed)
    frames = sf.frames(scan)
    sizes = {(f["width"], f["height"]) for f in frames}
    if len(sizes) != 1:
        raise SystemExit(f"photos of different sizes {sizes}: one common camera needs one size")
    W, H = sizes.pop()
    fx = np.array([f["fx"] for f in frames])
    if not np.allclose(fx, [f["fy"] for f in frames], rtol=1e-4):
        raise SystemExit("fx != fy: the common camera assumes square pixels")
    f_c = float(fx.min())
    cx_c, cy_c = float(np.median([f["cx"] for f in frames])), float(np.median([f["cy"] for f in frames]))
    Wo, Ho = W // downsample, H // downsample
    imgs, pts_lines, masked, worst = [], [], 0, 0.0
    n_pts = 0
    for i, f in enumerate(frames, start=1):
        img = Image.open(f["colour"])
        w, h = img.size
        k = w / f["width"]                                            # saved picture / full picture
        name = f["colour"].name
        pic, mask = warp_to_common(img, f["fx"] * k, f["cx"] * k, f["cy"] * k,
                                   f_c / downsample, cx_c / downsample, cy_c / downsample, (Wo, Ho))
        pic.save(folder / name, quality=95)
        if mask is not None:
            mask.save(folder / (Path(name).stem + "_mask.png"))
            masked += 1
            worst = max(worst, 1 - float(np.asarray(mask).mean()) / 255)
        q, t = colmap_pose(f["pose"], floor_y)
        imgs.append(f"{i} {q[0]:.10f} {q[1]:.10f} {q[2]:.10f} {q[3]:.10f} {t[0]:.8f} {t[1]:.8f} {t[2]:.8f} 1 {name}\n\n")   # 2nd line: no 2D points (COLMAP pairs the lines)
        if "depth" in f:
            p = sf.depth_points(f)
            if len(p):
                p = p[rng.choice(len(p), min(points_per_frame, len(p)), replace=False)]
                cam = (np.linalg.inv(f["pose"]) @ np.c_[p, np.ones(len(p))].T).T
                u = np.clip((cam[:, 0] / -cam[:, 2] * f["fx"] + f["cx"]) * k, 0, w - 1).astype(int)
                v = np.clip((-cam[:, 1] / -cam[:, 2] * f["fy"] + f["cy"]) * k, 0, h - 1).astype(int)
                rgb = np.asarray(img.convert("RGB"))[v, u]
                room = (M @ np.c_[p, np.ones(len(p))].T).T[:, :3]
                for (x, y, z), (r, g, b) in zip(room, rgb):
                    n_pts += 1
                    pts_lines.append(f"{n_pts} {x:.5f} {y:.5f} {z:.5f} {r} {g} {b} 0\n")
    (sparse / "cameras.txt").write_text("# CAMERA_ID MODEL WIDTH HEIGHT fx fy cx cy (one common camera, see export.json)\n"
                                        f"1 PINHOLE {W} {H} {f_c:.6f} {f_c:.6f} {cx_c:.6f} {cy_c:.6f}\n")
    (sparse / "images.txt").write_text("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME (ARKit poses, room frame, OpenCV camera)\n"
                                       + "".join(imgs))
    (sparse / "points3D.txt").write_text("# POINT3D_ID X Y Z R G B ERROR (LiDAR, room frame)\n" + "".join(pts_lines))
    info = {"photos": len(imgs), "points": n_pts, "floor_arkit_y_m": round(floor_y, 4), "floor_from": floor_src,
            "downsample": downsample, "frame": "room: x, -z, y - floor of ARKit; metres; z up", "out": str(out),
            "common_camera_full_size": {"width": W, "height": H, "f": round(f_c, 3), "cx": round(cx_c, 3), "cy": round(cy_c, 3)},
            "photo_focal_px": {"min": round(float(fx.min()), 2), "median": round(float(np.median(fx)), 2), "max": round(float(fx.max()), 2)},
            "photos_with_mask": masked, "worst_masked_share": round(worst, 4)}
    (out / "export.json").write_text(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    if not args or args[0].startswith("--"):
        raise SystemExit(__doc__)

    def opt(name, cast, default):
        return cast(args[args.index(name) + 1]) if name in args else default

    scan = Path(args[0])
    pos = [a for i, a in enumerate(args[1:], 1) if not a.startswith("--") and not args[i - 1].startswith("--")]
    out = Path(pos[0]) if pos else Path("build/twin") / scan.name / "colmap"
    print(json.dumps(export(scan, out, opt("--floor-y", float, None), opt("--points-per-frame", int, 1500),
                            opt("--downsample", int, 2))))
