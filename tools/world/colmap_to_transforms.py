"""The common-camera COLMAP export (tools/world/scan_to_colmap.py) as a Nerfstudio transforms.json, so another trainer (msplat on
the Mac) learns from EXACTLY the photos, camera, poses, start points and held-out split that NVIDIA 3DGUT gets: only the trainer
differs. Frames keep the order of sparse/0/images.txt, so "every 8th frame held out" picks the same photos.
    .venv/bin/python tools/world/colmap_to_transforms.py <colmap folder> [out folder, default <colmap>/../msplat-same]
        [--downsample 2]
Writes <out>/transforms.json, <out>/points3D.ply and <out>/images -> <colmap>/images_<d> (link). COLMAP: world-to-camera,
OpenCV camera axes (x right, y down, looking along +z); transforms.json: camera-to-world, OpenGL axes (y up, looking along -z).
Check that can fail: 1000 start points are projected into 20 photos both ways; the pixels must agree (else exit 1)."""
import json
import sys
from pathlib import Path

import numpy as np


def quat_to_matrix(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_export(sparse):
    cam = [l.split() for l in (sparse / "cameras.txt").read_text().splitlines() if l and not l.startswith("#")]
    if len(cam) != 1 or cam[0][1] != "PINHOLE":
        raise SystemExit("expected ONE PINHOLE camera (scan_to_colmap.py's common camera)")
    w, h, fx, fy, cx, cy = int(cam[0][2]), int(cam[0][3]), *map(float, cam[0][4:8])
    lines = [l for l in (sparse / "images.txt").read_text().splitlines() if not l.startswith("#")]
    images = []
    for i in range(0, len(lines), 2):                      # COLMAP: pose line, then a (here empty) points line
        p = lines[i].split()
        if len(p) < 10:
            continue
        images.append({"name": p[9], "R": quat_to_matrix(*map(float, p[1:5])), "t": np.array(list(map(float, p[5:8])))})
    pts, rgb = [], []
    for l in (sparse / "points3D.txt").read_text().splitlines():
        if l and not l.startswith("#"):
            p = l.split()
            pts.append([float(v) for v in p[1:4]]); rgb.append([int(v) for v in p[4:7]])
    return (w, h, fx, fy, cx, cy), images, np.array(pts, dtype=np.float64), np.array(rgb, dtype=np.uint8)


def to_opengl_c2w(R, t):
    c2w = np.eye(4)
    c2w[:3, :3], c2w[:3, 3] = R.T, -R.T @ t
    c2w[:3, 1:3] *= -1                                       # OpenCV camera axes -> OpenGL camera axes
    return c2w


def main():
    args = [a for a in sys.argv[1:]]
    d = int(args[args.index("--downsample") + 1]) if "--downsample" in args else 2
    if "--downsample" in args:
        del args[args.index("--downsample"):args.index("--downsample") + 2]
    colmap = Path(args[0])
    out = Path(args[1]) if len(args) > 1 else colmap.parent / "msplat-same"
    (w, h, fx, fy, cx, cy), images, pts, rgb = read_export(colmap / "sparse" / "0")
    k = 1.0 / d                                              # images_<d> are the full pictures scaled by 1/d (3dgrut does the same)
    W, H = round(w * k), round(h * k)

    # the check: project start points with COLMAP's equations and with the converted pose; pixels must agree
    sample = pts[:: max(1, len(pts) // 1000)][:1000]
    worst = 0.0
    for im in images[:20]:
        cam = (im["R"] @ sample.T).T + im["t"]
        front = cam[:, 2] > 0.1
        u1 = fx * cam[front, 0] / cam[front, 2] + cx
        v1 = fy * cam[front, 1] / cam[front, 2] + cy
        c2w = to_opengl_c2w(im["R"], im["t"])
        gl = (np.linalg.inv(c2w) @ np.c_[sample, np.ones(len(sample))].T).T[front]
        u2 = fx * gl[:, 0] / -gl[:, 2] + cx
        v2 = fy * -gl[:, 1] / -gl[:, 2] + cy
        if front.any():
            worst = max(worst, float(np.abs(u1 - u2).max()), float(np.abs(v1 - v2).max()))
    if worst > 1e-3:                                         # rounding of the inverse is ~1e-4 px; a wrong axis is 100s of px
        raise SystemExit(f"conversion check FAILED: pixels differ by {worst} px")

    out.mkdir(parents=True, exist_ok=True)
    link = out / "images"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to((colmap / f"images_{d}").resolve())
    frames = [{"file_path": f"images/{im['name']}", "transform_matrix": to_opengl_c2w(im["R"], im["t"]).tolist()} for im in images]
    doc = {"camera_model": "OPENCV", "fl_x": fx * k, "fl_y": fy * k, "cx": cx * k, "cy": cy * k, "w": W, "h": H,
           "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0, "frames": frames, "ply_file_path": "points3D.ply",
           "note": f"from {colmap} (common camera, images_{d}); frame order = images.txt order"}
    with open(out / "points3D.ply", "wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\n"
                  "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.zeros(len(pts), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = pts, rgb
        fh.write(rec.tobytes())
    (out / "transforms.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({"frames": len(frames), "points": len(pts), "size": [W, H], "fl": round(fx * k, 3),
                      "check_worst_px": worst, "out": str(out)}))


if __name__ == "__main__":
    main()
