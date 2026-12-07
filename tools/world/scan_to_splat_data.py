"""Write a scan (world mode, see app/RobotBrain/WorldSense.swift) as training data for a Gaussian splat, in the nerfstudio
"transforms.json" layout that splat trainers read (msplat, Brush, OpenSplat, nerfstudio).

    .venv/bin/python tools/world/scan_to_splat_data.py <scan folder> [out folder, default build/twin/<scan>/splat-data]

Poses are ARKit's, used as they are: camera to world, metres, ARKit world frame (y up). The ARKit camera looks along -z
with y up, which is the OpenGL camera nerfstudio expects (checked with tools/world/check_poses.py: LiDAR points carried
between photos agree to about 1 cm). Also written: depth/<name>.png (LiDAR, 16-bit millimetres, 0 = unknown or low
confidence) and points3D.ply (coloured LiDAR points, a starting point cloud for the splat).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import scan_frames as sf


def export(scan, out, points_per_frame=1500, seed=0):
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "depth").mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    frames, cloud, colours = [], [], []
    for f in sf.frames(scan):
        img = Image.open(f["colour"])
        w, h = img.size
        k = w / f["width"]                                              # saved picture / full picture
        shutil.copyfile(f["colour"], out / "images" / f["colour"].name)
        entry = {"file_path": f"images/{f['colour'].name}", "transform_matrix": f["pose"].tolist(),
                 "fl_x": f["fx"] * k, "fl_y": f["fy"] * k, "cx": f["cx"] * k, "cy": f["cy"] * k, "w": w, "h": h}
        if "depth" in f:
            d = f["depth"].copy()
            if f.get("confidence") is not None:
                d[f["confidence"] < 2] = 0
            d[~np.isfinite(d)] = 0
            Image.fromarray(np.clip(d * 1000, 0, 65535).astype(np.uint16)).save(out / "depth" / f"{f['name']}.png")
            entry["depth_file_path"] = f"depth/{f['name']}.png"
            pts = sf.depth_points(f)
            if len(pts):
                pick = rng.choice(len(pts), min(points_per_frame, len(pts)), replace=False)
                pts = pts[pick]
                cam = (np.linalg.inv(f["pose"]) @ np.c_[pts, np.ones(len(pts))].T).T
                u = np.clip((cam[:, 0] / -cam[:, 2] * f["fx"] + f["cx"]) * k, 0, w - 1).astype(int)
                v = np.clip((-cam[:, 1] / -cam[:, 2] * f["fy"] + f["cy"]) * k, 0, h - 1).astype(int)
                rgb = np.asarray(img.convert("RGB"))[v, u]
                cloud.append(pts)
                colours.append(rgb)
        frames.append(entry)
    doc = {"camera_model": "OPENCV", "frames": frames,
           "note": "ARKit poses, metres, ARKit world frame (y up); no re-centring or scaling applied"}
    if cloud:
        pts, rgb = np.concatenate(cloud), np.concatenate(colours)
        with open(out / "points3D.ply", "wb") as fh:
            fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\n"
                      "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
            rec = np.zeros(len(pts), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
            rec["p"], rec["c"] = pts, rgb
            fh.write(rec.tobytes())
        doc["ply_file_path"] = "points3D.ply"
    (out / "transforms.json").write_text(json.dumps(doc, indent=1))
    return {"frames": len(frames), "with_depth": sum("depth_file_path" in e for e in frames),
            "points": int(sum(len(c) for c in cloud)), "out": str(out)}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    scan = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("build/twin") / scan.name / "splat-data"
    print(json.dumps(export(scan, out)))
