"""Read the photos, camera numbers and LiDAR depth that world mode saved (kNN[N]-colour.jpg, -meta.json, -depth.bin,
-confidence.bin; see app/RobotBrain/WorldSense.swift). Shared by the splat exporter and the pose check."""
import json
from pathlib import Path

import numpy as np


def frames(folder):
    out = []
    for meta_file in sorted(Path(folder).glob("k*-meta.json")):
        name = meta_file.name[: -len("-meta.json")]
        m = json.loads(meta_file.read_text())
        pose = np.array(m["camera_transform"], dtype=np.float64).T      # saved column by column -> 4x4, camera to world
        s = m.get("saved_scale", 1.0)
        f = {"name": name, "pose": pose, "t_s": m["t_s"], "scale": s,
             "fx": m["fx"], "fy": m["fy"], "cx": m["cx"], "cy": m["cy"],            # for the full picture
             "width": m["image_width"], "height": m["image_height"],
             "colour": Path(folder) / f"{name}-colour.jpg"}
        depth = Path(folder) / f"{name}-depth.bin"
        if depth.exists() and "depth_width" in m:
            w, h = m["depth_width"], m["depth_height"]
            f["depth"] = np.fromfile(depth, dtype=np.float32).reshape(h, w)
            conf = Path(folder) / f"{name}-confidence.bin"
            f["confidence"] = np.fromfile(conf, dtype=np.uint8).reshape(h, w) if conf.exists() else None
        out.append(f)
    return out


def depth_points(f, min_confidence=2):
    """LiDAR depth of one frame as points in the ARKit world frame. ARKit camera axes: x right, y up, looking along -z;
    picture rows run downwards, so the y of a pixel is flipped."""
    d, conf = f["depth"], f.get("confidence")
    h, w = d.shape
    k = f["width"] / w                                                   # depth pixel -> full picture pixel
    v, u = np.mgrid[0:h, 0:w]
    ok = np.isfinite(d) & (d > 0.1) & (d < 5.0)
    if conf is not None:
        ok &= conf >= min_confidence
    z = d[ok]
    x = ((u[ok] + 0.5) * k - f["cx"]) / f["fx"] * z
    y = -((v[ok] + 0.5) * k - f["cy"]) / f["fy"] * z
    cam = np.stack([x, y, -z, np.ones_like(z)], axis=1)
    return (f["pose"] @ cam.T).T[:, :3]


def project(f, world):
    """World points -> (depth pixel column, row, distance along the view) in frame f; inverse of depth_points."""
    cam = (np.linalg.inv(f["pose"]) @ np.c_[world, np.ones(len(world))].T).T
    z = -cam[:, 2]
    h, w = f["depth"].shape
    k = f["width"] / w
    u = (cam[:, 0] / z * f["fx"] + f["cx"]) / k - 0.5
    v = (-cam[:, 1] / z * f["fy"] + f["cy"]) / k - 0.5
    return u, v, z
