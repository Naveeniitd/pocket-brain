"""Build the room mesh from the LiDAR depth frames of a scan, for scans whose ARKit mesh is missing or empty.

    .venv/bin/python tools/world/depth_to_mesh.py <scan folder> [--voxel 0.02] [--trunc 0.06]

Fuses every saved depth frame (scan_frames.depth_points conventions; confidence >= 2, 0.1-5 m) into a truncated signed
distance volume (Curless and Levoy 1996, the method behind KinectFusion), then extracts the surface with naive surface nets
(one vertex per cell where the distance changes sign, two triangles per crossing edge). Writes, next to the scan, the
same files the app writes, so tools/world/room_to_mujoco.py reads them unchanged:
  mesh-vertices.bin (float32 x y z, ARKit frame), mesh-faces.bin (uint32), mesh-face-classes.bin (uint8)
Face classes come from geometry only: 2 floor (normal up, within 10 cm of the lowest large horizontal level), 3 ceiling
(normal down, in the top 10 % of heights), 0 otherwise. Every triangle is written twice, once per winding, so it is
drawn from both sides. The ARKit files are kept as mesh-*.arkit.bin if they had content.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import scan_frames as sf


def fuse(frames, lo, shape, voxel, trunc, dev):
    """TSDF: per voxel, the weighted mean of (depth along the ray - voxel distance), clipped to +-trunc."""
    idx = torch.stack(torch.meshgrid(*[torch.arange(n, device=dev) for n in shape], indexing="ij"), -1).reshape(-1, 3)
    world = torch.tensor(lo, device=dev, dtype=torch.float32) + (idx.float() + 0.5) * voxel
    del idx
    tsdf = torch.ones(world.shape[0], device=dev)
    weight = torch.zeros(world.shape[0], device=dev)
    ones = torch.ones(world.shape[0], 1, device=dev)
    for n, f in enumerate(frames):
        d = f["depth"].copy()
        bad = ~np.isfinite(d) | (d < 0.1) | (d > 5.0)
        if f.get("confidence") is not None:
            bad |= f["confidence"] < 2
        d[bad] = 0
        depth = torch.tensor(d, device=dev, dtype=torch.float32)
        h, w = d.shape
        k = f["width"] / w
        inv = torch.tensor(np.linalg.inv(f["pose"]), device=dev, dtype=torch.float32)
        cam = torch.cat([world, ones], 1) @ inv.T
        z = -cam[:, 2]
        u = torch.round((cam[:, 0] / z * f["fx"] + f["cx"]) / k - 0.5).long()
        v = torch.round((-cam[:, 1] / z * f["fy"] + f["cy"]) / k - 0.5).long()
        ok = (z > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        meas = torch.zeros_like(z)
        meas[ok] = depth[v[ok], u[ok]]
        sdf = meas - z
        ok &= (meas > 0) & (sdf > -trunc)
        val = torch.clamp(sdf / trunc, max=1.0)
        tsdf[ok] = (tsdf[ok] * weight[ok] + val[ok]) / (weight[ok] + 1)
        weight[ok] += 1
        if n % 100 == 0:
            print(f"  fused {n}/{len(frames)}", flush=True)
    return tsdf.reshape(shape).cpu().numpy(), weight.reshape(shape).cpu().numpy()


def surface_nets(tsdf, seen, lo, voxel):
    """Naive surface nets on voxel centres. A cell (cube of 8 voxel centres) gets a vertex at the mean of its sign-change
    edge crossings; every grid edge with a sign change and all 4 cells around it valid gives a quad (2 triangles)."""
    inside = tsdf < 0
    valid = seen
    nx, ny, nz = tsdf.shape
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if sum(x != y for x, y in zip(corners[a], corners[b])) == 1]
    c = lambda o, arr: arr[o[0]: nx - 1 + o[0], o[1]: ny - 1 + o[1], o[2]: nz - 1 + o[2]]
    vals = [c(o, tsdf) for o in corners]
    ok = np.logical_and.reduce([c(o, valid) for o in corners])
    acc = np.zeros(vals[0].shape + (3,), np.float32)
    cnt = np.zeros(vals[0].shape, np.int32)
    for a, b in edges:
        cross = (vals[a] < 0) != (vals[b] < 0)
        t = np.where(cross, vals[a] / np.where(cross, vals[a] - vals[b], 1), 0)
        p = np.array(corners[a]) + t[..., None] * (np.array(corners[b]) - np.array(corners[a]))
        acc += np.where(cross[..., None], p, 0)
        cnt += cross
    has = ok & (cnt > 0)
    ids = -np.ones(has.shape, np.int64)
    ids[has] = np.arange(has.sum())
    gi = np.argwhere(has)
    verts = lo + (gi + 0.5 + acc[has] / cnt[has][:, None]) * voxel
    faces = []
    for axis in range(3):
        o1, o2 = [a for a in range(3) if a != axis]
        e = np.eye(3, dtype=int)[axis]
        p0 = inside[: nx - e[0], : ny - e[1], : nz - e[2]]
        p1 = inside[e[0]:, e[1]:, e[2]:]
        pos = np.argwhere(p0 != p1)                            # edge from voxel pos to pos + e crosses the surface
        quads = []
        for d1, d2 in ((1, 1), (0, 1), (0, 0), (1, 0)):        # the 4 cells around the edge, in turn
            q = pos.copy()
            q[:, o1] -= d1
            q[:, o2] -= d2
            inr = (q >= 0).all(1) & (q < np.array(ids.shape)).all(1)
            out = -np.ones(len(q), np.int64)
            out[inr] = ids[q[inr, 0], q[inr, 1], q[inr, 2]]
            quads.append(out)
        quad = np.stack(quads, 1)
        good = (quad >= 0).all(1)
        quad = quad[good]
        flip = p0[tuple(pos[good].T)]                           # inside at the start of the edge
        quad[flip] = quad[flip][:, ::-1]
        faces.append(np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]))
    return verts.astype(np.float32), np.concatenate(faces).astype(np.uint32)


def colours(v, frames, dev, near=0.04):
    """Colour per vertex from the photos: every frame where the vertex lies in the picture and its distance agrees with that
    frame's LiDAR depth within `near` (so hidden vertices are not coloured), weighted towards close, head-on views. Photos are
    read at a quarter of their size. Returns uint8 rgb per vertex and how many views each got (grey where none)."""
    from PIL import Image
    pts = torch.tensor(v, device=dev, dtype=torch.float32)
    ones = torch.ones(len(v), 1, device=dev)
    acc = torch.zeros(len(v), 3, device=dev)
    wsum = torch.zeros(len(v), device=dev)
    views = torch.zeros(len(v), device=dev)
    for n, f in enumerate(frames):
        img = Image.open(f["colour"])
        img.draft("RGB", (img.width // 4, img.height // 4))
        img = img.convert("RGB")
        pic = torch.tensor(np.asarray(img), device=dev, dtype=torch.float32)
        ph, pw = pic.shape[:2]
        s = pw / f["width"]
        inv = torch.tensor(np.linalg.inv(f["pose"]), device=dev, dtype=torch.float32)
        cam = torch.cat([pts, ones], 1) @ inv.T
        z = -cam[:, 2]
        u = cam[:, 0] / z * f["fx"] + f["cx"]
        w_ = -cam[:, 1] / z * f["fy"] + f["cy"]
        ok = (z > 0.1) & (u >= 0) & (u < f["width"] - 1) & (w_ >= 0) & (w_ < f["height"] - 1)
        d = torch.tensor(np.nan_to_num(f["depth"]), device=dev, dtype=torch.float32)
        dh, dw = d.shape
        k = f["width"] / dw
        du = torch.clamp((u / k).long(), 0, dw - 1)
        dv = torch.clamp((w_ / k).long(), 0, dh - 1)
        ok &= (torch.abs(d[dv, du] - z) < near)
        pu = torch.clamp((u * s).long(), 0, pw - 1)
        pv = torch.clamp((w_ * s).long(), 0, ph - 1)
        r = torch.sqrt((u - f["cx"]) ** 2 + (w_ - f["cy"]) ** 2) / f["width"]       # distance from the picture's middle
        wt = ok.float() / (z * z) * torch.clamp(1.0 - r, min=0.1)
        acc += pic[pv, pu] * wt[:, None]
        wsum += wt
        views += ok.float()
        if n % 100 == 0:
            print(f"  coloured from {n}/{len(frames)} photos", flush=True)
    col = torch.where(wsum[:, None] > 0, acc / wsum.clamp(min=1e-9)[:, None], torch.full_like(acc, 128))
    return col.clamp(0, 255).byte().cpu().numpy(), views.cpu().numpy()


def classes(v, f):
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    y = tri[:, :, 1].mean(1)
    out = np.zeros(len(f), np.uint8)
    up = n[:, 1] > 0.9
    if up.any():
        hist, edges = np.histogram(y[up], bins=np.arange(y.min(), y.max() + 0.05, 0.05))
        big = np.flatnonzero(hist > 0.1 * hist.max())
        floor = edges[big[0]] + 0.025
        out[up & (np.abs(y - floor) < 0.10)] = 2
    out[(n[:, 1] < -0.9) & (y > np.percentile(y, 90))] = 3
    return out


def main():
    scan = Path(sys.argv[1])
    voxel = float(sys.argv[sys.argv.index("--voxel") + 1]) if "--voxel" in sys.argv else 0.02
    trunc = float(sys.argv[sys.argv.index("--trunc") + 1]) if "--trunc" in sys.argv else 0.06
    frames = [f for f in sf.frames(scan) if "depth" in f]
    pts = np.concatenate([sf.depth_points(f)[::10] for f in frames])
    lo = np.percentile(pts, 0.5, axis=0) - 0.1
    hi = np.percentile(pts, 99.5, axis=0) + 0.1
    shape = tuple(int(x) for x in np.ceil((hi - lo) / voxel))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"{len(frames)} depth frames, volume {shape} at {voxel} m on {dev}", flush=True)
    tsdf, weight = fuse(frames, lo, shape, voxel, trunc, dev)
    v, f = surface_nets(tsdf, weight > 0, lo, voxel)
    c = classes(v, f)
    vc, views = colours(v, frames, dev)
    fc = vc[f].astype(np.float32).mean(axis=1).round().astype(np.uint8)  # colour per triangle: mean of its corners
    f, c, fc = np.concatenate([f, f[:, ::-1]]), np.concatenate([c, c]), np.concatenate([fc, fc])  # both windings: the renderer culls back faces
    fc.tofile(scan / "mesh-face-colours.bin")
    for name in ("vertices", "faces", "face-classes", "classes"):
        p = scan / f"mesh-{name}.bin"
        if p.exists() and p.stat().st_size > 0:
            p.rename(scan / f"mesh-{name}.arkit.bin")
    v.tofile(scan / "mesh-vertices.bin")
    f.tofile(scan / "mesh-faces.bin")
    c.tofile(scan / "mesh-face-classes.bin")
    info = {"frames": len(frames), "voxel_m": voxel, "trunc_m": trunc, "volume": shape, "vertices": len(v), "triangles": len(f),
            "floor_triangles": int((c == 2).sum()), "ceiling_triangles": int((c == 3).sum()),
            "vertices_coloured": int((views > 0).sum()), "views_per_vertex_median": float(np.median(views))}
    (scan / "mesh-from-depth.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
