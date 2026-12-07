"""Check that the camera positions and the camera model used for the room copy are right, on a real scan:
LiDAR points seen in one photo are moved into the next photo's view with the saved poses; the depth they should have there
is compared with the depth the LiDAR measured there. Right poses and axes -> differences of a few centimetres. The same is
done with the picture's y axis NOT flipped, a deliberately wrong camera model, to show that the check can fail.

    .venv/bin/python tools/world/check_poses.py <scan folder> [--json out.json]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import scan_frames as sf


def pair_error(a, b, flip=True):
    pts = sf.depth_points(a)
    if not flip:                                    # wrong model: reflect the points through the camera's x-z plane
        cam = (np.linalg.inv(a["pose"]) @ np.c_[pts, np.ones(len(pts))].T).T
        cam[:, 1] *= -1
        pts = (a["pose"] @ cam.T).T[:, :3]
    u, v, z = sf.project(b, pts)
    h, w = b["depth"].shape
    ok = (z > 0.1) & (u >= 0) & (v >= 0) & (u <= w - 1) & (v <= h - 1)
    if ok.sum() < 200:
        return None
    measured = b["depth"][np.round(v[ok]).astype(int), np.round(u[ok]).astype(int)]
    good = np.isfinite(measured) & (measured > 0.1)
    if b.get("confidence") is not None:
        good &= b["confidence"][np.round(v[ok]).astype(int), np.round(u[ok]).astype(int)] >= 2
    diff = np.abs(z[ok][good] - measured[good])
    return float(np.median(diff)) if len(diff) >= 200 else None


def main():
    folder = Path(sys.argv[1])
    fs = [f for f in sf.frames(folder) if "depth" in f]
    res = {}
    for flip in (True, False):
        errs = [e for a, b in zip(fs, fs[1:]) if (e := pair_error(a, b, flip)) is not None]
        res["right model" if flip else "wrong model (y not flipped)"] = {
            "pairs": len(errs), "median_m": round(float(np.median(errs)), 4) if errs else None,
            "p90_m": round(float(np.percentile(errs, 90)), 4) if errs else None,
            "worst_m": round(float(np.max(errs)), 4) if errs else None}
    out = {"scan": str(folder), "frames_with_depth": len(fs), **res}
    print(json.dumps(out, indent=1))
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
