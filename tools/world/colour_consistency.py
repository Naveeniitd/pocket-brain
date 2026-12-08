"""Does the same surface keep the same colour from photo to photo? (E27 suspect from E21: per-photo tone mapping of the
high-resolution stills.) For each pair of neighbouring photos, the LiDAR points of the first photo are moved into the second
with the saved ARKit poses; points whose depth agrees in both (same surface, not hidden) give two colour samples of one spot.
Per pair: the median ratio second/first per channel, in LINEAR light (sRGB decoded), clipped pixels left out.
Printed: brightness gain between neighbours (median and 90th percentile of |gain|, share of pairs off by more than 5 %) and
white-balance drift (R/G, B/G). Check that the measure can fail: the same run with a known 10 % gain added to every second
photo must report about 10 %.
    .venv/bin/python tools/world/colour_consistency.py <scan folder> [--every N] [--json out.json]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import scan_frames as sf

LOAD_W = 504                                   # photos are read at about 1/8 size (JPEG draft): enough for surface colour


def linear(c):
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def load(f):
    im = Image.open(f["colour"])
    im.draft("RGB", (LOAD_W, LOAD_W * 3 // 4))
    im = im.convert("RGB")
    return linear(np.asarray(im).astype(np.float64))


def sample(img, f, u_depth, v_depth):
    """Colour at depth-pixel coordinates (centre convention of scan_frames) in an image loaded at reduced size."""
    w_d = f["depth"].shape[1]
    k = img.shape[1] / w_d
    x = np.clip(np.round((u_depth + 0.5) * k - 0.5).astype(int), 0, img.shape[1] - 1)
    y = np.clip(np.round((v_depth + 0.5) * k - 0.5).astype(int), 0, img.shape[0] - 1)
    return img[y, x]


def pair_ratio(a, b, img_a, img_b):
    d, conf = a["depth"], a.get("confidence")
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    ok = np.isfinite(d) & (d > 0.1) & (d < 5.0)
    if conf is not None:
        ok &= conf >= 2
    pts = sf.depth_points(a)                                   # same mask and order as ok
    ub, vb, zb = sf.project(b, pts)
    inside = (zb > 0.1) & (ub >= 0) & (vb >= 0) & (ub <= w - 1) & (vb <= h - 1)
    ui, vi = np.round(ub[inside]).astype(int), np.round(vb[inside]).astype(int)
    measured = b["depth"][vi, ui]
    same = np.isfinite(measured) & (np.abs(measured - zb[inside]) < 0.03)
    if b.get("confidence") is not None:
        same &= b["confidence"][vi, ui] >= 2
    if same.sum() < 300:
        return None
    ca = sample(img_a, a, u[ok][inside][same], v[ok][inside][same])
    cb = sample(img_b, b, ub[inside][same], vb[inside][same])
    good = np.all((ca > 0.01) & (ca < 0.9) & (cb > 0.01) & (cb < 0.9), axis=1)   # no clipped or near-black samples
    if good.sum() < 300:
        return None
    return np.median(cb[good], axis=0) / np.median(ca[good], axis=0)          # per channel, second / first


def summarise(ratios):
    r = np.array(ratios)
    gain = r.mean(axis=1)
    lg = np.abs(np.log(gain))
    rg, bg = np.abs(np.log(r[:, 0] / r[:, 1])), np.abs(np.log(r[:, 2] / r[:, 1]))
    pct = lambda x: round(float((np.exp(x) - 1) * 100), 2)
    return {"pairs": len(r), "gain_abs_median_pct": pct(np.median(lg)), "gain_abs_p90_pct": pct(np.percentile(lg, 90)),
            "pairs_off_by_more_than_5pct": round(float(np.mean(lg > np.log(1.05))), 3),
            "red_vs_green_abs_median_pct": pct(np.median(rg)), "blue_vs_green_abs_median_pct": pct(np.median(bg))}


def main():
    folder = Path(sys.argv[1])
    every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1
    fs = [f for f in sf.frames(folder) if "depth" in f][::every]
    real, check = [], []
    img_prev = None
    for i, (a, b) in enumerate(zip(fs, fs[1:])):
        img_a = img_prev if img_prev is not None else load(a)
        img_b = load(b)
        img_prev = img_b
        r = pair_ratio(a, b, img_a, img_b)
        if r is not None:
            real.append(r)
            # known change: every second photo 10 % brighter (in linear light) -> pairs alternate x1.1 and x1/1.1
            check.append(r * (1.1 if i % 2 == 0 else 1 / 1.1))
    out = {"scan": str(folder), "photos": len(fs), "every": every, "measured": summarise(real),
           "check_with_10pct_added": summarise(check)}
    print(json.dumps(out, indent=1))
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
