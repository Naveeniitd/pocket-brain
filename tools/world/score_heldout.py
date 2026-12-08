"""Score a room copy on the held-out photos WITH the masks of the common-camera export (tools/world/scan_to_colmap.py): PSNR and
SSIM over the pixels each photo really has, the same rule for every trainer (3dgrut's own held-out PSNR counts the masked border).

    .venv/bin/python tools/world/score_heldout.py <renders folder> <colmap folder> [--interval 8] [--gt <folder>] [--out score.json]

<renders folder>: one picture per held-out photo, in held-out order (3dgrut: <run>/ours_<step>/renders/00000.png, ...).
Held-out photos = every <interval>-th photo of sparse/0/images.txt in file order (index % interval == 0, as 3dgrut's
test_split_interval and E19-E21). Truth = images_<d>/<name> of the export. If 3dgrut's saved ground truth is given (--gt, default
<renders>/../gt when it exists), each must match the export's picture (PSNR >= 45 dB) or the run is refused: that proves the
renders are paired with the right photos and masks.
SSIM: Wang et al. 2004 (Gaussian window sigma 1.5, K1 0.01, K2 0.03, per channel), averaged over mask pixels at least 5 px from the
border of the mask. PSNR on [0, 1] colour over mask pixels. Also printed: PSNR over the whole picture (3dgrut's way), per height band
(camera height above the floor: low < 0.5 m, middle, high > 1.2 m, as the phone's bands)."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan_to_colmap as sc  # noqa: E402


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def psnr(a, b, ok=None):
    d = (a - b) ** 2
    mse = d[ok].mean() if ok is not None else d.mean()
    return float("inf") if mse == 0 else float(-10 * np.log10(mse))


def ssim_map(a, b, sigma=1.5, k1=0.01, k2=0.03):
    c1, c2 = k1 ** 2, k2 ** 2
    out = []
    for ch in range(a.shape[2]):
        x, y = a[:, :, ch], b[:, :, ch]
        g = lambda z: gaussian_filter(z, sigma, truncate=3.5)  # 11 px window, as torchmetrics' default  # noqa: E731
        mx, my = g(x), g(y)
        sxx, syy, sxy = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
        out.append(((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2)))
    return np.mean(out, axis=0)


def heldout(colmap, interval):
    """[(name, camera height above the floor in m)] of the held-out photos, in held-out order."""
    rows = [l.split() for l in (Path(colmap) / "sparse" / "0" / "images.txt").read_text().splitlines()
            if l.strip() and not l.startswith("#")]
    out = []
    for i, r in enumerate(rows):
        if i % interval:
            continue
        q = np.array(r[1:5], float); t = np.array(r[5:8], float)
        R = sc.rotation(q)
        out.append((r[9], float(-(R.T @ t)[2])))             # camera centre in the room frame; z = height above the floor
    return out


def score(renders, colmap, interval=8, gt=None):
    renders, colmap = Path(renders), Path(colmap)
    folder = next(p for p in sorted(colmap.glob("images_*")) + [colmap / "images"] if p.is_dir())
    files = sorted(renders.glob("*.png"))
    names = heldout(colmap, interval)
    if len(files) != len(names):
        raise SystemExit(f"{len(files)} renders but {len(names)} held-out photos (interval {interval}): not the same split")
    rows = []
    for f, (name, height) in zip(files, names):
        truth = load(folder / name)
        if gt is not None:
            g = load(Path(gt) / f.name)
            if g.shape != truth.shape or psnr(g, truth) < 45:
                raise SystemExit(f"{f.name}: the trainer's ground truth is not {name} (pairing wrong): refused")
        pred = load(f)
        if pred.shape != truth.shape:
            raise SystemExit(f"{f.name}: size {pred.shape} vs truth {truth.shape}")
        m = folder / (Path(name).stem + "_mask.png")
        ok = (np.asarray(Image.open(m)) > 127) if m.exists() else np.ones(truth.shape[:2], bool)
        inner = binary_erosion(ok, iterations=5, border_value=0) if not ok.all() else ok
        rows.append({"name": name, "height_m": round(height, 3), "masked_share": round(1 - float(ok.mean()), 4),
                     "psnr": round(psnr(pred, truth, ok), 3), "ssim": round(float(ssim_map(pred, truth)[inner].mean()), 4),
                     "psnr_whole_picture": round(psnr(pred, truth), 3)})
    return rows


def summary(rows):
    def stats(key, rs):
        v = np.array([r[key] for r in rs])
        return {"median": round(float(np.median(v)), 3), "mean": round(float(v.mean()), 3),
                "min": round(float(v.min()), 3), "max": round(float(v.max()), 3)}
    bands = {"low": [r for r in rows if r["height_m"] < 0.5], "middle": [r for r in rows if 0.5 <= r["height_m"] <= 1.2],
             "high": [r for r in rows if r["height_m"] > 1.2]}
    return {"photos": len(rows), "psnr": stats("psnr", rows), "ssim": stats("ssim", rows),
            "psnr_whole_picture": stats("psnr_whole_picture", rows),
            "bands": {k: {"photos": len(v), "psnr_median": round(float(np.median([r["psnr"] for r in v])), 3)} for k, v in bands.items() if v}}


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)

    def opt(name, default):
        return a[a.index(name) + 1] if name in a else default

    renders = Path(a[0])
    gt = opt("--gt", str(renders.parent / "gt") if (renders.parent / "gt").is_dir() else None)
    rows = score(renders, a[1], int(opt("--interval", 8)), gt)
    s = summary(rows)
    s.update({"renders": str(renders), "colmap": a[1], "interval": int(opt("--interval", 8)), "gt_checked": gt is not None})
    out = Path(opt("--out", str(renders.parent / "score_masked.json")))
    out.write_text(json.dumps({"summary": s, "photos": rows}, indent=1))
    print(json.dumps(s, indent=1))
    print("->", out)
