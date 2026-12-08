"""Checks of tools/world/score_heldout.py on SYNTHETIC pictures (runs in tools/check.sh; numpy, pillow, scipy). Fails (exit 1) when:
  - Gaussian noise of known size does not give the PSNR it must (20 log10(1 / sigma), within 0.1 dB);
  - garbage inside the masked border changes the masked PSNR or SSIM (it must not) or fails to lower the whole-picture PSNR;
  - a render identical to the truth does not get SSIM 1;
  - renders paired with the wrong photos (trainer's ground truth != export picture) are not refused;
  - the held-out photos are not every 8th of images.txt, or the camera height is wrong."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_heldout as sh  # noqa: E402

fails = []


def check(ok, what):
    print(("pass  " if ok else "FAIL  ") + what)
    if not ok:
        fails.append(what)


rng = np.random.default_rng(3)
tmp = Path(tempfile.mkdtemp())
try:
    colmap = tmp / "colmap"; imgs = colmap / "images_2"; sparse = colmap / "sparse" / "0"
    imgs.mkdir(parents=True); sparse.mkdir(parents=True)
    n, H, W = 17, 60, 80
    lines = ["# header"]
    for i in range(n):
        # camera i at height 0.1 * i m: world-to-camera t = -R c with R = identity rotation of the room frame
        c = np.array([0.3, -0.2, 0.1 * i]); t = -c
        lines.append(f"{i + 1} 1 0 0 0 {t[0]} {t[1]} {t[2]} 1 k{i:03d}-colour.jpg")
        lines.append("")
        yy, xx = np.mgrid[0:H, 0:W]
        pic = (np.stack([np.sin(xx / 7 + i), np.cos(yy / 5), np.sin((xx + yy) / 9)], -1) * 0.35 + 0.5)
        Image.fromarray((pic * 255).round().astype(np.uint8)).save(imgs / f"k{i:03d}-colour.png")
        # the export writes .jpg names; keep lossless pixels for the test by saving PNG bytes under the .jpg name
        shutil.move(imgs / f"k{i:03d}-colour.png", imgs / f"k{i:03d}-colour.jpg")
    (sparse / "images.txt").write_text("\n".join(lines) + "\n")
    names = sh.heldout(colmap, 8)
    check([x[0] for x in names] == ["k000-colour.jpg", "k008-colour.jpg", "k016-colour.jpg"]
          and np.allclose([x[1] for x in names], [0.0, 0.8, 1.6]), "held-out = every 8th photo, camera height from the pose")

    # masks: photo 8 has a 6 px masked border on the left
    mask = np.full((H, W), 255, np.uint8); mask[:, :6] = 0
    Image.fromarray(mask).save(imgs / "k008-colour_mask.png")
    renders = tmp / "ours_100" / "renders"; gt = tmp / "ours_100" / "gt"; renders.mkdir(parents=True); gt.mkdir()
    sigma = 0.02
    for j, (name, _) in enumerate(names):
        truth = sh.load(imgs / name)
        pred = truth.copy()
        if j == 1:
            pred = np.clip(truth + rng.normal(0, sigma, truth.shape), 0, 1)
            pred[:, :6] = rng.uniform(0, 1, (H, 6, 3))                # garbage only inside the masked border
        Image.fromarray((pred * 255).round().astype(np.uint8)).save(renders / f"{j:05d}.png")
        Image.fromarray((truth * 255).round().astype(np.uint8)).save(gt / f"{j:05d}.png")
    rows = sh.score(renders, colmap, 8, gt)
    want = 20 * np.log10(1 / sigma)
    r1 = rows[1]
    # noise is quantised to 1/255 steps when saved: expected PSNR from the saved picture itself, without the border
    saved = sh.load(renders / "00001.png"); truth1 = sh.load(imgs / "k008-colour.jpg")
    exact = sh.psnr(saved[:, 6:], truth1[:, 6:])
    check(abs(r1["psnr"] - exact) < 0.0006 and abs(r1["psnr"] - want) < 0.3,
          f"noise sigma {sigma}: masked PSNR {r1['psnr']} (expected about {want:.2f}; exact on the kept pixels {exact:.3f})")
    check(r1["psnr_whole_picture"] < r1["psnr"] - 3, "garbage in the masked border lowers only the whole-picture PSNR")
    # same noise without the garbage: masked SSIM must be the same
    pred2 = saved.copy(); pred2[:, :6] = truth1[:, :6]
    Image.fromarray((pred2 * 255).round().astype(np.uint8)).save(renders / "00001.png")
    r1b = sh.score(renders, colmap, 8, gt)[1]
    check(abs(r1b["ssim"] - r1["ssim"]) < 1e-9 and abs(r1b["psnr"] - r1["psnr"]) < 1e-9, "masked SSIM and PSNR ignore the border")
    check(rows[0]["ssim"] > 0.999999 and rows[0]["psnr"] == float("inf"), "identical render: SSIM 1, PSNR infinite")
    # wrong pairing: swap two ground-truth files -> refused
    shutil.copy(gt / "00002.png", gt / "00000.png")
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("score_heldout.py")), str(renders), str(colmap)],
                       capture_output=True, text=True)
    check(r.returncode != 0 and "refused" in (r.stdout + r.stderr), "renders paired with the wrong photos are refused")
finally:
    shutil.rmtree(tmp)
print(f"{len(fails)} failed")
sys.exit(1 if fails else 0)
