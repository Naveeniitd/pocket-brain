"""Train a Gaussian splat of a scanned room on the Mac's GPU (msplat, Metal) and score it on held-out photos.

    .venv/bin/python tools/world/train_splat.py <splat-data folder> [--iterations 7000] [--test-every 8] [--downscale 2]
        [--out <folder>, default <data>/../splat] [--save-renders <folder>]

--save-renders: every held-out render as 00000.png, 00001.png ... in held-out order (as 3dgrut's ours_<step>/renders), to be
scored by tools/world/score_heldout.py with the masks. Data from tools/world/colmap_to_transforms.py = the same photos and split
as NVIDIA 3DGUT; use --out there, so the splat/ of an earlier run is not overwritten.

The splat-data folder comes from tools/world/scan_to_splat_data.py. Every `test-every`-th photo is held out of training;
PSNR / SSIM / L1 on those photos are msplat's own evaluation. Output next to the data folder, in ../splat/:
splat.ply, checkpoint.msplat, result.json, and heldout-<n>.jpg (real photo left, splat render right) for a few held-out photos.
msplat keeps the camera directions but moves and scales the camera positions (centre to 0, room scaled). The exact change
is measured here from all training cameras and saved in result.json as "splat_from_arkit" (t_splat = scale * (t_arkit -
centre), rotation unchanged), so a robot pose in metres can be rendered: see arkit_to_splat(). The fit residual is reported,
and a held-out photo is rendered both by msplat's own camera and through the conversion; the two pictures must agree.
"""
import json
import sys
import time
from pathlib import Path

import msplat
import numpy as np
from PIL import Image


def arkit_to_splat(pose, scale, centre):
    """4x4 camera-to-world pose in the ARKit frame (metres) -> the frame msplat trained in."""
    out = np.array(pose, dtype=np.float64).copy()
    out[:3, 3] = scale * (out[:3, 3] - np.asarray(centre))
    return out.astype(np.float32)


def main():
    data = Path(sys.argv[1])
    iterations = int(sys.argv[sys.argv.index("--iterations") + 1]) if "--iterations" in sys.argv else 7000
    test_every = int(sys.argv[sys.argv.index("--test-every") + 1]) if "--test-every" in sys.argv else 8
    downscale = float(sys.argv[sys.argv.index("--downscale") + 1]) if "--downscale" in sys.argv else 1.0
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else data.parent / "splat"
    save_renders = Path(sys.argv[sys.argv.index("--save-renders") + 1]) if "--save-renders" in sys.argv else None
    out.mkdir(parents=True, exist_ok=True)

    doc = json.loads((data / "transforms.json").read_text())
    dataset = msplat.Dataset(str(data), downscale_factor=downscale, eval_mode=True, test_every=test_every)
    # poses as msplat sees them vs as written (msplat's split: test = every test_every-th frame, as listed)
    train_frames = [f for i, f in enumerate(doc["frames"]) if i % test_every != 0]
    test_frames = [f for i, f in enumerate(doc["frames"]) if i % test_every == 0]
    given = np.array([f["transform_matrix"] for f in train_frames])
    seen = np.array([np.asarray(dataset.camera_pose(i), dtype=np.float64) for i in range(dataset.num_train)])
    rotation_diff = float(np.abs(given[:, :3, :3] - seen[:, :3, :3]).max())
    a, b = given[:, :3, 3], seen[:, :3, 3]
    scale = float(np.sqrt(((b - b.mean(0)) ** 2).sum() / ((a - a.mean(0)) ** 2).sum()))
    centre = a.mean(0) - b.mean(0) / scale
    residual = float(np.abs(scale * (a - centre) - b).max())

    config = msplat.TrainingConfig(iterations=iterations, num_downscales=0)
    trainer = msplat.GaussianTrainer(dataset, config)
    steps = []
    t0 = time.time()
    trainer.train(lambda s: steps.append(s.ms_per_step), callback_every=100)
    msplat.sync()
    seconds = time.time() - t0
    metrics = trainer.evaluate()

    # the conversion must reproduce msplat's own view of a held-out photo
    own = trainer.render(0, use_test=True)
    via = trainer.render_from_pose(arkit_to_splat(test_frames[0]["transform_matrix"], scale, centre), ref_cam_idx=0)
    conversion_diff = float(np.abs(np.clip(own, 0, 1) - np.clip(via, 0, 1)).mean()) if own.shape == via.shape else None

    trainer.export_ply(str(out / "splat.ply"))
    trainer.save_checkpoint(str(out / "checkpoint.msplat"))
    for k in range(min(4, dataset.num_test)):
        render = np.clip(trainer.render(k, use_test=True), 0, 1)
        real = np.asarray(Image.open(data / test_frames[k]["file_path"]).convert("RGB")).astype(np.float32) / 255
        if real.shape != render.shape:
            real = np.asarray(Image.fromarray((real * 255).astype(np.uint8)).resize(render.shape[1::-1])) / 255
        Image.fromarray((np.concatenate([real, render], axis=1) * 255).astype(np.uint8)).save(out / f"heldout-{k}.jpg", quality=90)

    if save_renders is not None:
        save_renders.mkdir(parents=True, exist_ok=True)
        for k in range(dataset.num_test):
            render = np.clip(trainer.render(k, use_test=True), 0, 1)
            Image.fromarray((render * 255 + 0.5).astype(np.uint8)).save(save_renders / f"{k:05d}.png")

    result = {"data": str(data), "iterations": iterations, "train_photos": dataset.num_train, "test_photos": dataset.num_test,
              "test_every": test_every, "downscale": downscale, "splats": trainer.splat_count, "train_seconds": round(seconds, 1),
              "median_ms_per_step": round(float(np.median(steps)), 2) if steps else None,
              "psnr_db": round(float(metrics["psnr"]), 2), "ssim": round(float(metrics["ssim"]), 4),
              "l1": round(float(metrics["l1"]), 4), "splat_from_arkit": {"scale": scale, "centre": centre.tolist(), "fit_residual": residual,
                                   "rotation_max_diff": rotation_diff},
              "heldout_render_via_conversion_mean_abs_diff": conversion_diff,
              "msplat": msplat.__version__}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
