"""One photo -> a 3D object with microsoft/TRELLIS-image-large (MIT), inside the trellis:cu121 container (tools/cloud/trellis/run.sh).

    python generate.py prepare  <photo.png> <out folder>   # CPU only: weights into the cache, cut-out -> <out>/cutout.png
    python generate.py generate <photo.png> <out folder>   # GPU: cut-out -> TRELLIS (seed 1, the README example's settings)

The cut-out is the pipeline's own background remover (rembg u2net, on the CPU in both cases), run once on the full crop and saved,
so the mask used for the LiDAR points is exactly the one the generator saw. Outputs: cutout.png, input-518.png (what the
generator is given), turn-gaussian.mp4 / turn-mesh.mp4 (turntables), laptop.glb (textured, y up), mesh.npz (largest part of the
GLB mesh: vertices, faces, up) for tools/world/cousin.py, run.json (times, peak GPU memory, mesh checks).
"""
import json
import os
import sys
import time

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")
import numpy as np  # noqa: E402
import rembg  # noqa: E402
from PIL import Image  # noqa: E402

MODEL = "microsoft/TRELLIS-image-large"


def cutout(photo, out):
    img = Image.open(photo).convert("RGB")
    t = time.time()
    cut = rembg.remove(img, session=rembg.new_session("u2net"))
    cut.save(f"{out}/cutout.png")
    return cut, round(time.time() - t, 2)


def prepare(photo, out):
    import torch
    from huggingface_hub import snapshot_download
    path = snapshot_download(MODEL)
    torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg", pretrained=True)   # the pipeline's image encoder
    _, secs = cutout(photo, out)
    print(json.dumps({"model_files": path, "cutout_s": secs, "cutout": f"{out}/cutout.png"}))


def generate(photo, out):
    import imageio
    import torch
    sys.path.insert(0, "/trellis")
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils, render_utils

    log = {"photo": photo, "model": MODEL, "seed": 1, "attention": os.environ["ATTN_BACKEND"],
           "gpu": torch.cuda.get_device_name(0)}
    if os.path.exists(f"{out}/cutout.png"):
        cut = Image.open(f"{out}/cutout.png")
        log["cutout"] = "saved by prepare"
    else:
        cut, log["cutout_s"] = cutout(photo, out)
    t = time.time()
    pipe = TrellisImageTo3DPipeline.from_pretrained(MODEL)
    pipe.cuda()
    log["load_s"] = round(time.time() - t, 1)
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    o = pipe.run(cut, seed=1)
    torch.cuda.synchronize()
    log["generate_s"] = round(time.time() - t, 1)
    log["peak_gpu_allocated_mib_generate"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    log["peak_gpu_reserved_mib_generate"] = round(torch.cuda.max_memory_reserved() / 2 ** 20)
    pipe.preprocess_image(cut).save(f"{out}/input-518.png")
    imageio.mimsave(f"{out}/turn-gaussian.mp4", render_utils.render_video(o["gaussian"][0])["color"], fps=30)
    imageio.mimsave(f"{out}/turn-mesh.mp4", render_utils.render_video(o["mesh"][0])["normal"], fps=30)
    t = time.time()
    glb = postprocessing_utils.to_glb(o["gaussian"][0], o["mesh"][0], simplify=0.95, texture_size=1024)
    log["glb_s"] = round(time.time() - t, 1)
    glb.export(f"{out}/laptop.glb")
    parts = glb.split(only_watertight=False)
    areas = sorted((p.area for p in parts), reverse=True)
    big = max(parts, key=lambda p: p.area)
    flipped = bool(big.is_watertight and big.volume < 0)
    if flipped:
        big.invert()                                     # outward faces: cousin.py keeps only surfaces facing the camera
    np.savez(f"{out}/mesh.npz", vertices=np.asarray(big.vertices), faces=np.asarray(big.faces), up=np.array([0.0, 1.0, 0.0]))
    log.update({"glb_faces": int(len(glb.faces)), "parts": len(parts), "largest_part_area_share": round(areas[0] / sum(areas), 4),
                "largest_part_faces": int(len(big.faces)), "watertight": bool(big.is_watertight),
                "winding_consistent": bool(big.is_winding_consistent), "inverted_to_face_out": flipped,
                "peak_gpu_allocated_mib_all": round(torch.cuda.max_memory_allocated() / 2 ** 20)})
    with open(f"{out}/run.json", "w") as fh:
        json.dump(log, fh, indent=1)
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    mode, photo, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    {"prepare": prepare, "generate": generate}[mode](photo, out)
