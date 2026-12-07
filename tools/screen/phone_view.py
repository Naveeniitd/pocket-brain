"""Phone-in-the-loop helpers: put a picture on the Mac screen, let the phone
look at it, and translate between the phone's picture and the picture shown.

  look(image, env)   shows `image` full-screen, runs the app with the given
                     settings, returns (events from the phone, path of the
                     last frame the phone saved)
  with_marks(image)  copy of the picture with cyan/magenta corner marks
  line_up(frame)     finds those marks in a phone frame and returns a 3x3
                     matrix H that maps a point in the phone's picture (x, y
                     from 0 to 1) to a pixel of the shown picture. Done for
                     every frame, so a nudged phone does not matter.
  to_shown(H, x, y)  applies H

Run directly to check that the marks are found:
  .venv/bin/python tools/screen/phone_view.py
"""
import glob
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from screen_test import build_show

W, H_PX = 1280, 960                       # size of every picture we show
# Corner marks drawn into every shown picture, so each phone frame can be
# lined up with the picture on its own (the phone may get nudged between runs).
# Cyan and magenta are not used for any object. Order: top-left, top-right,
# bottom-right, bottom-left.
CYAN, MAGENTA = (0, 200, 220), (230, 0, 200)
MARK_HALF = 30
SHRINK = 0.7
MARKS = [(CYAN, (MARK_HALF, MARK_HALF)), (MAGENTA, (W - MARK_HALF, MARK_HALF)),
         (CYAN, (W - MARK_HALF, H_PX - MARK_HALF)), (MAGENTA, (MARK_HALF, H_PX - MARK_HALF))]


def marks_for(size):
    """The four corner marks for a shown picture of this (width, height)."""
    w, h = size
    return [(CYAN, (MARK_HALF, MARK_HALF)), (MAGENTA, (w - MARK_HALF, MARK_HALF)),
            (CYAN, (w - MARK_HALF, h - MARK_HALF)), (MAGENTA, (MARK_HALF, h - MARK_HALF))]


def with_marks(image_path, upright=False):
    """Copy of the picture with the four corner marks; returns the new path.
    upright=True: the picture is an upright phone picture (960 x 1280). It keeps its shape and is shown as tall as the screen
    (an upright phone sees an upright picture whole); line it up with line_up(frame, size=(960, 1280))."""
    if upright:
        picture = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(picture)
        for colour, (cx, cy) in marks_for(picture.size):
            draw.rectangle([cx - MARK_HALF, cy - MARK_HALF, cx + MARK_HALF, cy + MARK_HALF], fill=colour)
        out = os.path.splitext(image_path)[0] + "-marked.png"
        picture.save(out)
        return out
    picture = Image.open(image_path).convert("RGB").resize((W, H_PX))
    draw = ImageDraw.Draw(picture)
    for colour, (cx, cy) in MARKS:
        draw.rectangle([cx - MARK_HALF, cy - MARK_HALF, cx + MARK_HALF, cy + MARK_HALF], fill=colour)
    # The phone (upright) sees less than the full screen width, so the picture
    # is shown at 70% size in the middle of a black screen.
    canvas = Image.new("RGB", (W, H_PX), "black")
    small = picture.resize((int(W * SHRINK), int(H_PX * SHRINK)), Image.LANCZOS)
    canvas.paste(small, ((W - small.width) // 2, (H_PX - small.height) // 2))
    out = os.path.splitext(image_path)[0] + "-marked.png"
    canvas.save(out)
    return out


def look(image_path, env, generations=3, seconds=60):
    os.chdir(ROOT)
    schedule = "build/phone-view-schedule.json"
    json.dump([{"label": "phone view", "seconds": 600, "background": "#000000",
                "image": os.path.abspath(image_path)}], open(schedule, "w"))
    subprocess.run(["caffeinate", "-u", "-t", "2"], check=False)       # wake the screen
    show = subprocess.Popen([build_show(), schedule], stdout=subprocess.DEVNULL)
    time.sleep(2)
    before = set(os.listdir("logs"))
    command = ["tools/run.sh", "--no-build", "--seconds", str(seconds),
               "--env", "BRAIN_SAVE_FRAMES=1", "--env", f"BRAIN_MAX_GENERATIONS={generations}"]
    for key, value in env.items():
        command += ["--env", f"{key}={value}"]
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    finally:
        show.terminate()
    new = [f for f in set(os.listdir("logs")) - before if f.startswith("run-")]
    if result.returncode != 0 or not new:
        sys.exit("phone run failed: " + result.stderr.strip())
    events = [json.loads(line[6:]) for line in open(os.path.join("logs", new[0]), errors="replace")
              if line.startswith("BRAIN {")]
    subprocess.run(["tools/pull-logs.sh"], capture_output=True, text=True)
    folders = sorted(glob.glob("logs/phone/frames-*"))
    frames = sorted(glob.glob(folders[-1] + "/*.jpg")) if folders else []
    return events, (frames[-1] if frames else None)   # frames of one run barely differ


def _homography(src, dst):
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    return np.linalg.svd(np.array(rows, dtype=float))[2][-1].reshape(3, 3)


def to_shown(H, x, y):
    p = H @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


def _blobs(mask, minimum=150):
    """Connected groups of pixels in a mask: list of (centre x, centre y, size)."""
    mask = mask.copy()
    out = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if not mask[y0, x0]:
            continue
        stack, pixels = [(y0, x0)], []
        mask[y0, x0] = False
        while stack:
            y, x = stack.pop()
            pixels.append((x, y))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < mask.shape[0] and 0 <= xx < mask.shape[1] and mask[yy, xx]:
                    mask[yy, xx] = False
                    stack.append((yy, xx))
        if len(pixels) >= minimum:
            centre = np.mean(pixels, axis=0)
            out.append((centre[0], centre[1], len(pixels)))
    return out


def line_up(frame_path, size=None):
    """Find the corner marks in a phone frame. Returns (H, marks found) where
    H maps a point in the phone's picture (x, y from 0 to 1) to a pixel of
    the shown picture, or (None, reason) if the marks are not all visible."""
    seen = np.asarray(Image.open(frame_path).convert("RGB")).astype(float)
    r, g, b = seen[..., 0], seen[..., 1], seen[..., 2]
    cyan = _blobs((g > 110) & (b > 110) & (r < 0.75 * g) & (r < 0.75 * b), minimum=25)
    magenta = _blobs((r > 110) & (b > 110) & (g < 0.6 * r) & (g < 0.6 * b), minimum=25)
    if len(cyan) < 2 or len(magenta) < 2:
        return None, f"marks not found (cyan {len(cyan)}, magenta {len(magenta)})"
    # Try every pair of each colour in both orders; keep the set that forms the
    # best parallelogram with marks of similar size, in the right rotation.
    best, best_cost = None, 1e9
    for c1, c2 in itertools.permutations(cyan, 2):
        for m1, m2 in itertools.permutations(magenta, 2):
            tl, tr, br, bl = c1, m1, c2, m2
            if not (tl[0] < tr[0] and bl[0] < br[0] and tl[1] < bl[1] and tr[1] < br[1]):
                continue
            sizes = [q[2] for q in (tl, tr, br, bl)]
            cost = (np.hypot(tl[0] + br[0] - tr[0] - bl[0], tl[1] + br[1] - tr[1] - bl[1])
                    + 20 * (max(sizes) / min(sizes) - 1))
            if cost < best_cost:
                best, best_cost = (tl, tr, br, bl), cost
    if best is None:
        return None, "marks found but not in a rectangle"
    src = [(q[0] / seen.shape[1], q[1] / seen.shape[0]) for q in best]
    return _homography(src, [m[1] for m in (marks_for(size) if size else MARKS)]), src


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "build", "sim"), exist_ok=True)
    blank = os.path.join(ROOT, "build", "sim", "blank.png")
    Image.new("RGB", (W, H_PX), "#B0A090").save(blank)
    _, frame = look(with_marks(blank), {"BRAIN_MAX_TOKENS": "2"})
    H, marks = line_up(frame)
    print("frame", frame)
    if H is None:
        sys.exit(marks)
    for (x, y), (_, true) in zip(marks, MARKS):
        print(f"mark seen at x={x:.3f} y={y:.3f} -> shown pixel "
              f"{tuple(round(c) for c in to_shown(H, x, y))}, true {true}")
