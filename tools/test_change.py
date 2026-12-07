#!/usr/bin/env python3
"""Automatic scene-change test for image-feature reuse (BRAIN_VISION_CACHE).

  tools/test_change.py [threshold] [metric]
      threshold 0 (default) = measure only: reuse is off, every frame is
      compared with the one before, and the script reports whether changes and
      stillness can be told apart, for both difference measures.
      threshold > 0 = test reuse end to end with that threshold.
      metric = block (default) or global.

Shows a grey "desk" on the Mac screen and adds, moves and removes objects of
decreasing size. For every change it checks that the app re-encoded the image
(detected), and for every still period it counts needless re-encodes.
Phone: plugged in, unlocked, facing the Mac screen. Takes about 2 minutes.
"""
import statistics
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/screen")
from screen_test import run_screen_test

threshold = sys.argv[1] if len(sys.argv) > 1 else "0"
metric = sys.argv[2] if len(sys.argv) > 2 else "block"
key = "vision_diff_block" if metric == "block" else "vision_diff"
DESK = "#8A8A80"
HOLD = 7


def scene(label, objects):
    return {"label": label, "seconds": HOLD, "background": DESK, "objects": objects}


def box(x, y, w, h, color):
    return {"x": x, "y": y, "w": w, "h": h, "color": color}


MUG = box(0.40, 0.35, 0.18, 0.30, "#B02020")      # 5.4 % of the screen
BOOK = box(0.15, 0.55, 0.12, 0.16, "#204080")     # 1.9 %
PEN = box(0.60, 0.60, 0.14, 0.012, "#1030C0")     # 0.17 %
PEN_MOVED = box(0.64, 0.66, 0.14, 0.012, "#1030C0")
COIN = box(0.30, 0.30, 0.02, 0.035, "#C0A020")    # 0.07 %
DOT = box(0.75, 0.25, 0.008, 0.014, "#101010")    # 0.011 %

scenes = [
    scene("empty desk", []),
    scene("mug added", [MUG]),
    scene("mug removed", []),
    scene("book added", [BOOK]),
    scene("pen added", [BOOK, PEN]),
    scene("pen moved", [BOOK, PEN_MOVED]),
    scene("pen removed", [BOOK]),
    scene("coin added", [BOOK, COIN]),
    scene("coin removed", [BOOK]),
    scene("dot added", [BOOK, DOT]),
    scene("dot removed", [BOOK]),
    scene("book removed", []),
]

shows, runs, log = run_screen_test(
    "change", scenes,
    {"BRAIN_VISION_CACHE": threshold, "BRAIN_VISION_METRIC": metric, "BRAIN_SAVE_FRAMES": "1"})

if float(threshold) == 0:
    # Measure-only mode: can a threshold separate "changed" from "still"?
    print(f"measure-only   log {log}   {len(runs)} model runs")
    for name, field in (("global", "vision_diff"), ("block", "vision_diff_block")):
        changes, stills = {}, []
        for index, (_, _, label) in enumerate(shows):
            here = [r for r in runs if r["scene"] == index and r[field] >= 0]
            if not here:
                continue
            if index > 0:
                changes[label] = here[0][field]
            stills += [r[field] for r in here[1:]]
        if not changes or not stills:
            continue
        print(f"\n{name}: still frames n={len(stills)} median {statistics.median(stills):.4f} "
              f"p95 {sorted(stills)[int(len(stills) * 0.95) - 1]:.4f} max {max(stills):.4f}")
        for label, value in changes.items():
            flag = "" if value > max(stills) else "   <-- not above still max"
            print(f"   {label:14} {value:.4f}{flag}")
        smallest = min(changes.values())
        print(f"   smallest change {smallest:.4f} vs largest still {max(stills):.4f}: "
              f"{'SEPARABLE' if smallest > max(stills) else 'NOT separable'}")
    sys.exit(0)

print(f"threshold {threshold} ({metric})   log {log}   {len(runs)} model runs during the test")
print(f"{'scene':14} {'runs':>4} {'first run':>10} {'first diff':>10} "
      f"{'still diffs (max)':>18} {'needless encodes':>17}")
detected = missed = false_alarms = still_total = 0
still_diffs = []
for index, (_, _, label) in enumerate(shows):
    here = [r for r in runs if r["scene"] == index]
    if not here:
        print(f"{label:14} {0:>4}  (no usable runs)")
        continue
    first, rest = here[0], here[1:]
    first_reused = first["vision_reused"]
    if index > 0:
        detected += not first_reused
        missed += first_reused
    rest_diffs = [r[key] for r in rest if r[key] >= 0]
    still_diffs += rest_diffs
    needless = sum(1 for r in rest if not r["vision_reused"])
    false_alarms += needless
    still_total += len(rest)
    verdict = "-" if index == 0 else ("MISSED" if first_reused else "detected")
    print(f"{label:14} {len(here):>4} {verdict:>10} {first[key]:>10.4f} "
          f"{(max(rest_diffs) if rest_diffs else 0):>18.4f} {needless:>10}/{len(rest)}")

print(f"\nchanges detected: {detected}/{detected + missed}   missed: {missed}")
print(f"needless re-encodes while still: {false_alarms}/{still_total}")
if still_diffs:
    print(f"still-scene difference: median {statistics.median(still_diffs):.4f}  "
          f"max {max(still_diffs):.4f}")
reused = [r["ttft_ms"] for r in runs if r["vision_reused"]]
encoded = [r["ttft_ms"] for r in runs if not r["vision_reused"]]
if reused and encoded:
    print(f"TTFT median: reused {statistics.median(reused):.0f} ms, "
          f"encoded {statistics.median(encoded):.0f} ms; "
          f"thermal at end: {runs[-1]['thermal']}")
