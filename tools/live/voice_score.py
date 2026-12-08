#!/usr/bin/env python3
"""Score a "where is the voice" run (E26) again from what it saved: the Mac's log and the phone's 4-channel sound.

    .venv/bin/python tools/live/voice_score.py logs/live-<time>.jsonl [--psi 0.7] [--onset 3] [--lo 300] [--hi 3000]
                                                                      [--loo] [--equalize]

Reads the run's markers ("spot" rows), the fixed phone pose ("fixed"), every sentence and clap ("voice" rows: phone-time window,
named marker) and logs/live-<time>-foa.wav. Re-computes each direction with sim/voice_dir.py at the given settings (default:
the settings fixed before the run), chooses the FOA axes from the first sentence at markers 1 and 2 only (as registered), and
scores the rest against the markers, twice: over every test sentence/clap and over markers 3-6 only (the markers not used to
choose the axes). Prints the E26 numbers (median and worst, counts, the baselines) and writes logs/live-<time>-voice.png: the
floor from above with the phone, the markers, and each estimate (orange line = heard direction, dot = estimated place;
green = camera).

Frame: when the phone relocalised to the room map, positions are in the room copy (floor from room.json, the scan's floor grid,
baseline "centre of the free floor"). When it NEVER relocalised (tracking "relocalizing" all run), every position is in the
phone's own session frame: consistent with itself, but the map's floor height and floor plan do not apply. Then the floor height
is the median height of the phone lying flat at the markers, minus half its thickness; places are searched on a plain 6 x 6 m
grid around the phone; the place baselines are "the middle of the markers" (it knows where the markers are) and "1 m straight
ahead". A run that relocalised part-way, or whose tracking jumped (faster than 3 m/s, at least 0.3 m) between the first mark and
"Stay here", is refused: marks and phone would be in different frames (`--ignore-reset` scores it anyway, marked INVALID).

POST HOC options (exploratory, chosen after seeing this run; a result needs a new run to count):
  --loo       choose the FOA axes for each test estimate from the first sentence at every OTHER marker (leave one marker out)
  --equalize  scale X, Y, Z to equal power over the run's quiet stretches (no speech, no robot voice), as in a diffuse field
"""
import json
import math
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim"))
import voice_dir as vd

C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
PHONE_HALF_THICK = 0.004          # m: iPhone 16 Pro is 8.25 mm thick; the camera bump is ignored
MOUTH_SAY, MOUTH_CLAP = 1.55, 1.3  # m above the floor: standing speaker's mouth, hands at a clap


def opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def wrap(d):
    return (d + 180) % 360 - 180


def load(log):
    rows = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
    start = next(r for r in rows if r["kind"] == "start")
    fixed = next((r for r in rows if r["kind"] == "fixed"), None)
    foa_start = next((r for r in rows if r["kind"] == "foa_start"), None)
    if fixed is None or foa_start is None:
        sys.exit("no fixed phone or no FOA audio in this run")
    return rows, start, fixed, foa_start


def frame(rows, start, fixed):
    """-> dict: session (bool), floor (height of the floor in the logged z), phone (x, y, height above floor), cells, centre."""
    spot_rows = [r for r in rows if r["kind"] == "spot"]
    first = min((r["t"] for r in spot_rows), default=fixed["t"])
    reloc = {bool(r.get("relocalized")) for r in rows if r["kind"] in ("spot", "pose") and r["t"] >= first}
    if len(reloc) > 1:
        sys.exit("the phone relocalised part-way through: marks before and after are in different frames (not handled)")
    poses = [(r["t"], np.array(r["pose"]).reshape(4, 4).T[:3, 3]) for r in rows if r["kind"] == "pose" and first <= r["t"] <= fixed["t"]]
    jumps = [(tb - start["t"], float(np.linalg.norm(b - a))) for (ta, a), (tb, b) in zip(poses, poses[1:])
             if tb - ta < 0.5 and np.linalg.norm(b - a) > max(0.3, 3.0 * (tb - ta))]     # faster than a hand moves a phone
    if jumps and not any(r["kind"] == "stand_in_voice" for r in rows):            # the stand-in jumps between markers by design
        msg = ("tracking jumped between the first mark and 'Stay here' (" +
               ", ".join(f"{d:.2f} m at {t:.0f} s" for t, d in jumps) + "): marks and phone are in different frames")
        if "--ignore-reset" not in sys.argv:
            sys.exit(msg + "; the run cannot be scored (--ignore-reset scores it anyway, numbers INVALID)")
        print("INVALID: " + msg)
    xyz = np.array(fixed["xyz"], float)
    spots = [np.array(r["xy"], float) for r in spot_rows]
    if reloc == {True}:
        room = ROOT / "build" / "twin" / start["room"]
        grid = np.load(room / "room-grid.npz")
        cell, origin = float(grid["cell"]), grid["origin"]
        cells = np.array([origin + (np.array([i, j]) + 0.5) * cell for i, j in np.argwhere(grid["floor"])])
        free = np.mean([origin + (np.array([i, j]) + 0.5) * cell for i, j in np.argwhere(grid["floor"] & ~grid["occupied"])], 0)
        return dict(session=False, floor=0.0, phone=xyz, spots=spots, cells=cells, grid=grid,
                    centre=("centre of the free floor", free))
    heights = [r["phone_z"] for r in spot_rows]
    floor = float(np.median(heights)) - PHONE_HALF_THICK
    phone = np.array([xyz[0], xyz[1], xyz[2] - floor])
    xs, ys = np.meshgrid(np.arange(-3, 3.001, 0.05), np.arange(-3, 3.001, 0.05))
    cells = np.stack([xs.ravel() + phone[0], ys.ravel() + phone[1]], 1)
    return dict(session=True, floor=floor, phone=phone, spots=spots, cells=cells, grid=None, heights=heights,
                centre=("middle of the markers (knows them)", np.mean(spots, 0)))


def quiet_gains(audio, rate, t0, rows):
    """POST HOC: per-channel gains making X, Y, Z equal in power to each other over the run's quiet stretches (outside every
    sentence, sound and robot-speech window, by 0.5 s), band 300-3000 Hz; W is left as it is."""
    keep = np.ones(len(audio), bool)
    for r in rows:
        if r["kind"] == "voice":
            a, b = r["phone_ms"]
        elif r["kind"] == "phone_event" and r["event"].get("kind") == "spoke":
            a, b = r["event"]["t0_ms"], r["event"]["t1_ms"]
        else:
            continue
        i, j = int((a - 500 - t0) * rate / 1000), int((b + 500 - t0) * rate / 1000)
        keep[max(0, i):max(0, j)] = False
    q = audio[keep]
    S = vd.stft(q)
    f = np.fft.rfftfreq(vd.N_FFT, 1.0 / rate)
    band = (f >= vd.F_LO) & (f <= vd.F_HI)
    p = (np.abs(S[:, band, :]) ** 2).mean((0, 1))
    g = np.ones(4)
    g[1:] = np.sqrt(np.mean(p[1:]) / p[1:])
    return g, 10 * np.log10(p / p[0]), len(q) / rate


def main():
    log = Path([a for a in sys.argv[1:] if not a.startswith("--") and not a.replace(".", "").lstrip("-").isdigit()][0])
    rows, start, fixed, foa_start = load(log)
    F = frame(rows, start, fixed)
    phone, spots = F["phone"], F["spots"]
    T = np.array(fixed["pose"]).reshape(4, 4).T
    yaw = math.degrees(math.atan2(*(C @ -T[:3, 2])[[1, 0]]))
    with wave.open(str(ROOT / foa_start["wav"])) as w:
        rate = w.getframerate()
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 4).astype(float) / 32768
    t0 = foa_start["t0_ms"]
    settings = dict(psi_max=opt("--psi", vd.PSI_MAX), onset_db=opt("--onset", vd.ONSET_DB), f_lo=opt("--lo", vd.F_LO),
                    f_hi=opt("--hi", vd.F_HI))
    if settings["onset_db"] < 0:
        settings["onset_db"] = None
    post_hoc = [o for o in ("--loo", "--equalize") if o in sys.argv]
    if post_hoc:
        print(f"POST HOC ({', '.join(post_hoc)}): exploratory, chosen after seeing this run; not a registered result")
    if "--equalize" in sys.argv:
        g, rel_db, quiet_s = quiet_gains(audio, rate, t0, rows)
        print(f"quiet stretches {quiet_s:.0f} s: Y Z X power vs W {np.round(rel_db[1:], 1).tolist()} dB -> gains "
              f"{np.round(g[1:], 2).tolist()}")
        audio = audio * g
    print(f"frame: {'phone session (never relocalised); floor from the markers' if F['session'] else 'room copy (relocalised)'}")
    if F["session"]:
        hs = F["heights"]
        print(f"  marker heights {np.round(hs, 3).tolist()} (spread {max(hs) - min(hs):.2f} m) -> floor {F['floor']:.3f}; "
              f"phone {phone[2]:.2f} m above it")
    est = []
    for r in rows:
        if r["kind"] != "voice" or r["t"] < fixed["t"] or r.get("spot") is None or not (1 <= r["spot"] <= len(spots)):
            continue
        a, b = r["phone_ms"]
        i, j = max(0, int((a - t0) * rate / 1000)), min(len(audio), int((b - t0) * rate / 1000))
        d = vd.direction(audio[i:j], rate, **settings) if j - i > rate * 0.2 else None
        gt = spots[r["spot"] - 1]
        mouth = MOUTH_SAY if r["of"] == "heard" else MOUTH_CLAP
        true_room = np.array([gt[0] - phone[0], gt[1] - phone[1], mouth - phone[2]])
        est.append({"row": r, "d": d, "gt": gt, "true_room": true_room, "true_cam": T[:3, :3].T @ (C.T @ true_room)})
    firsts = {}
    for e in est:
        if e["row"]["of"] == "heard" and e["row"]["spot"] not in firsts and e["d"] is not None:
            firsts[e["row"]["spot"]] = e
    calib = {k: firsts[k] for k in (1, 2) if k in firsts}
    if len(calib) == 2:
        rot, err, second = vd.calibrate([(e["d"]["vec"], e["true_cam"]) for e in calib.values()])
        R = vd.ROTATIONS[rot]
        print(f"axes from the first sentence at markers 1 and 2: rotation {rot} {R.astype(int).tolist()} (upright guess: "
              f"{bool(np.allclose(R, vd.R_H0))}), mean error {err:.1f} deg, next best {second:.1f} deg")
    else:
        rot, R = None, vd.R_H0
        print("fewer than two calibration sentences: upright guess R_H0 used")
    test = [e for e in est if e not in calib.values()]
    ahead = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
    for e in test:
        if e["d"] is None:
            continue
        Re = R
        if "--loo" in sys.argv:
            pairs = [(f["d"]["vec"], f["true_cam"]) for k, f in firsts.items() if k != e["row"]["spot"]]
            if len(pairs) >= 2:
                Re = vd.ROTATIONS[vd.calibrate(pairs)[0]]
            e["rot"] = int(next(k for k, Q in enumerate(vd.ROTATIONS) if np.allclose(Q, Re)))
        az, el = vd.az_el(vd.room_vec(e["d"]["vec"], Re, T))
        _, best, r50 = vd.place(phone, az, el, F["cells"])
        taz, tel = vd.az_el(e["true_room"])
        e.update(az=az, el=el, best=np.array(best), r50=r50, az_err=wrap(az - taz), el_err=el - tel, true_el=tel,
                 ahead_err=wrap(yaw - taz), place_err=float(np.hypot(*(np.array(best) - e["gt"]))),
                 centre_err=float(np.hypot(*(F["centre"][1] - e["gt"]))),
                 metre_err=float(np.hypot(*(phone[:2] + ahead - e["gt"]))))
    print(f"settings {settings}; {len(spots)} markers; phone at {np.round(phone, 2).tolist()} facing {yaw:.0f} deg")
    for k, sp in enumerate(spots, 1):
        dd = sp - phone[:2]
        print(f"  marker {k}: {np.hypot(*dd):.2f} m, {wrap(math.degrees(math.atan2(dd[1], dd[0])) - yaw):5.0f} deg from where "
              f"the phone faces")
    report(test, "every test sentence and clap", F)
    report([e for e in test if e["row"]["spot"] >= 3], "markers 3-6 only (not used to choose the axes)", F)
    if "--loo" in sys.argv:
        print("  leave-one-out rotations per test estimate:", sorted({e.get("rot") for e in test if "rot" in e}))
    seen = [e for e in test if "seen" in e["row"]]
    if seen:
        errs = [float(np.hypot(*(np.array(e["row"]["seen"][:2]) - e["gt"]))) for e in seen]
        print(f"camera (in view): {len(seen)} estimates, median {np.median(errs):.2f} m from the marker")
    else:
        print("camera: no sightings during the test")
    suffix = "-voice" + "".join(o.replace("--", "-") for o in post_hoc) + ".png"
    draw(F, phone, yaw, spots, test, log.with_name(log.stem + suffix))


def report(test, title, F):
    print(f"== {title}")
    for kind, name in (("heard", "sentences"), ("sound", "claps")):
        es = [e for e in test if e["row"]["of"] == kind]
        ok = [e for e in es if "az" in e]
        if not es:
            continue
        print(f"  {name}: {len(es)} (no usable sound in {len(es) - len(ok)}), markers {sorted({e['row']['spot'] for e in es})}")
        if not ok:
            continue
        az = np.abs([e["az_err"] for e in ok])
        print(f"    azimuth error: median {np.median(az):.1f} deg, worst {az.max():.1f}, within 30 deg {(az <= 30).sum()}, "
              f"off by > 90 deg {(az > 90).sum()} of {len(ok)}; baselines: 'always straight ahead' median "
              f"{np.median(np.abs([e['ahead_err'] for e in ok])):.1f} deg, random direction 90 deg")
        print(f"    elevation: estimated median {np.median([e['el'] for e in ok]):.0f} deg vs true median "
              f"{np.median([e['true_el'] for e in ok]):.0f} deg; error median {np.median([e['el_err'] for e in ok]):+.1f} deg "
              f"(abs {np.median(np.abs([e['el_err'] for e in ok])):.1f})")
        print(f"    place: median {np.median([e['place_err'] for e in ok]):.2f} m from the marker (worst "
              f"{max(e['place_err'] for e in ok):.2f}); baselines: {F['centre'][0]} "
              f"{np.median([e['centre_err'] for e in ok]):.2f} m, '1 m straight ahead' "
              f"{np.median([e['metre_err'] for e in ok]):.2f} m")
        for e in ok:
            print(f"      marker {e['row']['spot']}: {e['row']['what'][:16]:<16} az err {e['az_err']:7.1f}  el {e['el']:5.1f} "
                  f"(true {e['true_el']:4.1f})  place err {e['place_err']:.2f} m  (conf {e['d']['conf']:.2f}, "
                  f"psi {e['d']['psi']:.2f}, bins {e['d']['bins']})")


def draw(F, phone, yaw, spots, test, out):
    s = 14
    if F["grid"] is not None:
        grid = F["grid"]
        cell, origin, occ = float(grid["cell"]), grid["origin"], grid["occupied"]
        nx, ny = occ.shape
    else:
        cell = 0.05
        origin = phone[:2] - 2.5
        nx = ny = int(5.0 / cell)
    im = Image.new("RGB", (nx * s, ny * s), "white")
    d = ImageDraw.Draw(im)
    px = lambda x, y: ((x - origin[0]) / cell * s, (ny - (y - origin[1]) / cell) * s)
    if F["grid"] is not None:
        for (i, j) in np.argwhere(grid["floor"]):
            d.rectangle([i * s, (ny - 1 - j) * s, i * s + s - 1, (ny - 1 - j) * s + s - 1], fill=(228, 236, 228))
        for (i, j) in np.argwhere(occ):
            d.rectangle([i * s, (ny - 1 - j) * s, i * s + s - 1, (ny - 1 - j) * s + s - 1], fill=(165, 165, 165))
    else:                                                             # no room map in the phone's own frame: 0.5 m grid
        for k in range(11):
            x = origin[0] + 0.5 * k
            d.line([px(x, origin[1]), px(x, origin[1] + 5.0)], fill=(225, 225, 225), width=1)
            d.line([px(origin[0], origin[1] + 0.5 * k), px(origin[0] + 5.0, origin[1] + 0.5 * k)], fill=(225, 225, 225), width=1)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except OSError:
        font = ImageFont.load_default()
    P = px(*phone[:2])
    for e in test:
        if e.get("best") is None:
            continue
        end = px(phone[0] + 3.0 * math.cos(math.radians(e["az"])), phone[1] + 3.0 * math.sin(math.radians(e["az"])))
        colour = (240, 120, 20) if e["row"]["of"] == "heard" else (200, 60, 160)
        d.line([P, end], fill=colour, width=2)
        b = px(*e["best"])
        d.ellipse([b[0] - 6, b[1] - 6, b[0] + 6, b[1] + 6], fill=colour)
        if "seen" in e["row"]:
            g = px(*e["row"]["seen"][:2])
            d.ellipse([g[0] - 7, g[1] - 7, g[0] + 7, g[1] + 7], outline=(30, 160, 60), width=3)
    for k, sp in enumerate(spots):
        q = px(*sp)
        d.rectangle([q[0] - 9, q[1] - 9, q[0] + 9, q[1] + 9], outline=(200, 160, 0), width=3)
        d.text((q[0] + 11, q[1] - 12), str(k + 1), fill=(150, 110, 0), font=font)
    f = px(phone[0] + 0.4 * math.cos(math.radians(yaw)), phone[1] + 0.4 * math.sin(math.radians(yaw)))
    d.line([P, f], fill=(20, 20, 20), width=4)
    d.ellipse([P[0] - 9, P[1] - 9, P[0] + 9, P[1] + 9], fill=(20, 20, 20))
    d.text((8, 6), "black: phone (line = camera)   yellow: markers", fill=(40, 40, 40), font=font)
    d.text((8, 30), "orange: speech, purple: clap (heard direction, likely place)   green ring: camera", fill=(40, 40, 40), font=font)
    if F["grid"] is None:
        d.text((8, 54), "phone's own frame (no room map); grid lines every 0.5 m", fill=(40, 40, 40), font=font)
    im.save(out)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
