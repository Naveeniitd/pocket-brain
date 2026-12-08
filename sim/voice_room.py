"""Where is the voice, in a room of a real shape: simulated first-order ambisonics (FOA) from pyroomacoustics in a clean room
(tools/world/clean_room.py), heard by the estimator of sim/voice_dir.py. Synthetic sound, labelled so wherever a number is shown.

    .venv/bin/python sim/voice_room.py axes                                   anechoic check: +x, +y, +z come back where they are
    .venv/bin/python sim/voice_room.py run build/twin/<scan>-clean [--order 3] [--seed 0]   -> logs/voice-room-<time>.json
    .venv/bin/python sim/voice_room.py figure logs/voice-room-<time>.json build/twin/<scan>-clean <out.png>   top view

Sound: pyroomacoustics (MIT) image-source method only. FOA = one omni + three figure-eight mics at one point, aimed at +x, +y,
+z (gain p + (1 - p) cos with p = 0: the signed cosine = ACN / SN3D first order), channel order ACN (W, Y, Z, X). Ray-traced
tails are left out: they are drawn per mic and do not line up between the four channels.
Room: the measured floor polygon walls (plaster), tiled floor, concrete ceiling, the window as its own wall piece that absorbs
everything (open window), and big furniture as boxes whose faces point into the box (pyroomacoustics issue 249): the bed
(mattress height), shelf unit, armchair, and the table top as one face. Absorption = each database material's mean over the
500 / 1000 / 2000 Hz octave bands (speech; the estimator uses 300-3000 Hz). Baseline: a pyroomacoustics shoebox of the floor
polygon's bounding box, same height, materials, order and positions; reference: voice_dir.simulate() (E26 shoebox).
The phone is the robot's head, 0.35 m above the floor, facing +u (so the FOA frame is the room frame).
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
from pyroomacoustics.directivities import DirectionVector, FigureEight, Omnidirectional
from pyroomacoustics.parameters import materials_data

sys.path.insert(0, str(Path(__file__).parent))
import voice_dir as vd  # noqa: E402

FS = 16000
PHONE_Z = 0.35
MOUTH_Z = 1.55
SNR_DB = 20.0
MAT = {"wall": "hard_surface", "floor": "ceramic_tiles", "ceiling": "rough_concrete", "bed": "chairs_heavy_upholstered",
       "shelf": "wood_16mm", "armchair": "chairs_upholstered_cloth", "table": "wood_16mm"}
OPEN = 0.99                      # an open window: what goes out does not come back
BED_H = 0.55                     # m, the mattress (the judged 0.95 includes the headboard)
FURNITURE = {"bed": "bed", "shelf unit": "shelf", "armchair": "armchair"}


def absorption(name):
    for cat in materials_data["absorption"].values():
        if isinstance(cat, dict) and name in cat:
            c = cat[name]["coeffs"]
            return float(np.mean(c[2:5]))
    raise KeyError(name)


def face(corners, outward, a, name):
    """A pyroomacoustics wall from 3D corners (3, n), turned so its normal points along `outward` (away from the air)."""
    w = pra.wall_factory(np.asarray(corners, float), [a], [0.0], name)
    if np.dot(w.normal, outward) < 0:
        w = pra.wall_factory(np.asarray(corners, float)[:, ::-1], [a], [0.0], name)
    return w


def rect_v(p, q, z0, z1):
    return np.array([[p[0], q[0], q[0], p[0]], [p[1], q[1], q[1], p[1]], [z0, z0, z1, z1]])


def box_faces(lo, hi, a, name, top_only=False):
    """Faces of an axis-aligned box (lo, hi: (x, y, z)), normals into the box; no bottom (it stands on the floor)."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    out = [face([[x0, x1, x1, x0], [y0, y0, y1, y1], [z1] * 4], (0, 0, -1), a, name + "_top")]
    if top_only:
        return out
    out.append(face(rect_v((x0, y0), (x1, y0), z0, z1), (0, 1, 0), a, name + "_s0"))
    out.append(face(rect_v((x0, y1), (x1, y1), z0, z1), (0, -1, 0), a, name + "_s1"))
    out.append(face(rect_v((x0, y0), (x0, y1), z0, z1), (1, 0, 0), a, name + "_s2"))
    out.append(face(rect_v((x1, y0), (x1, y1), z0, z1), (-1, 0, 0), a, name + "_s3"))
    return out


def clean_walls(room_dir):
    """The clean room as pyroomacoustics walls (room axes, metres) + what was put in."""
    M = json.loads((room_dir / "measured.json").read_text())
    C = json.loads((room_dir / "clean.json").read_text())
    H = M["height_m"]
    win = next(o for o in C["openings"] if o["kind"] == "window")
    aw, af, ac = absorption(MAT["wall"]), absorption(MAT["floor"]), absorption(MAT["ceiling"])
    walls, used = [], []
    for wi, wl in enumerate(M["walls"]):
        a, b = np.array(wl["p0"], float), np.array(wl["p1"], float)
        d = (b - a) / np.linalg.norm(b - a)
        out = -np.array([*wl["inward"], 0.0])
        L = float(np.linalg.norm(b - a))
        if wi == win["wall"]:
            t0, t1 = win["t"]
            z0, z1 = win["z"]
            pieces = [((0, t0, 0, H), aw, "left"), ((t1, L, 0, H), aw, "right"), ((t0, t1, 0, z0), aw, "below"),
                      ((t0, t1, z1, H), aw, "above"), ((t0, t1, z0, z1), OPEN, "window")]
        else:
            pieces = [((0, L, 0, H), aw, "")]
        for (s0, s1, z0, z1), ab, tag in pieces:
            if s1 - s0 > 1e-3 and z1 - z0 > 1e-3:
                walls.append(face(rect_v(a + d * s0, a + d * s1, z0, z1), out, ab, f"wall{wi}{tag}"))
    # floor and ceiling: one polygon each, from the wall chain (walls are listed as a closed loop by measure())
    loop = [tuple(M["walls"][0]["p0"])]
    left = list(range(len(M["walls"])))
    cur = tuple(M["walls"][0]["p0"])
    while left:
        for i in left:
            p0, p1 = tuple(M["walls"][i]["p0"]), tuple(M["walls"][i]["p1"])
            if np.allclose(p0, cur) or np.allclose(p1, cur):
                cur = p1 if np.allclose(p0, cur) else p0
                left.remove(i)
                loop.append(cur)
                break
        else:
            raise ValueError("walls do not close")
    poly = np.array(loop[:-1]).T
    walls.append(face(np.vstack([poly, np.zeros(poly.shape[1])]), (0, 0, -1), af, "floor"))
    walls.append(face(np.vstack([poly, np.full(poly.shape[1], H)]), (0, 0, 1), ac, "ceiling"))
    used.append({"floor_polygon": poly.T.round(3).tolist(), "height_m": H, "window": {"t": win["t"], "z": win["z"], "absorption": OPEN}})
    for f in C["furniture"]:
        key = FURNITURE.get(f["name"]) or ("table" if f["name"] == "study table" else None)
        if not key:
            continue
        su, sw_, h = f["size_uw_h"]
        cu, cw = f["centre"]
        if key == "bed":
            h = BED_H
        lo, hi = (cu - su / 2, cw - sw_ / 2, 0.0), (cu + su / 2, cw + sw_ / 2, h)
        walls += box_faces(lo, hi, absorption(MAT[key]), key, top_only=(key == "table"))
        used.append({"name": f["name"], "box": [list(np.round(lo, 3)), list(np.round(hi, 3))], "material": MAT[key],
                     "absorption": round(absorption(MAT[key]), 3), "top_only": key == "table"})
    return walls, H, used


def shoebox_walls(room_dir):
    M = json.loads((room_dir / "measured.json").read_text())
    us = [x for r in M["rects"] for x in r[:2]]
    ws = [x for r in M["rects"] for x in r[2:]]
    return (min(us), min(ws)), (max(us) - min(us), max(ws) - min(ws), M["height_m"])


def foa_mic(pos):
    """Four coincident mics: W omni, Y, Z, X figure-eights (ACN order)."""
    dirs = [Omnidirectional(), FigureEight(DirectionVector(90, 90)), FigureEight(DirectionVector(0, 0)),
            FigureEight(DirectionVector(0, 90))]
    return pra.MicrophoneArray(np.tile(np.asarray(pos, float)[:, None], (1, 4)), FS, directivity=dirs)


def hear(room, src, mic, signal, seed):
    room.sources = []
    # appended directly: pyroomacoustics' inside test counts wall crossings, which furniture faces (open-bottom boxes, a
    # one-face table top) make wrong; run() keeps speakers and phones out of the furniture boxes itself
    room.sources.append(pra.SoundSource(np.asarray(src, float), signal=signal))
    room.mic_array = None
    room.add_microphone_array(foa_mic(mic))
    room.compute_rir()
    room.simulate()
    out = np.asarray(room.mic_array.signals, float).T.copy()
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(np.mean(out[:, 0] ** 2) / 10 ** (SNR_DB / 10))
    noise = rng.standard_normal(out.shape) * sigma
    noise[:, 1:] /= np.sqrt(3)                                           # diffuse noise, as in voice_dir.simulate
    return out + noise, room.rir[0][0]


def axes():
    """Anechoic: a source 2 m away on +x, +y, +z, and two oblique ones; the estimate must be within 2 deg."""
    sig = vd.speechlike(FS, 1.5, seed=3)
    mic = np.array([5.0, 5.0, 5.0])
    rows = []
    for name, v in (("+x", (1, 0, 0)), ("+y", (0, 1, 0)), ("+z", (0, 0, 1)), ("az 135 el 20", None), ("az -60 el -30", None)):
        if v is None:
            az, el = (135, 20) if "135" in name else (-60, -30)
            v = (math.cos(math.radians(el)) * math.cos(math.radians(az)), math.cos(math.radians(el)) * math.sin(math.radians(az)),
                 math.sin(math.radians(el)))
        room = pra.ShoeBox([10, 10, 10], fs=FS, max_order=0)
        src = mic + 2 * np.array(v, float)
        foa, _ = hear(room, src, mic, sig, 0)
        r = vd.direction(foa, FS)
        err = vd.angle_deg(r["vec"], np.array(v, float)) if r else float("nan")
        rows.append({"source": name, "az": round(r["az"], 1) if r else None, "el": round(r["el"], 1) if r else None,
                     "error_deg": round(err, 2)})
        print(rows[-1])
    ok = all(x["error_deg"] <= 2.0 for x in rows)
    print({"axes_ok": ok})
    return ok


def az_err(a, b):
    return abs((a - b + 180) % 360 - 180)


def run(room_dir, order=3, seed=0):
    room_dir = Path(room_dir)
    import test_twin_drive as td
    grid = np.load(room_dir / "room-grid.npz")
    origin, cell = grid["origin"], float(grid["cell"])
    free_c = td.free_cells(grid)                                         # 0.2 m clear of furniture and walls
    fxy = origin + (free_c + 0.5) * cell
    every = np.argwhere(grid["floor"] & ~grid["occupied"])
    cells = origin + (every + 0.5) * cell                                # where a person may stand (place's candidates)
    C = json.loads((room_dir / "clean.json").read_text())
    M = json.loads((room_dir / "measured.json").read_text())
    win = next(o for o in C["openings"] if o["kind"] == "window")
    wl = M["walls"][win["wall"]]
    a, b = np.array(wl["p0"], float), np.array(wl["p1"], float)
    d = (b - a) / np.linalg.norm(b - a)
    win_floor = a + d * np.mean(win["t"]) + np.array(wl["inward"], float) * 0.6
    centre = fxy.mean(axis=0)

    walls, H, used = clean_walls(room_dir)
    (bu, bw), dims = shoebox_walls(room_dir)
    boxes = [(np.array(u["box"][0]), np.array(u["box"][1])) for u in used if "box" in u]

    def clear_of_boxes(xy, z, margin=0.1):
        return not any(lo[0] - margin <= xy[0] <= hi[0] + margin and lo[1] - margin <= xy[1] <= hi[1] + margin and z <= hi[2] + margin
                       for lo, hi in boxes)
    fxy_all = fxy
    pxy_ok = np.array([c for c in fxy_all if clear_of_boxes(c, PHONE_Z)])
    phones = {"centre": pxy_ok[np.argmin(np.hypot(*(pxy_ok - centre).T))], "window": pxy_ok[np.argmin(np.hypot(*(pxy_ok - win_floor).T))]}
    fxy = np.array([c for c in fxy_all if clear_of_boxes(c, MOUTH_Z)])     # where a speaker's mouth can be
    rng = np.random.default_rng(seed)
    rows = []
    t_start = time.time()
    rt60 = {}
    for pname, pxy in phones.items():
        phone = np.array([*pxy, PHONE_Z])
        dd = np.hypot(*(fxy - pxy).T)
        cand = fxy[dd >= 0.8]
        az = np.degrees(np.arctan2(cand[:, 1] - pxy[1], cand[:, 0] - pxy[0]))
        picks = []
        for s in range(24):                                              # one speaker per 15 deg sector where there is room
            m = (az >= -180 + 15 * s) & (az < -165 + 15 * s)
            if m.any():
                picks.append(cand[m][rng.integers(m.sum())])
        rest = [c for c in cand if not any(np.allclose(c, p) for p in picks)]
        while len(picks) < 24:
            picks.append(rest.pop(rng.integers(len(rest))))
        for k, sxy in enumerate(picks):
            src = np.array([*sxy, MOUTH_Z])
            sig = vd.speechlike(FS, 2.5, seed=1000 * (pname == "window") + k)
            true_az = math.degrees(math.atan2(src[1] - phone[1], src[0] - phone[0]))
            true_el = math.degrees(math.atan2(src[2] - phone[2], math.hypot(src[0] - phone[0], src[1] - phone[1])))
            row = {"phone": pname, "phone_uw": [round(float(x), 3) for x in pxy], "speaker_uw": [round(float(x), 3) for x in sxy],
                   "distance_m": round(float(np.hypot(*(sxy - pxy))), 3), "true_az": round(true_az, 1), "true_el": round(true_el, 1)}
            for rname in ("clean", "shoebox", "own_shoebox"):
                if rname == "clean":
                    room = pra.Room(walls, fs=FS, max_order=order)
                    s_, p_ = src, phone
                elif rname == "shoebox":
                    room = pra.ShoeBox(list(dims), fs=FS, max_order=order,
                                       materials={"east": pra.Material(absorption(MAT["wall"])), "west": pra.Material(absorption(MAT["wall"])),
                                                  "north": pra.Material(absorption(MAT["wall"])), "south": pra.Material(absorption(MAT["wall"])),
                                                  "floor": pra.Material(absorption(MAT["floor"])), "ceiling": pra.Material(absorption(MAT["ceiling"]))})
                    s_, p_ = src - [bu, bw, 0], phone - [bu, bw, 0]
                if rname == "own_shoebox":
                    foa = vd.simulate(sig, FS, src - [bu, bw, 0], phone - [bu, bw, 0], dims, rt60=rt60.get("clean_t20_s", 0.4),
                                      snr_db=SNR_DB, seed=seed + k)
                else:
                    foa, rir = hear(room, s_, p_, sig, seed + k)
                    if rname == "clean" and "clean_t20_s" not in rt60:
                        rt60["clean_t20_s"] = round(float(pra.experimental.measure_rt60(rir, fs=FS, decay_db=20)), 3)
                    if rname == "shoebox" and "shoebox_t20_s" not in rt60:
                        rt60["shoebox_t20_s"] = round(float(pra.experimental.measure_rt60(rir, fs=FS, decay_db=20)), 3)
                r = vd.direction(foa, FS)
                if r is None:
                    row[rname] = {"az": None}
                    continue
                post, best, r50 = vd.place(phone, r["az"], r["el"], cells)
                row[rname] = {"az": round(r["az"], 1), "el": round(r["el"], 1), "az_err": round(az_err(r["az"], true_az), 1),
                              "place": [round(best[0], 3), round(best[1], 3)],
                              "place_err_m": round(float(np.hypot(best[0] - sxy[0], best[1] - sxy[1])), 3), "r50_m": round(r50, 3)}
            row["centre_baseline_err_m"] = round(float(np.hypot(*(centre - sxy))), 3)
            rows.append(row)
            print(json.dumps({k_: row[k_] for k_ in ("phone", "true_az", "distance_m")} |
                             {n: row[n].get("az_err") for n in ("clean", "shoebox", "own_shoebox")}))

    def stats(key, field):
        v = np.array([r[key].get(field, np.nan) if r[key].get(field) is not None else np.nan for r in rows], float)
        missed = int(np.isnan(v).sum())
        v = np.where(np.isnan(v), 180.0 if field == "az_err" else 9.9, v)    # a miss counts as the worst answer
        return {"median": round(float(np.median(v)), 2), "p90": round(float(np.percentile(v, 90)), 2), "worst": round(float(v.max()), 2),
                "no_answer": missed}
    summary = {"room": str(room_dir), "order": order, "seed": seed, "positions": len(rows), "rt60": rt60, "snr_db": SNR_DB,
               "phone_z": PHONE_Z, "mouth_z": MOUTH_Z, "materials": {k: [v, round(absorption(v), 3)] for k, v in MAT.items()},
               "walls": len(walls), "room_parts": used, "seconds": round(time.time() - t_start, 1)}
    for rname in ("clean", "shoebox", "own_shoebox"):
        summary[rname] = {"az_err_deg": stats(rname, "az_err"), "place_err_m": stats(rname, "place_err_m")}
    cb = np.array([r["centre_baseline_err_m"] for r in rows])
    summary["centre_baseline_err_m"] = {"median": round(float(np.median(cb)), 3)}
    c = summary["clean"]
    summary["claim5"] = {"5a_median_az_err_le_25": c["az_err_deg"]["median"] <= 25,
                         "5b_place_median_le_1m_and_30pct_better": c["place_err_m"]["median"] <= 1.0
                         and c["place_err_m"]["median"] <= 0.7 * summary["centre_baseline_err_m"]["median"],
                         "5c_shape_furniture_raise_le_10": c["az_err_deg"]["median"] - summary["shoebox"]["az_err_deg"]["median"] <= 10}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path("logs") / f"voice-room-{stamp}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    print("log:", out)
    return summary


def figure(log, room_dir, out_png):
    """Top view per phone place: floor, furniture boxes, the phone, each speaker with the estimated direction (a line from the
    phone, as long as the true distance), green < 25 deg, orange < 60, red >= 60 off."""
    from PIL import Image, ImageDraw
    j = json.loads(Path(log).read_text())
    rows = j["rows"]
    walls, H, used = clean_walls(Path(room_dir))
    poly = np.array(used[0]["floor_polygon"])
    lo, hi = poly.min(axis=0) - 0.3, poly.max(axis=0) + 0.3
    S = 160                                                              # px per metre
    W_, H_ = int((hi[0] - lo[0]) * S), int((hi[1] - lo[1]) * S)

    def px(p):
        return (float((p[0] - lo[0]) * S), float((hi[1] - p[1]) * S))
    tiles = []
    for ph in ("centre", "window"):
        im = Image.new("RGB", (W_, H_ + 36), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        dr.polygon([px(p) for p in poly], fill=(236, 233, 226), outline=(90, 90, 90))
        for u in used[1:]:
            a, b = u["box"][0], u["box"][1]
            dr.rectangle([px((a[0], b[1])), px((b[0], a[1]))], fill=(200, 190, 175), outline=(120, 110, 95))
            cx, cy = px(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
            dr.text((cx - 3 * len(u["name"]), cy - 5), f'{u["name"]} {b[2]:.2f} m', fill=(80, 70, 60))
        wo = next(o_ for o_ in json.loads((Path(room_dir) / "clean.json").read_text())["openings"] if o_["kind"] == "window")
        wwl = json.loads((Path(room_dir) / "measured.json").read_text())["walls"][wo["wall"]]
        t = used[0]["window"]
        wa_, wb_ = np.array(wwl["p0"], float), np.array(wwl["p1"], float)
        wd_ = (wb_ - wa_) / np.linalg.norm(wb_ - wa_)
        dr.line([px(wa_ + wd_ * t["t"][0]), px(wa_ + wd_ * t["t"][1])], fill=(60, 120, 220), width=6)
        sel = [r for r in rows if r["phone"] == ph]
        p0 = np.array(sel[0]["phone_uw"])
        for r in sel:
            e = r["clean"].get("az_err")
            col = (40, 160, 60) if e is not None and e < 25 else (235, 150, 30) if e is not None and e < 60 else (210, 40, 40)
            s_ = np.array(r["speaker_uw"])
            if r["clean"].get("az") is not None:
                a = math.radians(r["clean"]["az"])
                q = p0 + r["distance_m"] * np.array([math.cos(a), math.sin(a)])
                dr.line([px(p0), px(q)], fill=col, width=2)
            x, y = px(s_)
            dr.ellipse([x - 5, y - 5, x + 5, y + 5], outline=col, width=2)
        x, y = px(p0)
        dr.rectangle([x - 7, y - 7, x + 7, y + 7], fill=(30, 30, 30))
        c = j["summary"]["clean"]["az_err_deg"]
        dr.text((8, H_ + 4), f"phone ({ph}) at 0.35 m, speakers (circles) 1.55 m; line = heard direction",
                fill=(0, 0, 0))
        dr.text((8, H_ + 18), "green < 25 deg off, orange < 60, red >= 60; blue = open window", fill=(0, 0, 0))
        tiles.append(im)
    sheet = Image.new("RGB", (W_ * 2 + 10, H_ + 36), (255, 255, 255))
    sheet.paste(tiles[0], (0, 0))
    sheet.paste(tiles[1], (W_ + 10, 0))
    sheet.save(out_png)
    print("saved", out_png)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["axes"]:
        sys.exit(0 if axes() else 1)
    if a[:1] == ["figure"] and len(a) > 3:
        figure(a[1], a[2], a[3])
        sys.exit(0)
    if a[:1] == ["run"] and len(a) > 1:
        opt = {k: a[a.index(k) + 1] for k in ("--order", "--seed") if k in a}
        run(a[1], int(opt.get("--order", 3)), int(opt.get("--seed", 0)))
        sys.exit(0)
    raise SystemExit(__doc__)
