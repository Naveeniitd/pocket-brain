#!/usr/bin/env python3
"""Checks of sim/voice_dir.py on SYNTHETIC sound (image-source shoebox room, speech-like test signal). Fails (exit 1) when:
  - without walls or noise, any of 16 directions around the phone is found more than 3 deg off (azimuth), or 5 deg (elevation);
  - in a room the size of the scanned one (RT60 0.4 s, noise 20 dB below the speech), the median azimuth error over 16
    directions exceeds 20 deg (a regression bound for the code, not a claim about the phone);
  - calibration does not recover each of the 24 axis rotations from two directions;
  - the axis chain FOA -> phone camera -> room gives a wrong direction for a phone standing upright;
  - the place estimate misses a speaker whose direction is known exactly by more than 0.3 m.
    .venv/bin/python sim/test_voice_dir.py [--say]   (--say: also macOS `say` speech, printed only)
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voice_dir as vd

RATE = 16000
ROOM = (3.75, 4.2, 3.1)
MIC = np.array([1.6, 1.9, 0.8])
fails = []


def check(ok, what):
    print(("pass  " if ok else "FAIL  ") + what)
    if not ok:
        fails.append(what)


def ring(sig, rt60, snr, label):
    errs, el_errs = [], []
    for k, az in enumerate(np.arange(-180, 180, 22.5)):
        d = 1.0 + (k % 4) * 0.5
        src = MIC + np.array([d * np.cos(np.radians(az)), d * np.sin(np.radians(az)), 0.75])
        src = np.clip(src, 0.2, np.array(ROOM) - 0.2)
        true_az, true_el = vd.az_el(src - MIC)
        foa = vd.simulate(sig, RATE, src, MIC, ROOM, rt60=rt60, snr_db=snr, order=8, seed=k)
        r = vd.direction(foa, RATE)
        if r is None:
            errs.append(180.0)
            el_errs.append(90.0)
            continue
        errs.append(abs((r["az"] - true_az + 180) % 360 - 180))
        el_errs.append(abs(r["el"] - true_el))
    e = np.array(errs)
    print(f"      {label}: azimuth error median {np.median(e):.1f} deg, worst {e.max():.1f}, n {len(e)}; "
          f"elevation median {np.median(el_errs):.1f} deg")
    return e, np.array(el_errs)


sig = vd.speechlike(RATE)
e, el = ring(sig, 0.0, None, "synthetic, no walls, no noise")
check(e.max() <= 3.0 and el.max() <= 5.0, "free field: every direction within 3 deg (azimuth) and 5 deg (elevation)")
e, el = ring(sig, 0.4, 20, "synthetic room 3.75 x 4.2 x 3.1 m, RT60 0.4 s, SNR 20 dB")
check(np.median(e) <= 20.0, "reverberant room: median azimuth error <= 20 deg")

rng = np.random.default_rng(3)
ok = True
for i, R in enumerate(vd.ROTATIONS):
    pairs = []
    for v in ([0.9, 0.3, 0.3], [0.2, -0.95, 0.25]):
        v = np.array(v) / np.linalg.norm(v)
        pairs.append((v + rng.normal(0, 0.05, 3), R @ v))
    best, err, second = vd.calibrate(pairs)
    ok &= best == i
check(ok, "calibration recovers all 24 axis rotations from two noisy directions")

# phone upright (portrait), back camera looking along ARKit -z: camera x = world -y, camera y = world +x, camera z = world +z
T = np.eye(4)
T[:3, :3] = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
front = vd.room_vec([1, 0, 0], vd.R_H0, T)
left = vd.room_vec([0, 1, 0], vd.R_H0, T)
up = vd.room_vec([0, 0, 1], vd.R_H0, T)
check(np.allclose(front, [0, 1, 0]) and np.allclose(left, [-1, 0, 0]) and np.allclose(up, [0, 0, 1]),
      "axis chain: front -> where the camera looks (room +y), left -> room -x, up -> up")

xs, ys = np.meshgrid(np.arange(0, 3.75, 0.05), np.arange(0, 4.2, 0.05))
cells = np.stack([xs.ravel(), ys.ravel()], 1)
phone = np.array([1.6, 1.9, 0.8])
person = np.array([2.9, 3.2])
az, elv = vd.az_el(np.array([person[0] - phone[0], person[1] - phone[1], 1.55 - phone[2]]))
post, best, r50 = vd.place(phone, az, elv, cells)
miss = float(np.hypot(best[0] - person[0], best[1] - person[1]))
print(f"      place with exact az/el: best point {miss:.2f} m from the speaker, half the probability within {r50:.2f} m")
check(miss <= 0.3, "place: exact direction -> best point within 0.3 m")

if "--say" in sys.argv and shutil.which("say"):
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "s.wav"
        subprocess.run(["say", "-o", str(wav), "--data-format=LEI16@16000", "Where am I? Can you tell me where I am standing?"],
                       check=True)
        import wave
        with wave.open(str(wav)) as w:
            speech = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float) / 32768
        ring(speech, 0.0, None, "macOS say speech, no walls")
        ring(speech, 0.4, 20, "macOS say speech, room RT60 0.4 s, SNR 20 dB")
        ring(speech, 0.7, 10, "macOS say speech, room RT60 0.7 s, SNR 10 dB")

print(f"{len(fails)} failed")
sys.exit(1 if fails else 0)
