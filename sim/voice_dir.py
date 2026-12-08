"""Where a voice comes from, heard with four-channel first-order ambisonics (FOA), and where the speaker stands.

FOA as the iPhone delivers it (kAudioChannelLayoutTag_HOA_ACN_SN3D | 4): channel order ACN (W, Y, Z, X), SN3D gains. A plane
wave from the unit direction u = (x front, y left, z up) of the FOA frame gives W = s, X = s*ux, Y = s*uy, Z = s*uz.

  direction(foa, rate)      -> {"az", "el", "vec", "conf", "psi", "bins"} or None (no usable sound)
      Short-time intensity vectors I = Re(conj(W) * (X, Y, Z)) per time-frequency bin (the DirAC / Tervo 2009 estimate).
      Bins F_LO..F_HI Hz in frames with energy >= the quiet floor + 6 dB, kept where the bin's energy rises by ONSET_DB over
      the 3 frames before (onsets: the direct sound arrives before its echoes) and the diffuseness psi = 1 - |<I>| / <E> (over
      SMOOTH frames) is below PSI_MAX, weighted by energy. (Settings chosen on synthetic rooms only, before any phone data:
      onset 3 dB + psi < 0.7 cut the 90th-percentile error from 18 to 11 deg at RT60 0.4 s and from 57 to 18 deg at 0.7 s.) Azimuth = peak of the
      smoothed azimuth histogram, refined by the weighted circular mean near it; elevation = weighted median near the peak.
  simulate(signal, rate, src, mic, room, rt60)   -> FOA, an image-source shoebox room (each image a plane wave): the check
      that the estimator finds a known direction. Synthetic, labelled so wherever a number from it is shown.
  ROTATIONS, calibrate(pairs)  the 24 axis-aligned rotations; picks the one that best turns FOA directions into true directions
      (Apple does not document which way the FOA axes point on the phone).
  place(...)  posterior over floor cells from azimuth + elevation and a mouth-height prior -> best point and spread.
  R_H0  first guess FOA -> ARKit camera axes for an upright phone: front = where the back camera looks, left, up.
"""
import itertools

import numpy as np

F_LO, F_HI = 300.0, 3000.0
PSI_MAX = 0.7
ONSET_DB = 3.0       # keep only bins whose energy rose this much over the 3 frames before (direct sound comes first)
SMOOTH = 5            # frames averaged for the diffuseness
N_FFT, HOP = 512, 256
C_SOUND = 343.0

# FOA (x front, y left, z up) -> ARKit camera axes (x right, y up, z towards the viewer, in the sensor's landscape frame),
# for a phone held upright in portrait: front = -z_cam, left = -y_cam, up = -x_cam (columns = FOA axes in camera axes)
R_H0 = np.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]], dtype=float)


def stft(x, n=N_FFT, hop=HOP):
    """x (samples, channels) -> (frames, n/2+1, channels)."""
    w = np.hanning(n + 1)[:-1]
    frames = 1 + (len(x) - n) // hop
    if frames < 1:
        return np.zeros((0, n // 2 + 1, x.shape[1]), complex)
    idx = np.arange(n)[None, :] + hop * np.arange(frames)[:, None]
    return np.fft.rfft(x[idx] * w[None, :, None], axis=1)


def _smooth(a, k):
    if k <= 1 or len(a) < k:
        return a
    c = np.cumsum(np.concatenate([np.zeros((1,) + a.shape[1:]), a]), axis=0)
    out = (c[k:] - c[:-k]) / k
    pad = k // 2
    return np.concatenate([np.repeat(out[:1], pad, 0), out, np.repeat(out[-1:], len(a) - len(out) - pad, 0)])


def direction(foa, rate, f_lo=F_LO, f_hi=F_HI, psi_max=PSI_MAX, smooth=SMOOTH, quiet_db=6.0, onset_db=ONSET_DB):
    """FOA samples (n, 4) in ACN order -> the main direction of arrival, in the FOA frame (degrees), or None."""
    foa = np.asarray(foa, float)
    S = stft(foa)
    if len(S) < 2:
        return None
    f = np.fft.rfftfreq(N_FFT, 1.0 / rate)
    S = S[:, (f >= f_lo) & (f <= f_hi), :]
    W, Y, Z, X = S[..., 0], S[..., 1], S[..., 2], S[..., 3]
    I = np.stack([np.real(np.conj(W) * X), np.real(np.conj(W) * Y), np.real(np.conj(W) * Z)], -1)
    E = 0.5 * (np.abs(W) ** 2 + np.abs(X) ** 2 + np.abs(Y) ** 2 + np.abs(Z) ** 2)
    Is, Es = _smooth(I, smooth), _smooth(E, smooth)
    psi = 1.0 - np.linalg.norm(Is, axis=-1) / np.maximum(Es, 1e-20)
    frame_e = E.sum(1)
    loud = frame_e >= np.percentile(frame_e, 20) * 10 ** (quiet_db / 10)
    if loud.sum() < 3:                                                   # steady sound, no quiet part: take the louder half
        loud = frame_e >= np.median(frame_e)
    keep = loud[:, None] & (psi < psi_max)
    if onset_db is not None:                                             # only where a bin's energy rises: direct sound first
        before = np.concatenate([np.repeat(E[:1], 3, 0), E[:-1]])
        prev = (before[:-2] + before[1:-1] + before[2:]) / 3
        prev = np.concatenate([np.repeat(prev[:1], len(E) - len(prev), 0), prev])
        keep &= E > prev * 10 ** (onset_db / 10)
    if keep.sum() < 8:
        return None
    v, w, p = Is[keep], Es[keep], psi[keep]
    az = np.arctan2(v[:, 1], v[:, 0])
    el = np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1]))
    hist, _ = np.histogram(az, bins=72, range=(-np.pi, np.pi), weights=w)
    kern = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)                  # sigma 2 bins = 10 deg
    sm = np.real(np.fft.ifft(np.fft.fft(hist) * np.fft.fft(np.roll(np.pad(kern, (0, 72 - 13)), -6))))
    peak = -np.pi + (np.argmax(sm) + 0.5) * (2 * np.pi / 72)
    near = np.abs(np.angle(np.exp(1j * (az - peak)))) < np.radians(25)
    if near.sum() == 0:
        return None
    a = float(np.angle(np.sum(w[near] * np.exp(1j * az[near]))))
    order = np.argsort(el[near])
    cw = np.cumsum(w[near][order])
    e = float(el[near][order][np.searchsorted(cw, cw[-1] / 2)])
    vec = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return {"az": float(np.degrees(a)), "el": float(np.degrees(e)), "vec": vec.tolist(),
            "conf": float(w[near].sum() / w.sum()), "psi": float(np.average(p, weights=w)), "bins": int(keep.sum())}


# ---------- synthetic room (for checking the estimator; labelled synthetic) ----------

def simulate(signal, rate, src, mic, room, rt60=0.0, order=10, snr_db=None, yaw_deg=0.0, seed=0, rot=None):
    """FOA heard at `mic` from `signal` played at `src`, in a shoebox room (lx, ly, lz) with walls set for `rt60` (Sabine;
    0 = no walls). The FOA frame is the room frame turned by yaw_deg about z (x front), or `rot` (3x3: room vector -> FOA vector). Each image source is a plane wave from
    its direction (far-field), delayed to the nearest sample (the same delay on all four channels, so directions stay exact)."""
    src, mic, room = (np.asarray(v, float) for v in (src, mic, room))
    if rt60 > 0:
        vol, surf = np.prod(room), 2 * (room[0] * room[1] + room[0] * room[2] + room[1] * room[2])
        alpha = min(0.99, 0.161 * vol / (surf * rt60))
        beta = np.sqrt(1 - alpha)
        rng = np.arange(-order, order + 1)
    else:
        beta, rng = 0.0, np.array([0])
    imgs, gains = [], []
    for n in itertools.product(rng, rng, rng):
        n = np.array(n)
        for q in itertools.product((0, 1), repeat=3):
            q = np.array(q)
            if rt60 <= 0 and (q.any() or n.any()):
                continue
            pos = (1 - 2 * q) * src + 2 * n * room
            refl = np.abs(n - q).sum() + np.abs(n).sum()
            if np.abs(n).sum() + q.sum() > order and rt60 > 0:
                continue
            imgs.append(pos)
            gains.append(beta ** refl if refl else 1.0)
    imgs, gains = np.array(imgs), np.array(gains)
    d = np.linalg.norm(imgs - mic, axis=1)
    u = (imgs - mic) / d[:, None]
    c, s = np.cos(np.radians(-yaw_deg)), np.sin(np.radians(-yaw_deg))
    u = u @ (np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) if rot is None else np.asarray(rot, float)).T   # room -> FOA frame
    delay = np.round(d / C_SOUND * rate).astype(int)
    delay -= delay.min()
    L = delay.max() + 1
    h = np.zeros((L, 4))
    g = gains / d
    for k, col in enumerate([None, 1, 2, 0]):                           # ACN: W, Y(left), Z(up), X(front)
        np.add.at(h[:, k], delay, g * (1.0 if col is None else u[:, col]))
    n = int(len(signal) + L - 1)
    nf = 1 << (n - 1).bit_length()
    out = np.real(np.fft.irfft(np.fft.rfft(signal, nf)[:, None] * np.fft.rfft(h, nf, axis=0), nf, axis=0))[:n]
    if snr_db is not None:
        rng_ = np.random.default_rng(seed)
        p = np.mean(out[:, 0] ** 2)
        sigma = np.sqrt(p / 10 ** (snr_db / 10))
        noise = rng_.standard_normal(out.shape) * sigma
        noise[:, 1:] /= np.sqrt(3)                                       # diffuse field: each dipole a third of the omni power
        out = out + noise
    return out


def speechlike(rate, seconds=2.5, seed=1):
    """A deterministic speech-like test signal (synthetic): voiced syllables on a 100-180 Hz pitch with formant-like
    resonances and short pauses. Used where no recorded speech is at hand (CI)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(rate * seconds)) / rate
    out = np.zeros_like(t)
    pos = 0.0
    while pos < seconds - 0.25:
        dur = rng.uniform(0.12, 0.3)
        m = (t >= pos) & (t < pos + dur)
        f0 = rng.uniform(100, 180)
        tt = t[m] - pos
        env = np.sin(np.pi * tt / dur) ** 2
        syl = sum(np.sin(2 * np.pi * f0 * k * tt) / k for k in range(1, 25) if f0 * k < rate / 2)
        for fm in rng.uniform([500, 1200, 2400], [800, 2000, 3200]):     # three formants as narrow boosts
            syl = syl + 3 * np.sin(2 * np.pi * fm * tt) * np.exp(-((f0 * np.round(fm / f0) - fm) / 150) ** 2)
        out[m] += env * syl
        pos += dur + rng.uniform(0.03, 0.15)
    return out / np.max(np.abs(out))


# ---------- axes and calibration ----------

def _rotations():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                R[p, i] = s
            if np.linalg.det(R) > 0:
                out.append(R)
    return out


ROTATIONS = _rotations()            # 24 matrices: FOA axes (columns) in phone camera axes


def angle_deg(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def calibrate(pairs):
    """pairs [(vec in FOA frame, true vec in camera frame)] -> (index of the best of ROTATIONS, its mean error, second best's)."""
    errs = [np.mean([angle_deg(R @ np.asarray(v), t) for v, t in pairs]) for R in ROTATIONS]
    order = np.argsort(errs)
    return int(order[0]), float(errs[order[0]]), float(errs[order[1]])


def room_vec(v_foa, R_foa_cam, cam_transform):
    """FOA direction -> room-copy direction (x, y on the floor, z up). cam_transform: ARKit 4x4 camera-to-world."""
    v_world = np.asarray(cam_transform)[:3, :3] @ (R_foa_cam @ np.asarray(v_foa, float))
    return np.array([v_world[0], -v_world[2], v_world[1]])               # ARKit (x, y up, z) -> room (x, -z, y)


def az_el(v):
    v = np.asarray(v, float)
    return float(np.degrees(np.arctan2(v[1], v[0]))), float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1]))))


# ---------- where the speaker stands ----------

MOUTH = ((1.55, 0.12, 0.6), (1.15, 0.12, 0.4))   # (height m, spread m, share): standing, sitting


def place(phone, az_deg, el_deg, cells, sigma_az=20.0, sigma_el=12.0, min_d=0.4, use_el=True):
    """phone (x, y, z) in the room frame; az/el of the voice in the room frame; cells (n, 2) floor points.
    -> (posterior (n,), best (x, y), radius holding half the probability around the best point)."""
    cells = np.asarray(cells, float)
    dx, dy = cells[:, 0] - phone[0], cells[:, 1] - phone[1]
    d = np.hypot(dx, dy)
    k = 1.0 / np.radians(sigma_az) ** 2
    like = np.exp(k * (np.cos(np.arctan2(dy, dx) - np.radians(az_deg)) - 1))
    if use_el:
        el_like = np.zeros_like(d)
        for h, sh, share in MOUTH:
            pred = np.degrees(np.arctan2(h - phone[2], d))
            spread = np.hypot(sigma_el, np.degrees(sh / np.maximum(d, 0.3)))
            el_like += share * np.exp(-0.5 * ((el_deg - pred) / spread) ** 2) / spread
        like = like * el_like
    like[d < min_d] = 0
    if like.sum() <= 0:
        return like, (float(phone[0]), float(phone[1])), float("nan")
    post = like / like.sum()
    best = cells[np.argmax(post)]
    dist = np.hypot(cells[:, 0] - best[0], cells[:, 1] - best[1])
    order = np.argsort(dist)
    r50 = float(dist[order][np.searchsorted(np.cumsum(post[order]), 0.5)])
    return post, (float(best[0]), float(best[1])), r50
