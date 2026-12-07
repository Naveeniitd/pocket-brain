#!/usr/bin/env python3
"""Turn a room photo (an HDR panorama) into the light and background files MuJoCo's Filament renderer reads.

  .venv/bin/python sim/make_light.py [panorama.hdr]     default: sim/assets/polyhaven/small_empty_room_1_1k.hdr
  .venv/bin/python sim/make_light.py --check            compare this code's maths with the light file MuJoCo ships

Writes next to the panorama:  <name>_light.ktx  (what lights the scene)  and  <name>_sky.png  (the background, six squares in a row).

The light file is a KTX 1 cube map in the 11/11/10-bit float format, with blurrier copies for rough surfaces and nine numbers
("sh") for the soft overall light. The layout was read from MuJoCo's own `studio/assets/ibl.ktx`; `--check` recomputes that file's
nine numbers from its own picture. The blurred copies are an approximation (one GGX-shaped blur per level), not Filament's exact tool.
Which way is up was measured with one-sided test lights (2026-12-06): the file's +Y lights the scene from MuJoCo's +Z (above), its +X from
+X, its +Z from -Y. `to_world` turns the file's directions into the simulator's, so the room's ceiling ends up above the desk.
"""
import os
import struct
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE, LEVELS = 256, 5
# Per-band factors found by --check against MuJoCo's own file (the windowing its maker applies): band 0, 1, 2
WINDOW = (1.0, 0.961, 0.851)


def face_dirs(n):
    """Unit directions of the six cube faces in OpenGL order (+X -X +Y -Y +Z -Z), and each texel's solid-angle weight."""
    s = (np.arange(n) + 0.5) / n * 2 - 1
    S, T = np.meshgrid(s, s)
    one = np.ones_like(S)
    raw = [(one, -T, -S), (-one, -T, S), (S, one, T), (S, -one, -T), (S, -T, one), (-S, -T, -one)]
    d = np.array([np.stack(f, -1) for f in raw])
    r = np.linalg.norm(d, axis=-1, keepdims=True)
    return d / r, (1 / r[..., 0] ** 3)


def to_world(d):
    """A direction of the light file (Y up) as a direction in the simulator's world (Z up)."""
    return np.stack([d[..., 0], -d[..., 2], d[..., 1]], -1)


def sh9(faces):
    """The nine numbers Filament expects: light from all sides, already scaled so a shader only multiplies by x, y, z terms."""
    d, w = face_dirs(faces.shape[1])
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    one = np.ones_like(x)
    basis = [one, y, z, x, y * x, y * z, 3 * z * z - 1, z * x, x * x - y * y]
    k1, k2 = 0.488603 ** 2 * 2 / 3, 0.25
    scale = [0.282095 ** 2, k1, k1, k1, 1.092548 ** 2 * k2, 1.092548 ** 2 * k2, 0.315392 ** 2 * k2, 1.092548 ** 2 * k2,
             0.546274 ** 2 * k2]
    band = [0, 1, 1, 1, 2, 2, 2, 2, 2]
    out = [(faces * (b * w)[..., None]).sum((0, 1, 2)) * s * WINDOW[l] for b, s, l in zip(basis, scale, band)]
    return np.array(out) * 4 * np.pi / w.sum()


def unpack(u):
    def part(m, e, bits):
        return np.where(e == 0, m / (1 << bits) * 2.0 ** -14, (1 + m / (1 << bits)) * 2.0 ** (e.astype(float) - 15))
    return np.stack([part(u & 0x3F, (u >> 6) & 0x1F, 6), part((u >> 11) & 0x3F, (u >> 17) & 0x1F, 6),
                     part((u >> 22) & 0x1F, (u >> 27) & 0x1F, 5)], -1)


def pack(rgb):
    def part(v, bits):
        v = np.clip(v, 2.0 ** -14, 65000.0)
        e = np.floor(np.log2(v))
        m = np.round((v / 2.0 ** e - 1) * (1 << bits))
        e = np.where(m == (1 << bits), e + 1, e)
        m = np.where(m == (1 << bits), 0, m)
        return (e + 15).astype(np.uint32), m.astype(np.uint32)
    (er, mr), (eg, mg), (eb, mb) = part(rgb[..., 0], 6), part(rgb[..., 1], 6), part(rgb[..., 2], 5)
    return (mr | (er << 6) | (mg << 11) | (eg << 17) | (mb << 22) | (eb << 27)).astype("<u4")


def read_ktx(path):
    b = open(path, "rb").read()
    h = struct.unpack("<13I", b[12:64])
    n, text = h[6], b[64 + 4:64 + h[12]]
    sh = np.array([[float(v) for v in line.split()] for line in text.split(b"\0", 1)[1].decode().strip("\0 \n").split("\n")])
    off = 64 + h[12] + 4
    faces = np.array([unpack(np.frombuffer(b[off + f * n * n * 4:off + (f + 1) * n * n * 4], dtype="<u4").reshape(n, n))
                      for f in range(6)])
    return faces, sh


def write_ktx(path, levels, sh):
    text = b"sh\0" + "\n".join(" ".join(f"{v:.6g}" for v in row) for row in sh).encode() + b"\n\0"
    kv = struct.pack("<I", len(text)) + text + b"\0" * (-len(text) % 4)
    n = levels[0].shape[1]
    out = bytes([0xAB, 0x4B, 0x54, 0x58, 0x20, 0x31, 0x31, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A])
    out += struct.pack("<13I", 0x04030201, 0x8C3A, 1, 0x1907, 0x8C3A, 0x8C3A, n, n, 0, 0, 6, len(levels), len(kv)) + kv
    for faces in levels:
        m = faces.shape[1]
        out += struct.pack("<I", m * m * 4) + b"".join(pack(f).tobytes() for f in faces)
    open(path, "wb").write(out)


def look_up(pano, d):
    """Colour of the panorama in directions d (world Z up; the panorama's middle row is the horizon)."""
    h, w = pano.shape[:2]
    u = (np.arctan2(d[..., 1], d[..., 0]) / (2 * np.pi) + 0.5) * w - 0.5
    v = np.arccos(np.clip(d[..., 2], -1, 1)) / np.pi * h - 0.5
    return cv2.remap(pano, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def blurred(pano, n, rough):
    """The room as a surface of this roughness mirrors it: every direction averaged with a GGX-shaped weight."""
    small = cv2.resize(pano, (128, 64), interpolation=cv2.INTER_AREA)
    lat = (np.arange(64) + 0.5) / 64 * np.pi
    lon = (np.arange(128) + 0.5) / 128 * 2 * np.pi - np.pi
    LON, LAT = np.meshgrid(lon, lat)
    src = np.stack([np.sin(LAT) * np.cos(LON), np.sin(LAT) * np.sin(LON), np.cos(LAT)], -1).reshape(-1, 3)
    area = np.sin(LAT).reshape(-1)
    colour = small.reshape(-1, 3).astype(np.float64)
    d, _ = face_dirs(n)
    a2 = (rough * rough) ** 2
    out = np.empty((6, n, n, 3))
    for f in range(6):
        nl = np.clip(to_world(d[f]).reshape(-1, 3) @ src.T, 0, 1)
        nh2 = (1 + nl) / 2
        weight = nl * area * a2 / (nh2 * (a2 - 1) + 1) ** 2
        out[f] = ((weight @ colour) / weight.sum(1, keepdims=True)).reshape(n, n, 3)
    return out


def make(path):
    pano = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB).astype(np.float32)
    stem = os.path.splitext(path)[0]
    d, _ = face_dirs(SIZE)
    sharp = np.array([look_up(pano, to_world(d[f]).astype(np.float32)) for f in range(6)]).astype(np.float64)
    levels = [sharp]
    for i in range(1, LEVELS):
        n = SIZE >> i
        rough = 1 - np.sqrt(1 - i / (LEVELS - 1))           # inverse of Filament's roughness -> level rule
        if rough * rough < 0.05:                            # the blur is narrower than a texel: plain shrink
            levels.append(np.array([cv2.resize(f, (n, n), interpolation=cv2.INTER_AREA) for f in sharp]))
        else:
            levels.append(blurred(pano, n, rough))
    sh = sh9(sharp)
    write_ktx(stem + "_light.ktx", levels, sh)
    # background for the classic "skybox" slot: tone-mapped to 8 bits, six squares in a row (right left up down front back)
    shown = np.clip((sharp / (1 + sharp)) ** (1 / 2.2) * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(stem + "_sky.png", cv2.cvtColor(np.concatenate(list(shown), 1), cv2.COLOR_RGB2BGR))
    print(f"{stem}_light.ktx  {SIZE} px, {LEVELS} levels; mean light {sh[0].round(3)}; brightest texel {sharp.max():.0f}")
    print(f"{stem}_sky.png")


def check():
    import mujoco
    faces, sh = read_ktx(os.path.join(os.path.dirname(mujoco.__file__), "studio", "assets", "ibl.ktx"))
    mine = sh9(faces)
    worst = np.abs(mine - sh).max()
    again = unpack(pack(faces[0]))
    print(f"nine light numbers recomputed from MuJoCo's own file: largest difference {worst:.4f} (values up to {np.abs(sh).max():.2f})")
    print(f"number packing, there and back: largest relative error {np.abs(again / faces[0] - 1).max():.4f}")
    sys.exit(0 if worst < 0.01 else 1)


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    make(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "assets", "polyhaven", "small_empty_room_1_1k.hdr"))
