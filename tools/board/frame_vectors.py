#!/usr/bin/env python3
"""Test lines for tools/board/frame_check.swift, made by the board's C code (seed 3). Used by tools/board/check_frames.sh."""
import ctypes
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "firmware", "board"))
from boardlib import Parser, lib

rng = random.Random(3)
h = lambda b: bytes(b).hex() or "-"


def c_frame(kind, payload):
    out = (ctypes.c_uint8 * 40)()
    n = lib.link_frame(out, kind, (ctypes.c_uint8 * len(payload))(*payload), len(payload))
    return bytes(out[:n])


for _ in range(2000):
    payload = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 33)))
    kind = rng.randrange(256)
    print("make", kind, h(payload), h(c_frame(kind, payload)))
for _ in range(500):                                   # streams of frames, some damaged, with noise between them
    stream = bytearray()
    for _ in range(rng.randrange(1, 12)):
        f = bytearray(c_frame(rng.randrange(256), bytes(rng.randrange(256) for _ in range(rng.randrange(0, 33)))))
        if rng.random() < 0.2:
            f[rng.randrange(len(f))] ^= 1 << rng.randrange(8)
        stream += f + bytes(rng.randrange(256) for _ in range(rng.choice([0, 0, 2, 7])))
    parser = Parser()
    lib.link_reset(ctypes.byref(parser))
    got = bytearray()
    for byte in stream:
        if lib.link_byte(ctypes.byref(parser), byte):
            got += bytes([parser.type]) + bytes(parser.payload[:parser.length])
    print("parse", h(stream), parser.good, parser.bad, h(got))
