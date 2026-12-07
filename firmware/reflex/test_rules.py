#!/usr/bin/env python3
"""The reflex rules checked one by one, without a simulator or a board (runs on every push, .github/workflows/check.yml).

  python3 firmware/reflex/test_rules.py

Compiles reflex.c with the Mac's or the server's C compiler and calls it. Exit code 1 if any rule is broken.
The test with the simulated robot and sensors is sim/test_reflex.py.
"""
import ctypes
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
lib_file = os.path.join(tempfile.mkdtemp(), "libreflex.so")
subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror", "-o", lib_file, os.path.join(HERE, "reflex.c")], check=True)
lib = ctypes.CDLL(lib_file)
lib.reflex_apply.restype = ctypes.c_uint8


class Config(ctypes.Structure):
    _fields_ = [("desk_mm", ctypes.c_uint16), ("drop_mm", ctypes.c_uint16), ("stale_ms", ctypes.c_uint16),
                ("link_ms", ctypes.c_uint16), ("clear_count", ctypes.c_uint8)]


class State(ctypes.Structure):
    _fields_ = [("blocked", ctypes.c_uint8 * 4), ("good", ctypes.c_uint8 * 4), ("seen", ctypes.c_uint8 * 4),
                ("reading_ms", ctypes.c_uint32 * 4), ("commanded", ctypes.c_uint8), ("command_ms", ctypes.c_uint32)]


CONFIG = Config(desk_mm=20, drop_mm=15, stale_ms=100, link_ms=200, clear_count=3)
FL, FR, RL, RR = range(4)
DESK, EDGE, NOTHING = 20, 60, 0xFFFF
failed = []


def run(readings, left, right, now=100, command_at=100, last_reading_at=None):
    """Three rounds of the given readings (mm per sensor; None = that sensor is silent), then one wheel command."""
    s = State()
    lib.reflex_init(ctypes.byref(s))
    for k in range(3):
        for i, mm in enumerate(readings):
            if mm is not None:
                lib.reflex_reading(ctypes.byref(s), ctypes.byref(CONFIG), i, mm, (last_reading_at if last_reading_at is not None else now) - 30 * (2 - k))
    if command_at is not None:
        lib.reflex_command(ctypes.byref(s), command_at)
    l, r = ctypes.c_float(left), ctypes.c_float(right)
    why = lib.reflex_apply(ctypes.byref(s), ctypes.byref(CONFIG), now, ctypes.byref(l), ctypes.byref(r))
    return round(l.value, 3), round(r.value, 3), why


def check(name, got, want):
    ok = got[:2] == want
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": wheels {got[:2]}, wanted {want} (reason bits {got[2]})"))
    if not ok:
        failed.append(name)


ALL = [DESK] * 4
check("desk under all four: forward passes", run(ALL, 5, 5), (5, 5))
check("desk under all four: backward passes", run(ALL, -5, -5), (-5, -5))
check("desk under all four: spin passes", run(ALL, -3, 3), (-3, 3))
check("edge front-left: forward stops", run([EDGE, DESK, DESK, DESK], 5, 5), (0, 0))
check("edge front-left: backward passes", run([EDGE, DESK, DESK, DESK], -5, -5), (-5, -5))
check("edge front-left: turn left stops", run([EDGE, DESK, DESK, DESK], -3, 3), (0, 0))
check("edge front-left: turn right passes", run([EDGE, DESK, DESK, DESK], 3, -3), (3, -3))
check("edge front-right: turn right stops", run([DESK, EDGE, DESK, DESK], 3, -3), (0, 0))
check("edge front-right: forward arc becomes nothing forward", run([DESK, EDGE, DESK, DESK], 6, 4), (0, 0))
check("edge rear-left: backward stops", run([DESK, DESK, EDGE, DESK], -5, -5), (0, 0))
check("edge rear-left: forward passes", run([DESK, DESK, EDGE, DESK], 5, 5), (5, 5))
check("edge rear-left: turn left stops (it drives the left wheel backward)", run([DESK, DESK, EDGE, DESK], -3, 3), (0, 0))
check("edge rear-right: turn right stops", run([DESK, DESK, DESK, EDGE], 3, -3), (0, 0))
check("edge rear-right: turn left passes", run([DESK, DESK, DESK, EDGE], -3, 3), (-3, 3))
check("sensor sees nothing in range: counts as edge", run([NOTHING, DESK, DESK, DESK], 5, 5), (0, 0))
check("a sensor that never reported: counts as edge", run([DESK, None, DESK, DESK], 5, 5), (0, 0))
check("readings too old: counts as edge", run(ALL, 5, 5, now=400, command_at=400, last_reading_at=100), (0, 0))
check("no command yet: wheels stop", run(ALL, 5, 5, command_at=None), (0, 0))
check("last command 250 ms ago: wheels stop", run(ALL, 5, 5, now=350, command_at=100, last_reading_at=350), (0, 0))
check("last command 150 ms ago: passes", run(ALL, 5, 5, now=250, command_at=100, last_reading_at=250), (5, 5))

# one good reading after an edge is not enough to let go; three are
s = State()
lib.reflex_init(ctypes.byref(s))
for t in (10, 40, 70):
    for i in range(4):
        lib.reflex_reading(ctypes.byref(s), ctypes.byref(CONFIG), i, DESK, t)
lib.reflex_reading(ctypes.byref(s), ctypes.byref(CONFIG), FL, EDGE, 100)
steps = []
for t in (130, 160, 190):
    for i in range(4):
        lib.reflex_reading(ctypes.byref(s), ctypes.byref(CONFIG), i, DESK, t)
    lib.reflex_command(ctypes.byref(s), t)
    l, r = ctypes.c_float(5), ctypes.c_float(5)
    lib.reflex_apply(ctypes.byref(s), ctypes.byref(CONFIG), t, ctypes.byref(l), ctypes.byref(r))
    steps.append(l.value)
ok = steps == [0.0, 0.0, 5.0]
print(("ok   " if ok else "FAIL ") + f"after an edge: blocked for two good readings, free at the third (got {steps})")
if not ok:
    failed.append("let go after three good readings")

print(f"{'FAILED: ' + str(len(failed)) if failed else 'all rules hold'}")
sys.exit(1 if failed else 0)
