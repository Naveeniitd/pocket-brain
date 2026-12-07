#!/usr/bin/env python3
"""The motor board's command link and 10 ms loop, checked without hardware or simulator (runs on every push).

  python3 firmware/board/test_board.py

Seed 3. Exit code 1 on a miss. The same loop with the simulated robot as its body: sim/test_board.py.
"""
import ctypes
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boardlib import ALIVE, DRIVE, PING, FAMILIES, LINK_LOST, RANGES, Parser, Rig, crc8, drive_frame, frame, lib, servo_frame

failed = []


def claim(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name + ": " + detail)
    if not ok:
        failed.append(name)


rng = random.Random(3)

# ---- the check byte: the C version against the second version in boardlib ----
same = 0
for _ in range(2000):
    data = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 34)))
    crc = 0
    for byte in data:
        crc = lib.link_crc(crc, byte)
    same += crc == crc8(data)
claim("check byte", same == 2000, f"{same} of 2000 random messages give the same check byte in both versions")

# ---- parser: damaged frames and random bytes in between ----
parser = Parser()
lib.link_reset(ctypes.byref(parser))
intact = intact_accepted = damaged = damaged_accepted = other = 0
for n in range(20000):
    payload = bytes(rng.randrange(256) for _ in range(rng.choice([0, 4, 4, 4, 8, 17])))
    good = frame(rng.choice([DRIVE, ALIVE, 0x02, 0x03]), payload)
    sent = bytearray(good)
    hurt = rng.random() < 0.05
    if hurt:
        sent[rng.randrange(len(sent))] ^= 1 << rng.randrange(8)
    before = parser.good
    for byte in sent:
        if lib.link_byte(ctypes.byref(parser), byte):
            got = bytes([0xA5, parser.type, parser.length]) + bytes(parser.payload[:parser.length])
            if hurt:
                damaged_accepted += 1
            elif got != good[:-1]:
                other += 1
    intact += not hurt
    damaged += hurt
    intact_accepted += (not hurt) and parser.good == before + 1
    for _ in range(rng.choice([0, 0, 0, 3, 9])):                       # line noise between frames (never the start byte twice in a row)
        if lib.link_byte(ctypes.byref(parser), rng.choice([b for b in range(256) if b != 0xA5])):
            other += 1
share = intact_accepted / intact
claim("parser", damaged_accepted == 0 and other == 0 and share >= 0.99,
      f"{damaged_accepted} of {damaged} damaged frames accepted; {intact_accepted} of {intact} intact frames accepted ({share:.1%}); {other} frames made of noise")

# ---- loop: speed cap, link loss, wrong-shape frames ----
DESK = [20, 20, 20, 20]


def settled(rig, now=0):
    for t in range(now, now + 100, 30):
        rig.sensors(DESK, t)
    return now + 100


rig = Rig()
now = settled(rig)
rig.feed(drive_frame(450, -450), now)
rig.tick(now)
capped = rig.wheels[-1] == (260.0, -260.0)
rig.feed(drive_frame(100, 100), now + 10)
for t in range(now + 10, now + 400, 10):
    rig.sensors(DESK, t)
    rig.tick(t)
lost_at = next((k for k, w in enumerate(rig.wheels[1:]) if w == (0.0, 0.0)), None)
rig.feed(frame(ALIVE), now + 400)
rig.sensors(DESK, now + 400)
rig.tick(now + 400)
stays = rig.wheels[-1] == (0.0, 0.0)
rig.feed(frame(DRIVE, b"\x64\x00\x64"), now + 410)                     # a drive frame one byte short, with a correct check byte
rig.tick(now + 610)
ignored = rig.wheels[-1] == (0.0, 0.0) and rig.board.reasons & LINK_LOST
claim("loop", capped and lost_at is not None and 19 <= lost_at <= 21 and stays and bool(ignored),
      f"450 mm/s asked gives {rig.wheels[0]} (cap 260); wheels stopped {None if lost_at is None else (lost_at + 1) * 10} ms after the last frame; "
      f"an old command does not restart when the link returns: {stays}; a frame of the wrong shape is ignored: {bool(ignored)}")

# ---- servo goals through the loop ----
rig = Rig()
missing = lib.board_start_servos(ctypes.byref(rig.board))
ids = list(FAMILIES)
equal = asked_outside = 0
for n in range(300):
    k = rng.randrange(7)
    low, high = RANGES[FAMILIES[ids[k]]]
    want = rng.choice([low - rng.randint(1, 3000), high + rng.randint(1, 3000)]) if rng.random() < 1 / 3 else rng.randint(low, high)
    asked_outside += not low <= want <= high
    rig.bus.goals.clear()
    rig.feed(servo_frame(800, [(k, want)]), n * 10)
    rig.tick(n * 10)
    equal += dict(rig.bus.goals).get(ids[k]) == max(low, min(high, want)) and len(rig.bus.goals) == 7
rig.bus.goals.clear()
rig.tick(5000)
claim("servo goals", equal == 300 and missing == 0 and not rig.bus.goals,
      f"{equal} of 300 goals arrived on the emulated bus as the clamped value ({asked_outside} asked outside the range); "
      f"{missing} servos missing at start; nothing is sent when no new goal came: {not rig.bus.goals}")

# ---- status frames ----
rig = Rig()
now = settled(rig)
rig.sensors([20, 60, 20, 20], now)
rig.feed(drive_frame(120, 80), now)
rig.tick(now)
s = rig.status[-1] if rig.status else {}
ok = bool(s) and s["sensors"] == [20, 60, 20, 20] and s["reasons"] == 2 and (s["left"], s["right"]) == (0, 0) and s["good"] == 1
claim("status", ok, f"status frame after an edge under the front-right sensor: {s}")

rig = Rig()
rig.feed(frame(PING, b"\x34\x12abc"), 5)
claim("ping", rig.pongs == [b"\x34\x12abc"], f"a ping comes straight back with its payload: {rig.pongs}")

print("FAILED: " + ", ".join(failed) if failed else "all checks hold")
sys.exit(1 if failed else 0)
