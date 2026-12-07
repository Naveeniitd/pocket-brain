#!/usr/bin/env python3
"""The servo bus code checked without servos (runs on every push).

  python3 firmware/bus/test_bus.py

Compiles feetech.c and checks it against (A) the example packets PUBLISHED at
https://docs.waveshare.com/Servo_Communication_Protocol, and against an EMULATED bus written from the
maker's library source (github.com/ftservo/FTServo_Arduino): (B) write and read back, (C) wrong replies, (D) limits. Seed 3. Exit code 1 on a miss.
"""
import ctypes
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
lib_file = os.path.join(tempfile.mkdtemp(), "libfeetech.so")
subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror", "-o", lib_file, os.path.join(HERE, "feetech.c")], check=True)
lib = ctypes.CDLL(lib_file)
ST, SC = 0, 1
PING, READ, WRITE, REG_WRITE, ACTION, SYNC_READ, SYNC_WRITE = 1, 2, 3, 4, 5, 0x82, 0x83
OK, TIMEOUT, BAD_CHECKSUM, WRONG_ID, BAD_LENGTH = 0, 1, 2, 3, 4
SEND = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int)
RECEIVE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8))


class Port(ctypes.Structure):
    _fields_ = [("send", SEND), ("receive", RECEIVE), ("bus", ctypes.c_void_p)]


class Servo(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint8), ("family", ctypes.c_uint8), ("low", ctypes.c_int16), ("high", ctypes.c_int16), ("torque_limit", ctypes.c_uint16)]


def hexes(text):
    return bytes(int(x, 16) for x in text.split())


def packet(servo_id, instruction, params=b""):
    out = (ctypes.c_uint8 * 96)()
    n = lib.ft_packet(out, servo_id, instruction, (ctypes.c_uint8 * len(params))(*params), len(params))
    return bytes(out[:n])


def goal(family, position, speed):
    six = (ctypes.c_uint8 * 6)()
    lib.ft_goal(family, position, speed, six)
    return bytes(six)


class FakeBus:
    """Servos that answer as the maker's library expects, and wrongly when told to."""

    def __init__(self, families):
        self.family = dict(families)
        self.memory = {i: bytearray(80) for i in self.family}
        self.waiting = bytearray()          # bytes the servos have sent and the board has not read yet
        self.sent = []                      # every packet the board sent
        self.writes = []                    # (id, address, bytes) in the order they arrived
        self.fault = None

    def checksum(self, body):
        return (~sum(body)) & 0xFF

    def answer(self, servo_id, data=b""):
        body = bytes([servo_id, len(data) + 2, 0]) + bytes(data)
        reply = bytearray(b"\xff\xff" + body + bytes([self.checksum(body)]))
        if self.fault == "flip":
            at = self.rng.randrange(2, len(reply))       # a flipped bit in the header bytes FF FF only delays finding them
            reply[at] ^= 1 << self.rng.randrange(8)
        elif self.fault == "short":
            reply = reply[:self.rng.randrange(0, len(reply))]
        elif self.fault == "other":
            body = bytes([servo_id % 7 + 1, len(data) + 2, 0]) + bytes(data)
            reply = bytearray(b"\xff\xff" + body + bytes([self.checksum(body)]))
        elif self.fault == "silent":
            reply = bytearray()
        self.waiting += reply

    def store(self, servo_id, address, data):
        self.writes.append((servo_id, address, bytes(data)))
        self.memory[servo_id][address:address + len(data)] = data
        if address <= 42 < address + len(data):          # a new goal: the fake servo is there at once
            self.memory[servo_id][56:58] = self.memory[servo_id][42:44]

    def send(self, _, pointer, count):
        data = bytes(pointer[:count])
        self.sent.append(data)
        self.waiting.clear()
        assert data[:2] == b"\xff\xff" and data[3] == count - 4 and data[-1] == self.checksum(data[2:-1]), "the board sent a broken packet"
        servo_id, instruction, params = data[2], data[4], data[5:-1]
        if instruction == SYNC_WRITE:
            address, each = params[0], params[1]
            for k in range(2, len(params), each + 1):
                if params[k] in self.memory:
                    self.store(params[k], address, params[k + 1:k + 1 + each])
            return
        if servo_id not in self.memory:
            return
        if instruction == PING:
            self.answer(servo_id)
        elif instruction == READ:
            self.answer(servo_id, self.memory[servo_id][params[0]:params[0] + params[1]])
        elif instruction == WRITE:
            self.store(servo_id, params[0], params[1:])
            self.answer(servo_id)

    def receive(self, _, pointer):
        if not self.waiting:
            return 0
        pointer[0] = self.waiting.pop(0)
        return 1

    def port(self):
        self._send, self._receive = SEND(self.send), RECEIVE(self.receive)      # kept alive here
        return Port(self._send, self._receive, None)


failed = []


def claim(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name + ": " + detail)
    if not ok:
        failed.append(name)


# ---- A: published example packets (Waveshare, ST series) ----
moving = goal(ST, 0x0800, 0x03E8)
ids4 = (ctypes.c_uint8 * 4)(1, 2, 3, 4)
out = (ctypes.c_uint8 * 96)()
sync_w = bytes(out[:lib.ft_sync_write(out, 0x2A, 6, ids4, (ctypes.c_uint8 * 24)(*(moving * 4)), 4)])
sync_r = bytes(out[:lib.ft_sync_read(out, 0x38, 8, (ctypes.c_uint8 * 2)(1, 2), 2)])
published = [("ping servo 1", packet(1, PING), "FF FF 01 02 01 FB"),
             ("read 2 bytes at 0x38 from servo 1", packet(1, READ, bytes([0x38, 2])), "FF FF 01 04 02 38 02 BE"),
             ("write ID 1 to everyone", packet(0xFE, WRITE, bytes([5, 1])), "FF FF FE 04 03 05 01 F4"),
             ("write position 2048, speed 1000 to servo 1", packet(1, WRITE, bytes([0x2A]) + moving), "FF FF 01 09 03 2A 00 08 00 00 E8 03 D5"),
             ("action to everyone", packet(0xFE, ACTION), "FF FF FE 02 05 FA"),
             ("sync write to servos 1-4", sync_w, "FF FF FE 20 83 2A 06 01 00 08 00 00 E8 03 02 00 08 00 00 E8 03 03 00 08 00 00 E8 03 04 00 08 00 00 E8 03 58"),
             ("sync read 8 bytes at 0x38 from servos 1, 2", sync_r, "FF FF FE 06 82 38 08 01 02 36")]
for servo_id, last in zip(range(1, 11), "D4 D3 D2 D1 D0 CF CE CD CC CB".split()):
    published.append((f"reg-write position to servo {servo_id}", packet(servo_id, REG_WRITE, bytes([0x2A]) + moving),
                      f"FF FF {servo_id:02X} 09 04 2A 00 08 00 00 E8 03 {last}"))
wrong = [(name, got.hex(" ").upper(), want) for name, got, want in published if got != hexes(want)]
for row in wrong:
    print("   differs:", *row)
bus = FakeBus({1: ST})
port = bus.port()
bus.waiting += hexes("FF FF 01 02 00 FC")
error = ctypes.c_uint8(9)
ping_ok = lib.ft_reply(ctypes.byref(port), 1, None, 0, ctypes.byref(error)) == OK and error.value == 0
bus.waiting += hexes("FF FF 01 04 00 18 05 DD")
two = (ctypes.c_uint8 * 2)()
read_ok = lib.ft_reply(ctypes.byref(port), 1, two, 2, None) == OK and lib.ft_unword(ST, two) == 1304
claim("A", not wrong and ping_ok and read_ok, f"{len(published) - len(wrong)} of {len(published)} published packets reproduced; published replies decoded: ping {ping_ok}, read 1304 {read_ok}")

# ---- the robot's seven servos on the fake bus ----
FAMILIES = {1: ST, 2: ST, 3: ST, 4: ST, 5: ST, 6: SC, 7: SC}
servos = (Servo * 7)(*[Servo(i, f, *((-3000, 3000) if f == ST else (20, 1003)), 400) for i, f in FAMILIES.items()])   # ranges for the test only
bus = FakeBus(FAMILIES)
bus.rng = random.Random(3)
port = bus.port()
for i, f in FAMILIES.items():
    if f == SC:
        bus.memory[i][16:18] = (1000).to_bytes(2, "big")       # the SC table's stated initial "maximum torque"
        bus.memory[i][48] = 1                                   # write lock shut

# ---- D (first half): start-up order ----
status = (ctypes.c_uint8 * 7)()
missing = lib.ft_start(ctypes.byref(port), servos, 7, status)
in_order = 0
for i, f in FAMILIES.items():
    mine = [(a, d) for s, a, d in bus.writes if s == i]
    limit_at = next((k for k, (a, d) in enumerate(mine) if a == (48 if f == ST else 16) and len(d) == 2), None)
    on_at = next((k for k, (a, d) in enumerate(mine) if a == 40 and d == b"\x01"), None)
    value = int.from_bytes(mine[limit_at][1], "little" if f == ST else "big") if limit_at is not None else None
    in_order += limit_at is not None and on_at is not None and limit_at < on_at and value == 400
locked = all(bus.memory[i][48] == 1 for i, f in FAMILIES.items() if f == SC)

# ---- B: write, read back ----
rng = random.Random(3)
equal = negatives = 0
for _ in range(1000):
    k = rng.randrange(7)
    want = rng.randint(servos[k].low, servos[k].high)
    negatives += want < 0
    positions = (ctypes.c_int * 7)(*[want if j == k else 500 for j in range(7)])
    lib.ft_move(ctypes.byref(port), servos, positions, 800, 7)
    got = ctypes.c_int(-99999)
    equal += lib.ft_read_position(ctypes.byref(port), ctypes.byref(servos[k]), ctypes.byref(got)) == OK and got.value == want
claim("B", equal == 1000, f"{equal} of 1000 positions read back equal ({negatives} of them negative)")

# ---- C: wrong replies ----
accepted, changed, kinds = 0, 0, {}
for fault in ("flip", "short", "other"):
    results = {}
    for _ in range(500):
        k = rng.randrange(7)
        bus.fault = fault
        got = ctypes.c_int(-99999)
        result = lib.ft_read_position(ctypes.byref(port), ctypes.byref(servos[k]), ctypes.byref(got))
        bus.fault = None
        accepted += result == OK
        changed += got.value != -99999
        results[result] = results.get(result, 0) + 1
    kinds[fault] = results
names = {OK: "ACCEPTED", TIMEOUT: "timeout", BAD_CHECKSUM: "bad checksum", WRONG_ID: "wrong ID", BAD_LENGTH: "bad length"}
claim("C", accepted == 0 and changed == 0, f"{accepted} of 1500 wrong replies accepted, {changed} gave a value; seen as: " +
      "; ".join(f"{fault}: " + ", ".join(f"{names[r]} {n}" for r, n in sorted(v.items())) for fault, v in kinds.items()))

# ---- D (second half): goals outside the allowed range ----
outside = asked_outside = 0
for _ in range(300):
    k = rng.randrange(7)
    low, high = servos[k].low, servos[k].high
    want = rng.choice([low - rng.randint(1, 3000), high + rng.randint(1, 3000)]) if rng.random() < 1 / 3 else rng.randint(low, high)
    asked_outside += not low <= want <= high
    before = len(bus.writes)
    lib.ft_move(ctypes.byref(port), servos, (ctypes.c_int * 7)(*[want if j == k else (low + high) // 2 for j in range(7)]), 800, 7)
    for servo_id, address, data in bus.writes[before:]:
        s = servos[servo_id - 1]
        raw = int.from_bytes(data[:2], "little" if s.family == ST else "big")
        value = -(raw & 0x7FFF) if s.family == ST and raw & 0x8000 else raw
        outside += address != 42 or not s.low <= value <= s.high
claim("D", in_order == 7 and missing == 0 and locked and outside == 0,
      f"torque limit written before torque on for {in_order} of 7 servos (kept memory of the SC servos locked again: {locked}); "
      f"{outside} out-of-range goals on the wire of 300 commands ({asked_outside} asked for one)")

# not a registered claim: a servo that is not there is reported, and the others still start
bus2 = FakeBus({i: f for i, f in FAMILIES.items() if i != 4})
port2 = bus2.port()
missing = lib.ft_start(ctypes.byref(port2), servos, 7, status)
print(f"also: with servo 4 unplugged, start reports {missing} missing (status per servo {list(status)}); torque went on for {sum(1 for s, a, d in bus2.writes if a == 40)} of the other 6")
print("FAILED: " + ", ".join(failed) if failed else "all four claims hold")
sys.exit(1 if failed else 0)
