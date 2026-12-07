"""The board's C code loaded into Python for tests: structures that mirror board.h, and an emulated servo bus."""
import ctypes
import os
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = [os.path.join(HERE, f) for f in ("board.c", "link.c", "../reflex/reflex.c", "../bus/feetech.c")]
lib_file = os.path.join(tempfile.mkdtemp(), "libboard.so")
subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror", "-o", lib_file, *SOURCES], check=True)
lib = ctypes.CDLL(lib_file)

ST, SC = 0, 1
DRIVE, SERVOS, STOP, ALIVE, PING, STATUS, PONG = 0x01, 0x02, 0x03, 0x04, 0x05, 0x81, 0x82
LINK_LOST = 16
SEND = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int)
RECEIVE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8))
WHEELS = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_float, ctypes.c_float)


class Port(ctypes.Structure):
    _fields_ = [("send", SEND), ("receive", RECEIVE), ("bus", ctypes.c_void_p)]


class Servo(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint8), ("family", ctypes.c_uint8), ("low", ctypes.c_int16), ("high", ctypes.c_int16), ("torque_limit", ctypes.c_uint16)]


class ReflexConfig(ctypes.Structure):
    _fields_ = [("desk_mm", ctypes.c_uint16), ("drop_mm", ctypes.c_uint16), ("stale_ms", ctypes.c_uint16),
                ("link_ms", ctypes.c_uint16), ("clear_count", ctypes.c_uint8)]


class ReflexState(ctypes.Structure):
    _fields_ = [("blocked", ctypes.c_uint8 * 4), ("good", ctypes.c_uint8 * 4), ("seen", ctypes.c_uint8 * 4),
                ("reading_ms", ctypes.c_uint32 * 4), ("commanded", ctypes.c_uint8), ("command_ms", ctypes.c_uint32)]


class Parser(ctypes.Structure):
    _fields_ = [("state", ctypes.c_uint8), ("type", ctypes.c_uint8), ("length", ctypes.c_uint8), ("got", ctypes.c_uint8), ("crc", ctypes.c_uint8),
                ("payload", ctypes.c_uint8 * 32), ("good", ctypes.c_uint32), ("bad", ctypes.c_uint32)]


class Hardware(ctypes.Structure):
    _fields_ = [("wheels", WHEELS), ("to_phone", SEND), ("servo_port", Port), ("hw", ctypes.c_void_p)]


class Config(ctypes.Structure):
    _fields_ = [("reflex_config", ReflexConfig), ("speed_cap_mm_s", ctypes.c_float), ("servos", Servo * 7), ("servo_count", ctypes.c_int)]


class Board(ctypes.Structure):
    _fields_ = [("config", Config), ("hardware", Hardware), ("parser", Parser), ("reflex", ReflexState),
                ("want_left", ctypes.c_float), ("want_right", ctypes.c_float), ("out_left", ctypes.c_float), ("out_right", ctypes.c_float),
                ("reasons", ctypes.c_uint8), ("sensor_mm", ctypes.c_uint16 * 4), ("goal", ctypes.c_int * 7), ("goal_new", ctypes.c_uint8),
                ("goal_speed", ctypes.c_uint16), ("servos_missing", ctypes.c_uint8), ("status_ms", ctypes.c_uint32)]


lib.link_crc.restype = ctypes.c_uint8
lib.link_crc.argtypes = [ctypes.c_uint8, ctypes.c_uint8]
lib.board_byte.argtypes = [ctypes.POINTER(Board), ctypes.c_uint8, ctypes.c_uint32]
lib.board_tick.argtypes = [ctypes.POINTER(Board), ctypes.c_uint32]
lib.board_sensor.argtypes = [ctypes.POINTER(Board), ctypes.c_int, ctypes.c_uint16, ctypes.c_uint32]

FAMILIES = {1: ST, 2: ST, 3: ST, 4: ST, 5: ST, 6: SC, 7: SC}
RANGES = {ST: (-3000, 3000), SC: (20, 1003)}          # for tests only; the real ranges come from the arm's joints


def crc8(data):
    """CRC-8, polynomial 0x07, written a second time here (by table) so the C version is checked against something."""
    table = []
    for n in range(256):
        c = n
        for _ in range(8):
            c = ((c << 1) ^ 0x07) & 0xFF if c & 0x80 else (c << 1) & 0xFF
        table.append(c)
    crc = 0
    for byte in data:
        crc = table[crc ^ byte]
    return crc


def frame(kind, payload=b""):
    body = bytes([kind, len(payload)]) + bytes(payload)
    return bytes([0xA5]) + body + bytes([crc8(body)])


def drive_frame(left_mm_s, right_mm_s):
    return frame(DRIVE, int(left_mm_s).to_bytes(2, "little", signed=True) + int(right_mm_s).to_bytes(2, "little", signed=True))


def servo_frame(speed, goals):
    return frame(SERVOS, speed.to_bytes(2, "little") + b"".join(bytes([i]) + int(p).to_bytes(2, "little", signed=True) for i, p in goals))


class EmulatedBus:
    """Seven servos that answer pings, reads and writes and record the goals they are sent."""

    def __init__(self):
        self.memory = {i: bytearray(80) for i in FAMILIES}
        self.waiting, self.goals = bytearray(), []

    def reply(self, servo_id, data=b""):
        body = bytes([servo_id, len(data) + 2, 0]) + bytes(data)
        self.waiting += b"\xff\xff" + body + bytes([(~sum(body)) & 0xFF])

    def send(self, _, pointer, count):
        data = bytes(pointer[:count])
        self.waiting.clear()
        servo_id, instruction, params = data[2], data[4], data[5:-1]
        if instruction == 0x83:
            for k in range(2, len(params), params[1] + 1):
                family = FAMILIES[params[k]]
                raw = int.from_bytes(params[k + 1:k + 3], "little" if family == ST else "big")
                self.goals.append((params[k], -(raw & 0x7FFF) if family == ST and raw & 0x8000 else raw))
        elif servo_id in self.memory:
            if instruction == 2:
                self.reply(servo_id, self.memory[servo_id][params[0]:params[0] + params[1]])
            else:
                if instruction == 3:
                    self.memory[servo_id][params[0]:params[0] + len(params) - 1] = params[1:]
                self.reply(servo_id)

    def receive(self, _, pointer):
        if not self.waiting:
            return 0
        pointer[0] = self.waiting.pop(0)
        return 1


class Rig:
    """A board with stub hardware: wheel commands and status frames are recorded, servos are emulated."""

    def __init__(self, on_wheels=None, cap_mm_s=260.0, desk_mm=20):
        self.bus, self.wheels, self.status, self.pongs, self.to_phone = EmulatedBus(), [], [], [], []
        self.on_wheels = on_wheels
        self._send, self._receive = SEND(self.bus.send), RECEIVE(self.bus.receive)
        self._wheels, self._phone = WHEELS(self.got_wheels), SEND(self.got_status)
        config = Config(ReflexConfig(desk_mm, 15, 100, 200, 3), cap_mm_s,
                        (Servo * 7)(*[Servo(i, f, *RANGES[f], 400) for i, f in FAMILIES.items()]), 7)
        hardware = Hardware(self._wheels, self._phone, Port(self._send, self._receive, None), None)
        self.board = Board()
        lib.board_init(ctypes.byref(self.board), ctypes.byref(config), ctypes.byref(hardware))

    def got_wheels(self, _, left, right):
        self.wheels.append((left, right))
        if self.on_wheels:
            self.on_wheels(left, right)

    def got_status(self, _, pointer, count):
        data = bytes(pointer[:count])
        self.to_phone.append(data)
        assert data[0] == 0xA5 and data[-1] == crc8(data[1:-1]), "the board sent a broken frame"
        if data[1] == PONG:
            self.pongs.append(data[3:-1])
            return
        p = data[3:-1]
        word = lambda k, signed=False: int.from_bytes(p[k:k + 2], "little", signed=signed)
        self.status.append({"reasons": p[0], "servos_missing": p[1], "left": word(2, True), "right": word(4, True),
                            "sensors": [word(6 + 2 * i) for i in range(4)], "good": word(14), "bad": word(16)})

    def feed(self, data, now):
        for byte in data:
            lib.board_byte(ctypes.byref(self.board), byte, now)

    def sensors(self, mm, now):
        for i, value in enumerate(mm):
            lib.board_sensor(ctypes.byref(self.board), i, value, now)

    def tick(self, now):
        lib.board_tick(ctypes.byref(self.board), now)
