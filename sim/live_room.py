#!/usr/bin/env python3
"""The room copy, live: where the real phone is, what it hears and what is said, shown in the simulator, and a simulated
robot that answers, comes to the person, follows them or goes to a sound.

    .venv/bin/mjpython sim/live_room.py build/twin/<scan> [--seconds N] [--film] [--no-window] [--replay <scan folder>]
    phone side: tools/live/run_live.sh (starts this, puts the room's ARKit map on the phone, launches the app in BRAIN_LIVE)

The phone (app/RobotBrain/LiveRoom.swift) loads the ARKit map saved by the scan of this room, so once ARKit has found its
place again its positions are in the scan's own frame, and so in the room copy's frame (tools/world/room_to_mujoco.py:
x, -z, y - floor). It posts its state to this script about 10 times a second (POST /live, port 8766, the secret in
build/pet-brain-token): pose, tracking state, sounds the built-in sound classifier heard, finished sentences the speech
recogniser heard, and once a second a few LiDAR points. The answer carries any sentence the phone should say.

Shown: the person (a figure 25 cm behind the phone, an estimate) and the phone itself, the path walked, rings where sounds
were heard, the named places (tools/world/landmarks.py), the robot. What it understands (plain word rules first; anything else
goes to gemma4:12b in Ollama with the room facts, 5 s limit): "where am I", "where are you", "come here", "follow me",
"stop", "go to the <place>", "look at me", "what did you hear". A clap, snap or whistle calls the robot to where it was heard
(the sound's place is the phone's place: the robot does not locate sounds by itself yet).

Checks, logged to logs/live-<time>.jsonl and summed up at the end: link round trips seen by the Mac, how far the phone's
LiDAR points lie from the scanned room (the relocalisation check: small = the phone is where it thinks it is in the copy),
each behaviour's result (reached, distance to the person, facing error, time), the real-time factor of the simulation.
--replay: a stand-in phone on this Mac plays the scan's own walk (keyframe poses) with typed sentences and a clap, through the
same HTTP path. A pipeline test, not a measurement of the phone.

Where is the voice (E26; phone app with BRAIN_LIVE_EARS=foa): the phone streams its 4-channel spatial sound (first-order
ambisonics, 16 kHz) with each post; it is kept by phone time and written to logs/live-<time>-foa.wav. For every sentence and
call sound, sim/voice_dir.py finds the direction it came from (FOA frame -> phone camera -> room), and a grid over the floor
with a mouth-height prior gives where the speaker probably stands. The back camera's person sightings (Vision + LiDAR) give the
exact place when the person is in view.
  "Mark" (phone laid on a floor marker) saves the phone's spot as marker N, the ground truth of the test.
  "Stay here" fixes the phone where it is: from then on it is the robot (the robot in the copy stands under it and does not
  drive); "where am I" is answered from the voice, or from the camera when it sees the person.
  "Spot N, where am I?" also names the marker the speaker stands on, for scoring (the first sentences at spots 1 and 2 choose
  which way the FOA axes point on the phone, among the 24 axis-aligned rotations; until then the upright-phone guess R_H0).
Shown: an orange ray along the heard direction, a heat patch where the speaker probably stands, the markers, a green figure
where the camera sees the person.
--replay-voice: a stand-in phone, fixed, that streams synthetic FOA of a speech-like sound from the markers it surveyed (a
pipeline test of the transport, timing, calibration and display; synthetic, not a measurement).
"""
import base64
import heapq
import json
import math
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import robot_v3 as bot
import show_twin_tasks as tasks
import test_twin_drive as twin
import voice_dir as vd

bot.set_parts("prototype")
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ROOM_DIR = Path(ARGS[0])


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


SECONDS = float(option("--seconds", "0"))
FILM = "--film" in sys.argv
WINDOW = "--no-window" not in sys.argv
REPLAY = option("--replay")
REPLAY_VOICE = "--replay-voice" in sys.argv
PORT = int(os.environ.get("LIVE_PORT", "8766"))
TOKEN = (ROOT / "build" / "pet-brain-token").read_text().strip()
INFO = json.loads((ROOM_DIR / "room.json").read_text())
FLOOR_Y = INFO["floor_arkit_y_m"]
GRID = np.load(ROOM_DIR / "room-grid.npz")
CELL, ORIGIN = float(GRID["cell"]), GRID["origin"]
LANDMARKS = json.loads((ROOM_DIR / "landmarks.json").read_text())["landmarks"] if (ROOM_DIR / "landmarks.json").exists() else []
BEHIND = 0.25            # m: the person stands this far behind the phone they hold (an estimate)
SPEED = 0.18             # m/s robot driving speed (wheels top out at 0.26 m/s in the model)
PASS_CLEAR = 0.16        # m: the robot's axle keeps at least this far from anything the scan saw
STAMP = time.strftime("%Y%m%d-%H%M%S")
LOG = ROOT / "logs" / f"live-{STAMP}.jsonl"
C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)            # ARKit axes -> MuJoCo axes (x, -z, y)
MOUTH_STANDING = 1.55    # m: mouth above the marker the speaker stands on (the ground truth assumes standing)
SEEN_FRESH = 1.5         # s: a camera sighting this old still counts as "I can see you"


def ark_to_mj(p):
    return np.array([p[0], -p[2], p[1] - FLOOR_Y])


def mj_to_ark(p):
    return np.array([p[0], p[2] + FLOOR_Y, -p[1]])


def log(kind, **kv):
    row = {"t": round(time.time(), 3), "kind": kind, **kv}
    with LOG.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


# ---------------------------------------------------------------- shared state between the HTTP thread and the main loop
class Live:
    def __init__(self):
        self.lock = threading.Lock()
        self.pose = None                  # 4x4 ARKit camera transform (latest)
        self.pose_at = 0.0                # Mac time it came
        self.tracking, self.relocalized, self.phone_map = "none", False, ""
        self.events, self.say = [], []
        self.rx, self.rx_times, self.depth_err = 0, [], []
        self.rtt_phone = []
        self.phone_info = {}
        self.seen = set()                 # numbers of the phone events already taken
        self.person = None                # last camera sighting: (Mac time, room xyz, conf, depth m, phone ms)
        self.foa_posts = 0


class Ears:
    """The phone's FOA audio, placed by phone time (ms since its live room began), kept in memory and written to a WAV file
    (4 channels W Y Z X, 16-bit) as it comes. A chunk resent after a failed post is taken once only."""

    def __init__(self, path):
        self.lock = threading.Lock()
        self.path = path
        self.rate = None
        self.t0_ms = None
        self.buf = bytearray()
        self.chunks = self.late = 0
        self.filled = 0                   # samples of silence put in for audio that never came
        self.wav = None

    def add(self, t0_ms, rate, pcm):
        with self.lock:
            if self.rate is None:
                self.rate, self.t0_ms = int(rate), float(t0_ms)
                self.wav = wave.open(str(self.path), "wb")
                self.wav.setnchannels(4)
                self.wav.setsampwidth(2)
                self.wav.setframerate(self.rate)
                log("foa_start", t0_ms=self.t0_ms, rate=self.rate, wav=str(self.path.relative_to(ROOT)))
            if int(rate) != self.rate:
                self.late += 1
                return
            have, n = len(self.buf) // 8, len(pcm) // 8
            i = int(round((t0_ms - self.t0_ms) * self.rate / 1000))
            if abs(i - have) <= 2:
                i = have
            if i + n <= have:
                self.late += 1
                return
            if i < have:
                pcm, i = pcm[(have - i) * 8:], have
            if i > have:
                gap = i - have
                if gap > self.rate * 120:
                    return
                self.buf += bytes(gap * 8)
                self.wav.writeframes(bytes(gap * 8))
                self.filled += gap
            self.buf += pcm
            self.wav.writeframes(pcm)
            self.chunks += 1

    def end_ms(self):
        with self.lock:
            return None if self.rate is None else self.t0_ms + len(self.buf) // 8 / self.rate * 1000

    def window(self, a_ms, b_ms):
        """FOA between two phone times as floats (n, 4), or None if less than 0.2 s of it is here."""
        with self.lock:
            if self.rate is None:
                return None
            i = max(0, int((a_ms - self.t0_ms) * self.rate / 1000))
            j = min(len(self.buf) // 8, int((b_ms - self.t0_ms) * self.rate / 1000))
            if j - i < self.rate * 0.2:
                return None
            raw = bytes(self.buf[i * 8:j * 8])
        return np.frombuffer(raw, np.int16).reshape(-1, 4).astype(float) / 32768

    def close(self):
        with self.lock:
            if self.wav is not None:
                self.wav.close()


LIVE = Live()
EARS = Ears(ROOT / "logs" / f"live-{STAMP}-foa.wav")
ROOM_TREE = None                          # KD-tree of the room mesh corners (MuJoCo frame), for the LiDAR check


def room_tree():
    pts = []
    with open(ROOM_DIR / "room.obj") as f:
        for line in f:
            if line.startswith("v "):
                pts.append(line.split()[1:4])
    return cKDTree(np.array(pts, float))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not secrets.compare_digest(self.headers.get("X-Pet-Token", ""), TOKEN):
            return self.reply(403, {})
        self.reply(200, {"ok": True, "room": ROOM_DIR.name, "landmarks": len(LANDMARKS)})

    def do_POST(self):
        began = time.time()
        if not secrets.compare_digest(self.headers.get("X-Pet-Token", ""), TOKEN):
            return self.reply(403, {})
        msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        with LIVE.lock:                                               # the phone resends events after a failed post: once only
            new = [e for e in msg.get("events", []) if e.get("n") is None or e["n"] not in LIVE.seen]
            LIVE.seen.update(e["n"] for e in new if e.get("n") is not None)
        msg["events"] = new
        for chunk in msg.pop("foa", None) or []:
            EARS.add(chunk["t0_ms"], chunk["rate"], base64.b64decode(chunk["pcm"]))
        depth = None
        if msg.get("depth") and ROOM_TREE is not None:
            p = np.array(msg["depth"], float).reshape(-1, 3)
            d, _ = ROOM_TREE.query(np.stack([ark_to_mj(q) for q in p]))
            depth = float(np.median(d))
        with LIVE.lock:
            LIVE.rx += 1
            LIVE.rx_times.append(began)
            if msg.get("pose"):
                LIVE.pose = np.array(msg["pose"], float).reshape(4, 4).T          # sent column by column
                LIVE.pose_at = began
            LIVE.tracking = msg.get("tracking", LIVE.tracking)
            LIVE.relocalized = bool(msg.get("relocalized", LIVE.relocalized))
            LIVE.events.extend(msg.get("events", []))
            for e in msg.get("events", []):
                if e.get("kind") == "person" and e.get("p"):
                    LIVE.person = (began, ark_to_mj(e["p"]), e.get("conf"), e.get("depth_m"), e.get("t_ms"))
            if msg.get("rtt_ms") is not None:
                LIVE.rtt_phone.append(msg["rtt_ms"])
            if msg.get("info"):
                LIVE.phone_info.update(msg["info"])
            if depth is not None:
                LIVE.depth_err.append((began, depth, LIVE.relocalized, len(msg["depth"]) // 3))
            say, LIVE.say = LIVE.say, []
        if msg.get("pose"):                                           # every pose, so a film can be made afterwards from the log
            log("pose", seq=msg.get("seq"), pose=[round(v, 4) for v in msg["pose"]], tracking=msg.get("tracking"),
                relocalized=msg.get("relocalized"))
        if depth is not None:
            log("depth_check", median_m=round(depth, 4), points=len(msg["depth"]) // 3, relocalized=msg.get("relocalized"),
                tracking=msg.get("tracking"))
        for e in msg.get("events", []):
            log("phone_event", event=e)
        self.reply(200, {"seq": msg.get("seq"), "say": say, "mac_ms": round((time.time() - began) * 1000, 1)})


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):              # a phone that went away mid-request: one line, no trace
        log("link_error", error=str(sys.exc_info()[1])[:80])


def serve():
    srv = Server(("0.0.0.0", PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def say(text, to=None, why=""):
    with LIVE.lock:
        LIVE.say.append({"text": text, "to": to})
    log("say", text=text, to=to, why=why)
    VIEW["answer"] = text


# ---------------------------------------------------------------- the room plan: where the robot may drive
ROBOT_TALL = 0.30         # m: room boxes starting lower than this can touch the robot (it is 0.28 m tall); higher ones it drives under


def low_occupied():
    """Floor-plan cells with a collision box (room.xml) that starts below ROBOT_TALL: what the robot can actually hit.
    room-grid.npz's `occupied` counts anything above the cell at any height (table tops, hanging cloth)."""
    occ = np.zeros(GRID["occupied"].shape, bool)
    xml = (ROOM_DIR / "room.xml").read_text()
    for pos, size in re.findall(r'name="room_box\d+" type="box" pos="([^"]+)" size="([^"]+)"', xml):
        (x, y, z), (hx, hy, hz) = map(float, pos.split()), map(float, size.split())
        if z - hz >= ROBOT_TALL:
            continue
        i0, j0 = np.floor((np.array([x - hx, y - hy]) - ORIGIN) / CELL + 1e-6).astype(int)
        i1, j1 = np.ceil((np.array([x + hx, y + hy]) - ORIGIN) / CELL - 1e-6).astype(int)
        occ[max(i0, 0):max(i1, 0), max(j0, 0):max(j1, 0)] = True
    return occ


OCC, FLOOR = low_occupied(), GRID["floor"]
CLEAR = ndimage.distance_transform_edt(~OCC) * CELL
PASSABLE = FLOOR & (CLEAR >= PASS_CLEAR)
STEP_COST = 1.0 + 6.0 * np.clip((0.30 - CLEAR) / (0.30 - PASS_CLEAR), 0, 1)


def cell_of(x, y):
    i, j = np.floor((np.array([x, y]) - ORIGIN) / CELL).astype(int)
    return int(np.clip(i, 0, OCC.shape[0] - 1)), int(np.clip(j, 0, OCC.shape[1] - 1))


def centre(i, j):
    return ORIGIN + (np.array([i, j]) + 0.5) * CELL


CELLS = np.array([centre(i, j) for i, j in np.argwhere(FLOOR)])                    # where a speaker may stand or sit
FREE_CENTRE = np.mean([centre(i, j) for i, j in np.argwhere(FLOOR & ~GRID["occupied"])], axis=0)   # baseline guess (E26 claim 5)


def costs_from(x, y):
    """Path cost from (x, y) to every cell the robot may drive on (Dijkstra, 8 neighbours) and the way back."""
    s = cell_of(x, y)
    ok = PASSABLE.copy()
    ok[max(s[0] - 2, 0):s[0] + 3, max(s[1] - 2, 0):s[1] + 3] = True                    # where it stands is free
    cost = np.full(OCC.shape, np.inf)
    came = {}
    cost[s] = 0.0
    heap = [(0.0, s)]
    while heap:
        c, (i, j) = heapq.heappop(heap)
        if c > cost[i, j]:
            continue
        for di, dj, length in ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)):
            a, b = i + di, j + dj
            if 0 <= a < OCC.shape[0] and 0 <= b < OCC.shape[1] and ok[a, b]:
                n = c + length * STEP_COST[a, b]
                if n < cost[a, b]:
                    cost[a, b] = n
                    came[(a, b)] = (i, j)
                    heapq.heappush(heap, (n, (a, b)))
    return s, cost, came


def plan_near(start, target, near=0.55, far=0.95, best=0.7):
    """A path from start to a cell between `near` and `far` metres from target (closest to `best`), cheapest to reach.
    Returns (points, heading facing the target, distance at the goal) or (None, None, reason)."""
    s, cost, came = costs_from(*start)
    ii, jj = np.indices(OCC.shape)
    cx, cy = ORIGIN[0] + (ii + 0.5) * CELL, ORIGIN[1] + (jj + 0.5) * CELL
    d = np.hypot(cx - target[0], cy - target[1])
    score = np.where((d >= near) & (d <= far) & np.isfinite(cost), cost * CELL + 3.0 * np.abs(d - best), np.inf)
    if not np.isfinite(score).any():                                  # nowhere in the ring: get as close as possible
        score = np.where(np.isfinite(cost), d, np.inf)
        if not np.isfinite(score).any():
            return None, None, "no way out of here"
    g = np.unravel_index(np.argmin(score), score.shape)
    cells = [g]
    while cells[-1] != s:
        cells.append(came[cells[-1]])
    pts = [centre(*c) for c in reversed(cells)]
    pts = np.array(pts, float)
    for _ in range(6):                                                # round the grid's staircase corners
        pts[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
    end = pts[-1]
    return pts, math.atan2(target[1] - end[1], target[0] - end[0]), float(d[g])


# ---------------------------------------------------------------- driving without blocking the loop
class Driver:
    def __init__(self):
        self.path, self.heading, self.at, self.turning = None, None, 0, False
        self.job, self.job_at, self.on_done = "", 0.0, None

    def go(self, path, heading, job, on_done=None):
        self.path, self.heading, self.at, self.turning = path, heading, 0, False
        self.job, self.job_at, self.on_done = job, time.time(), on_done
        VIEW["goal"] = path[-1] if path is not None and len(path) else None

    def stop(self, data):
        self.path, self.turning, self.job, self.on_done = None, False, "", None
        VIEW["goal"] = None
        bot.wheels(data, 0, 0)

    def busy(self):
        return self.path is not None or self.turning

    def tick(self, data):
        x, y, facing = bot.axle_pose(data)
        if self.path is not None:
            pts = self.path
            d = np.hypot(pts[self.at:self.at + 10, 0] - x, pts[self.at:self.at + 10, 1] - y)
            self.at += int(np.argmin(d))
            aim = self.at
            while aim < len(pts) - 1 and math.hypot(pts[aim, 0] - x, pts[aim, 1] - y) < 0.12:
                aim += 1
            if aim >= len(pts) - 1 and math.hypot(pts[-1, 0] - x, pts[-1, 1] - y) < 0.05:
                self.path, self.turning = None, self.heading is not None
            else:
                err = (math.atan2(pts[aim, 1] - y, pts[aim, 0] - x) - facing + math.pi) % (2 * math.pi) - math.pi
                v = 0.0 if abs(err) > 0.6 else SPEED * math.cos(err) ** 2
                w = max(-1.6, min(1.6, 3.5 * err))
                bot.wheels(data, (v - w * bot.WHEEL_Y) / bot.WHEEL_R, (v + w * bot.WHEEL_Y) / bot.WHEEL_R)
                return
        if self.turning:
            err = (self.heading - facing + math.pi) % (2 * math.pi) - math.pi
            if abs(err) < 0.06:
                self.turning = False
            else:
                w = max(-1.4, min(1.4, 3.0 * err))
                bot.wheels(data, -w * bot.WHEEL_Y / bot.WHEEL_R, w * bot.WHEEL_Y / bot.WHEEL_R)
                return
        bot.wheels(data, 0, 0)
        if self.on_done:
            done, self.on_done = self.on_done, None
            VIEW["goal"] = None
            done()


# ---------------------------------------------------------------- what the person said or the phone heard
VIEW = {"heard": "", "answer": "", "sound": None, "sound_at": 0.0, "where_at": 0.0, "goal": None, "trail": [], "status": "",
        "voice": None, "fixed": False, "spots": []}
# single claps come out as "slap_smack" on the phone (E25 walking run: 0 "clapping", slap_smack 0.87-0.99); "clapping" = applause
CALL_SOUNDS = {"clapping", "slap_smack", "finger_snapping", "whistling", "whistle"}


def person_xy(T):
    """The person stands BEHIND metres behind the phone they hold, along the phone's view (an estimate)."""
    p = ark_to_mj(T[:3, 3])
    fwd = C @ -T[:3, 2]
    h = np.hypot(fwd[0], fwd[1])
    if h < 0.3:                                                       # phone held flat: no clear "behind"
        return p[:2].copy()
    return p[:2] - BEHIND * fwd[:2] / h


def place_words(x, y):
    """'by the desk, about 1.4 metres from the window' from the named places."""
    if not LANDMARKS:
        return f"at {x:.1f}, {y:.1f} on the room's floor plan (no named places yet)"
    near = sorted(LANDMARKS, key=lambda m: math.hypot(m["x"] - x, m["y"] - y))
    a = near[0]
    da = math.hypot(a["x"] - x, a["y"] - y)
    first = f"next to the {a['name']}" if da < 0.8 else f"about {da:.1f} metres from the {a['name']}"
    if len(near) > 1:
        b = near[1]
        db = math.hypot(b["x"] - x, b["y"] - y)
        if db < 2.5:
            return f"{first}, and {db:.1f} metres from the {b['name']}"
    return first


NUMBERS = {"one": 1, "won": 1, "two": 2, "to": 2, "too": 2, "three": 3, "tree": 3, "free": 3, "four": 4, "for": 4,
           "five": 5, "six": 6, "sex": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
SPOT_WORDS = {v: k for k, v in reversed(list(NUMBERS.items()))}
N_SPOTS = 6               # E26: markers surveyed before "Stay here" (the robot talks the person through them)
ASKS = 3                  # E26: questions per marker before the robot asks for a clap and names the next marker


def spot_of(text):
    """'Spot three, where am I?' -> (3, 'where am I?'); the recogniser may write 'stop'/'sport' for 'spot' (only before a number)."""
    m = re.search(r"\b(?:spot|spots|stop|sport)\s+(?:number\s+)?(\d+|[a-z]+)\b", text.lower())
    if not m:
        return None, text
    w = m.group(1)
    n = int(w) if w.isdigit() else NUMBERS.get(w)
    if n is None:
        return None, text
    return n, (text[:m.start()] + text[m.end():]).strip(" ,.?!")


RULES = [("mark", r"^\W*(?:mark|marked|market|mark it|mark here)\b"),
         ("stay_here", r"\bstay here\b|\bstand here\b|\bthis is your (?:place|spot)\b"),
         ("where_me", r"\bwhere am i\b|\bwhere i am\b|\bwhere are we\b|\bwhere is me\b"),
         ("where_you", r"\bwhere are you\b|\bwhere r you\b"),
         ("follow", r"\bfollow\b"),
         ("come", r"\bcome\b|\bcome here\b|\bover here\b"),
         ("stop", r"\bstop\b|\bstay\b|\bwait\b|\bhalt\b|\bfreeze\b"),
         ("go_to", r"\bgo (?:to|near|over to) (?:the |my )?(.+)"),
         ("look", r"\blook at me\b"),
         ("heard", r"\bwhat (?:did|do) you hear\b|\bwhat was that\b")]


def intent(text):
    t = text.lower().strip()
    for name, pattern in RULES:
        m = re.search(pattern, t)
        if m:
            return name, (m.group(1).strip(" .?!") if m.groups() else ""), "rule"
    return "chat", "", "none"


def ask_brain(text, facts):
    """Anything the rules did not catch: gemma4:12b in Ollama, with the room facts; ('', reason) if no answer in 5 s."""
    prompt = (f"You are a small, friendly pet robot on wheels in this room. Facts: {facts}. The person said: \"{text}\". "
              "Answer as JSON only: {\"job\": one of chat, come, follow, stop, go_to, where_me, where_you, "
              "\"target\": a named place for go_to else \"\", \"say\": one short sentence you say aloud}")
    body = json.dumps({"model": "gemma4:12b", "stream": False, "think": False, "keep_alive": -1,
                       "messages": [{"role": "user", "content": prompt}],
                       "options": {"temperature": 0.6, "num_predict": 80, "num_ctx": 4096}}).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", body,
                                                           {"Content-Type": "application/json"}), timeout=5) as r:
            text = json.loads(r.read())["message"]["content"]
        m = re.search(r"\{.*\}", text, re.S)
        return json.loads(m.group(0)) if m else {}, ""
    except Exception as e:
        return {}, str(e)[:80]


class Mind:
    def __init__(self, model, data, driver):
        self.m, self.d, self.drv = model, data, driver
        self.mode = "idle"                     # idle | come | follow | go_to | to_sound
        self.follow_from, self.last_check = None, 0.0
        self.results = []
        self.chat = []                         # brain answers waiting (thread)
        self.last_sound_said = 0.0
        self.fixed = None                      # once "stay here": {"T", "xyz", "yaw"}; the phone is the robot and stays put
        self.spots = []                        # floor markers surveyed with the phone ("mark"): room (x, y)
        self.rot = None                        # index into vd.ROTATIONS once calibrated (FOA axes on the phone)
        self.calib = {}                        # spot -> (FOA vector, true vector in camera axes) of its first sentence
        self.spoke = []                        # phone times (ms) when the phone was speaking: never analysed as the person
        self.last_spot = None                  # (spot, Mac time) of the last question that had a marker
        self.at_spot, self.asked = None, 0     # the marker the robot told the person to stand on; questions answered there
        self.voice_last = None                 # the last voice estimate, for the display
        self.pending = []                      # sentences waiting for their audio

    # ---- facts
    def person(self):
        with LIVE.lock:
            T = None if LIVE.pose is None else LIVE.pose.copy()
            fresh = time.time() - LIVE.pose_at < 2.0
        return (person_xy(T), T) if T is not None and fresh else (None, T)

    def robot_xy(self):
        x, y, h = bot.axle_pose(self.d)
        return np.array([x, y]), h

    # ---- jobs
    def go_near(self, target, job, near, far, best, done_text):
        r, _ = self.robot_xy()
        path, heading, dist = plan_near(r, target, near, far, best)
        if path is None:
            say(f"I cannot find a way there ({dist}).", why=job)
            self.mode = "idle"
            return False
        began = time.time()

        def done():
            p, _ = self.person()
            rr, h = self.robot_xy()
            row = {"job": job, "s": round(time.time() - began, 1), "target": [round(float(v), 3) for v in target],
                   "to_target_m": round(float(np.hypot(*(rr - target))), 3)}
            if p is not None:
                face = (math.atan2(p[1] - rr[1], p[0] - rr[0]) - h + math.pi) % (2 * math.pi) - math.pi
                row.update(to_person_m=round(float(np.hypot(*(rr - p))), 3), facing_err_deg=round(math.degrees(face), 1))
            self.results.append(log("job_done", **row))
            if self.mode != "follow":
                self.mode = "idle"
                if done_text and dist > far + 0.05:
                    say(f"This is as close as I can get, {dist:.1f} metres away.", why=job)
                elif done_text:
                    say(done_text, why=job)
        self.drv.go(path, heading, job, done)
        log("job_start", job=job, path_m=round(float(np.sum(np.hypot(*np.diff(path, axis=0).T))), 2),
            goal=[round(float(v), 3) for v in path[-1]], target=[round(float(v), 3) for v in target])
        return True

    def heard(self, text, eid, e=None):
        e = e or {}
        if EARS.rate is not None and e.get("t_last_ms") is not None:      # wait (<= 1.5 s) until the sentence's audio is here
            end = EARS.end_ms()
            first = e.setdefault("_waiting_since", time.time())
            if (end is None or end < e["t_last_ms"] + 300) and time.time() - first < 1.5:
                self.pending.append((text, eid, e))
                return
        VIEW["heard"] = text
        spot, rest = spot_of(text)
        name, arg, how = intent(rest if spot is not None else text)
        if spot is not None and not rest:
            name, arg, how = "where_me", "", "rule (spot only)"
        if self.fixed is not None and name == "where_me":
            if spot is not None and spot != self.at_spot:              # the person named another marker: go with it
                self.at_spot, self.asked = spot, 0
            spot = spot if spot is not None else self.at_spot           # else the marker the robot named
            if spot is not None:
                self.last_spot = (spot, time.time())
        voice = self.voice_of(e, "heard", spot, text) if EARS.rate is not None and e.get("t_last_ms") is not None else None
        began = time.time()
        p, T = self.person()
        log("intent", text=text, intent=name, arg=arg, how=how, to=eid, spot=spot)
        if name in ("mark", "stay_here") or (name == "where_me" and self.fixed is not None):
            self.do(name, arg, eid, p, voice)
            return
        if name == "chat":
            facts = self.facts(p)
            threading.Thread(target=self.brain, args=(text, eid, facts, began), daemon=True).start()
            return
        self.do(name, arg, eid, p)

    def facts(self, p):
        r, _ = self.robot_xy()
        bits = [f"named places in the room: {', '.join(m['name'] for m in LANDMARKS) or 'none'}"]
        if p is not None:
            bits.append(f"the person is {place_words(*p)}; you are {np.hypot(*(r - p)):.1f} metres from them")
        if VIEW["sound"]:
            bits.append(f"the last sound you heard was {VIEW['sound'][0].replace('_', ' ')}")
        return "; ".join(bits)

    def brain(self, text, eid, facts, began):
        ans, err = ask_brain(text, facts)
        self.chat.append((ans, err, eid, text, began))

    # ---- where is the voice (E26)
    def pose_now(self):
        if self.fixed is not None:
            return self.fixed["T"]
        with LIVE.lock:
            return None if LIVE.pose is None else LIVE.pose.copy()

    def voice_of(self, e, kind, spot, what):
        """Direction and place of a sentence (kind 'heard') or a sound ('sound') from the FOA around its phone time; logged as a
        'voice' row with the ground truth when the speaker named the marker they stand on."""
        if kind == "heard":
            a, b = e["t_first_ms"] - 1500, e["t_last_ms"] + 300
        else:
            a, b = e["t_ms"] - 150, e["t_ms"] + e.get("dur_ms", 1000) + 150
        for s0, s1 in self.spoke:                                     # never the robot's own voice
            if s0 - 200 <= a <= s1 + 300:
                a = s1 + 300
            if a < s0 < b:
                b = s0 - 100
        row = {"of": kind, "what": what, "phone_ms": [round(a), round(b)], "spot": spot}
        foa = EARS.window(a, b) if b - a >= 300 else None
        T = self.pose_now()
        r = vd.direction(foa, EARS.rate) if foa is not None else None
        if r is None or T is None:
            log("voice", **row, result="no usable sound" if T is not None else "no pose")
            return None
        plain = vd.direction(foa, EARS.rate, onset_db=None, psi_max=0.5)
        phone = ark_to_mj(T[:3, 3])
        if spot is not None and 1 <= spot <= len(self.spots):
            gt = self.spots[spot - 1]
            mouth = MOUTH_STANDING if kind == "heard" else 1.3              # claps at about chest height
            true_room = np.array([gt[0] - phone[0], gt[1] - phone[1], mouth - phone[2]])
            if kind == "heard" and spot in (1, 2) and spot not in self.calib and self.rot is None:
                self.calib[spot] = (r["vec"], (T[:3, :3].T @ (C.T @ true_room)).tolist())
                row["calibration_sentence"] = True
                if len(self.calib) == 2:
                    self.rot, err, second = vd.calibrate(list(self.calib.values()))
                    log("calibrated", rotation=self.rot, matrix=vd.ROTATIONS[self.rot].tolist(), mean_err_deg=round(err, 1),
                        second_best_deg=round(second, 1), h0=bool(np.allclose(vd.ROTATIONS[self.rot], vd.R_H0)))
        R = vd.ROTATIONS[self.rot] if self.rot is not None else vd.R_H0
        az, el = vd.az_el(vd.room_vec(r["vec"], R, T))
        post, best, r50 = vd.place(phone, az, el, CELLS)
        fwd = C @ -T[:3, 2]
        yaw = math.degrees(math.atan2(fwd[1], fwd[0]))
        row.update(foa_vec=[round(v, 4) for v in r["vec"]], az=round(az, 1), el=round(el, 1), conf=round(r["conf"], 3),
                   psi=round(r["psi"], 3), bins=r["bins"], rotation=self.rot if self.rot is not None else "h0",
                   phone=[round(float(v), 3) for v in phone], phone_yaw=round(yaw, 1), best=[round(v, 3) for v in best],
                   r50=round(r50, 2), dist=round(float(np.hypot(best[0] - phone[0], best[1] - phone[1])), 2),
                   pose=[round(float(v), 4) for v in T.T.flatten()])
        if plain is not None:
            row["plain_az"] = round(vd.az_el(vd.room_vec(plain["vec"], R, T))[0], 1)
        with LIVE.lock:
            seen = LIVE.person
        if seen is not None and seen[4] is not None and a - 500 <= seen[4] <= b + 1000:
            row["seen"] = [round(float(v), 3) for v in seen[1]]
        if spot is not None and 1 <= spot <= len(self.spots):
            true_az, true_el = vd.az_el(true_room)
            wrap = lambda d: (d + 180) % 360 - 180
            row.update(true_az=round(true_az, 1), true_el=round(true_el, 1), az_err=round(wrap(az - true_az), 1),
                       ahead_err=round(wrap(yaw - true_az), 1), place_err=round(float(np.hypot(best[0] - gt[0], best[1] - gt[1])), 2),
                       centre_err=round(float(np.hypot(FREE_CENTRE[0] - gt[0], FREE_CENTRE[1] - gt[1])), 2))
            if "plain_az" in row:
                row["plain_az_err"] = round(wrap(row["plain_az"] - true_az), 1)
            if "seen" in row:
                row["seen_err"] = round(float(np.hypot(row["seen"][0] - gt[0], row["seen"][1] - gt[1])), 2)
        log("voice", **row)
        self.voice_last = VIEW["voice"] = dict(row, at=time.time(), post=post)
        return row

    def where_words(self, voice):
        """'I can see you: you are 1.8 metres in front of me, next to the desk.' or the same from the voice."""
        T = self.pose_now()
        with LIVE.lock:
            seen = LIVE.person
        if seen is not None and time.time() - seen[0] < SEEN_FRESH:
            xy, lead, sure = seen[1][:2], "I can see you: you are", True
        elif voice is not None:
            xy, lead, sure = np.array(voice["best"]), "By your voice, you are", voice["r50"] <= 0.9
        else:
            return "I did not catch where your voice came from. Please say it again."
        phone = ark_to_mj(T[:3, 3])
        fwd = C @ -T[:3, 2]
        rel = (math.degrees(math.atan2(xy[1] - phone[1], xy[0] - phone[0]) - math.atan2(fwd[1], fwd[0])) + 180) % 360 - 180
        side = ("in front of me" if abs(rel) <= 22.5 else "behind me" if abs(rel) >= 157.5 else
                ("front left" if rel > 0 else "front right") if abs(rel) < 67.5 else
                ("to my left" if rel > 0 else "to my right") if abs(rel) <= 112.5 else
                ("behind me on the left" if rel > 0 else "behind me on the right"))
        d = float(np.hypot(xy[0] - phone[0], xy[1] - phone[1]))
        far = f"{d:.1f} metres away" if sure else f"maybe {d:.0f} metres away"
        return f"{lead} {side}, {far}, {place_words(*xy)}."

    def next_step(self):
        """E26 guide: after an answered question at the marker the robot named, what to do next (ask again / clap and move on)."""
        if self.at_spot is None:
            return ""
        self.asked += 1
        k = self.at_spot
        if self.asked < ASKS:
            return " Ask me again."
        self.at_spot, self.asked = (k + 1, 0) if k < len(self.spots) else (None, 0)
        if self.at_spot is None:
            return " Now clap once. That was the last spot. Thank you, the test is done."
        return f" Now clap once. Then go to spot {SPOT_WORDS[k + 1]}, and ask me: where am I?"

    def do(self, name, arg, eid, p, voice=None):
        r, _ = self.robot_xy()
        if name == "mark":
            if self.fixed is not None:
                say("I am already staying here. Marks are made before I stay.", eid, name)
                return
            if EARS.rate is not None and len(self.spots) >= N_SPOTS:
                say(f"I already have {SPOT_WORDS[N_SPOTS]} spots. Stand me up on my long side at my listening place, "
                    "and say: stay here.", eid, name)
                return
            T = self.pose_now()
            if T is None:
                say("I do not know where I am yet.", eid, name)
                return
            q = ark_to_mj(T[:3, 3])
            self.spots.append(q[:2].copy())
            k = len(self.spots)
            log("spot", n=k, xy=[round(float(v), 3) for v in q[:2]], phone_z=round(float(q[2]), 3),
                tracking=LIVE.tracking, relocalized=LIVE.relocalized)
            if EARS.rate is None:
                say(f"Spot {k} marked.", eid, name)
            elif k < N_SPOTS:
                say(f"Spot {SPOT_WORDS[k]} marked. Now put me down on spot {SPOT_WORDS[k + 1]}, and say: mark.", eid, name)
            else:
                say(f"Spot {SPOT_WORDS[k]} marked. All {SPOT_WORDS[N_SPOTS]} spots are done. Now stand me up on my long side "
                    "at my listening place, camera looking into the room, and say: stay here.", eid, name)
            return
        if name == "stay_here":
            T = self.pose_now()
            if EARS.rate is not None and self.fixed is None and len(self.spots) < N_SPOTS:
                k = len(self.spots)
                say(f"Not yet. I have {SPOT_WORDS.get(k, str(k)) if k else 'no'} spots. First put me down on spot "
                    f"{SPOT_WORDS[k + 1]}, and say: mark.", eid, name)
                return
            if EARS.rate is None or T is None:                        # no spatial ears: the old meaning, stop
                name = "stop"
            else:
                q = ark_to_mj(T[:3, 3])
                fwd = C @ -T[:3, 2]
                yaw = math.atan2(fwd[1], fwd[0])
                self.fixed = {"T": T.copy(), "xyz": q, "yaw": yaw}
                self.mode = "idle"
                self.drv.stop(self.d)
                base = self.d.joint("base")
                base.qpos[0], base.qpos[1] = q[0], q[1]
                base.qpos[3:7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
                base.qvel[:] = 0
                mujoco.mj_forward(self.m, self.d)
                log("fixed", pose=[round(float(v), 4) for v in T.T.flatten()], xyz=[round(float(v), 3) for v in q],
                    yaw_deg=round(math.degrees(yaw), 1), spots=[[round(float(v), 3) for v in s] for s in self.spots])
                self.at_spot, self.asked = (1, 0) if self.spots else (None, 0)
                say("Okay, I will stay here and listen. Do not move me now." +
                    (" Stand on spot one and ask me: where am I?" if self.spots else ""), eid, name)
                return
        if self.fixed is not None:
            if name == "where_me":
                VIEW["where_at"] = time.time()
                words = self.where_words(voice)
                if voice is None:                                     # no direction: this question does not count
                    say(words if "again" in words else words + " Please ask me once more.", eid, name)
                else:
                    say(words + self.next_step(), eid, name)
                return
            if name in ("come", "follow", "go_to"):
                say("I am staying here for this test.", eid, name)
                return
        if name in ("come", "follow", "where_me", "look") and p is None:
            say("I cannot see where you are yet. Walk around a little so I can find my place.", eid, name)
            return
        if name == "where_me":
            VIEW["where_at"] = time.time()
            say(f"You are {place_words(*p)}.", eid, name)
        elif name == "where_you":
            words = place_words(*r)
            say(f"I am {words}" + (f", {np.hypot(*(r - p)):.1f} metres from you." if p is not None else "."), eid, name)
        elif name == "come":
            self.mode = "come"
            if self.go_near(p, "come", 0.55, 0.95, 0.7, "Here I am!"):
                say("Coming!", eid, name)
        elif name == "follow":
            self.mode, self.follow_from = "follow", p.copy()
            self.go_near(p, "follow", 0.6, 1.1, 0.8, "")
            say("Okay, I will follow you.", eid, name)
        elif name == "stop":
            self.mode = "idle"
            self.drv.stop(self.d)
            say("Okay, I will stay here.", eid, name)
        elif name == "go_to":
            want = arg.split()[-1] if arg else ""
            match = [m for m in LANDMARKS if want and (want in m["name"] or m["name"].split()[0] in arg)]
            if not match:
                say(f"I do not know where the {arg} is. I know: {', '.join(m['name'] for m in LANDMARKS) or 'nothing yet'}.", eid, name)
                return
            m = match[0]
            self.mode = "go_to"
            if self.go_near(np.array([m["x"], m["y"]]), f"go_to {m['name']}", 0.35, 0.8, 0.5, f"I am at the {m['name']}."):
                say(f"Going to the {m['name']}.", eid, name)
        elif name == "look":
            say("I am looking at you!", eid, name)
        elif name == "heard":
            s = VIEW["sound"]
            say(f"The last sound I heard was {s[0].replace('_', ' ')}." if s else "I have not heard any sound yet.", eid, name)

    def sound(self, label, conf, where, e=None):
        VIEW["sound"], VIEW["sound_at"] = (label, conf, where), time.time()
        log("sound", label=label, conf=conf, where=[round(float(v), 3) for v in where])
        if EARS.rate is not None and e is not None and e.get("t_ms") is not None and label in CALL_SOUNDS:
            spot = self.last_spot[0] if self.last_spot and time.time() - self.last_spot[1] < 60 else None
            voice = self.voice_of(e, "sound", spot, label)
            if voice is not None:
                VIEW["sound"] = (label, conf, np.array(voice["best"]))
            if self.fixed is not None:
                if voice is not None and time.time() - self.last_sound_said > 3:
                    self.last_sound_said = time.time()
                    words = self.where_words(voice).replace("By your voice, you are", "That came from").replace(
                        "I can see you: you are", "That came from")
                    say(f"I heard a {label.replace('_', ' ').replace('slap smack', 'clap')}. {words}", why="sound")
                return
        if label in CALL_SOUNDS and self.mode in ("idle", "come", "to_sound", "follow"):     # a call also ends following
            self.mode = "to_sound"
            if self.go_near(np.array(where), f"to_sound {label}", 0.45, 0.8, 0.55, "I found you!"):
                if time.time() - self.last_sound_said > 4:
                    say(f"I heard a {label.replace('_', ' ').replace('clapping', 'clap')}! Coming.", why="sound")
                    self.last_sound_said = time.time()

    # ---- every loop
    def tick(self):
        if self.pending:
            waiting, self.pending = self.pending, []
            for text, eid, e in waiting:
                self.heard(text, eid, e)
        while self.chat:
            ans, err, eid, text, began = self.chat.pop(0)
            ms = round((time.time() - began) * 1000)
            log("brain", text=text, answer=ans, error=err, ms=ms, to=eid)
            if not ans:
                say("Sorry, I did not catch that.", eid, "brain failed")
                continue
            job = ans.get("job", "chat")
            p, _ = self.person()
            if job in ("come", "follow", "stop", "go_to", "where_me", "where_you"):
                self.do(job, ans.get("target", ""), eid, p)
            else:
                say(str(ans.get("say", "")) or "Hmm.", eid, "brain chat")
        p, T = self.person()
        if self.mode == "follow" and p is not None and time.time() - self.last_check > 0.6:
            self.last_check = time.time()
            r, _ = self.robot_xy()
            moved = np.hypot(*(p - self.follow_from)) if self.follow_from is not None else 9
            if moved > 0.3 and np.hypot(*(r - p)) > 0.9:
                self.follow_from = p.copy()
                self.go_near(p, "follow", 0.6, 1.1, 0.8, "")
        # the head looks at the person when there is one (the phone is the face)
        if self.fixed is not None:
            self.d.actuator("head_pan").ctrl = 0.0
            self.d.actuator("head_nod").ctrl = 0.0
        elif p is not None:
            pan = bot.head_pan_towards(self.d, p[0], p[1])
            self.d.actuator("head_pan").ctrl = max(-3.0, min(3.0, pan))
            self.d.actuator("head_nod").ctrl = -0.35


# ---------------------------------------------------------------- markers in the scene
TRAIL = 40
HEAT = 30                # discs showing where the speaker probably stands (the most likely floor cells)
SPOT_MAX = 8


def markers_xml():
    xml = ['<body name="person" mocap="true" pos="0 0 -5"><geom type="capsule" fromto="0 0 0.25 0 0 1.35" size="0.13" '
           'rgba="0.25 0.5 0.95 0.45" contype="0" conaffinity="0" group="2"/><geom type="sphere" pos="0 0 1.55" size="0.11" '
           'rgba="0.25 0.5 0.95 0.6" contype="0" conaffinity="0" group="2"/></body>',
           '<body name="phone_live" mocap="true" pos="0 0 -5"><geom type="box" size="0.074 0.036 0.005" rgba="0.08 0.08 0.1 1" '
           'contype="0" conaffinity="0" group="2"/><geom type="box" pos="0 0 0.0052" size="0.07 0.032 0.0004" '
           'rgba="0.4 0.8 1 1" contype="0" conaffinity="0" group="2"/></body>',
           '<body name="sound_mark" mocap="true" pos="0 0 -5"><geom name="sound_ring" type="cylinder" size="0.05 0.003" '
           'rgba="1 0.55 0.1 0.6" contype="0" conaffinity="0" group="2"/></body>',
           '<body name="where_mark" mocap="true" pos="0 0 -5"><geom name="where_ring" type="cylinder" size="0.3 0.004" '
           'rgba="0.2 0.9 0.3 0.5" contype="0" conaffinity="0" group="2"/></body>',
           '<body name="goal_mark" mocap="true" pos="0 0 -5"><geom type="cylinder" size="0.06 0.003" rgba="1 0.9 0.2 0.8" '
           'contype="0" conaffinity="0" group="2"/></body>']
    for i in range(TRAIL):
        xml.append(f'<body name="trail{i}" mocap="true" pos="0 0 -5"><geom type="sphere" size="0.025" '
                   f'rgba="0.25 0.5 0.95 {0.15 + 0.6 * i / TRAIL:.2f}" contype="0" conaffinity="0" group="2"/></body>')
    xml.append('<body name="voice_ray" mocap="true" pos="0 0 -5"><geom type="capsule" fromto="0 0 0 2.6 0 0" size="0.012" '
               'rgba="1 0.5 0.05 0.85" contype="0" conaffinity="0" group="2"/></body>')
    xml.append('<body name="seen" mocap="true" pos="0 0 -5"><geom type="capsule" fromto="0 0 0.25 0 0 1.35" size="0.1" '
               'rgba="0.2 0.85 0.3 0.5" contype="0" conaffinity="0" group="2"/><geom type="sphere" pos="0 0 1.55" size="0.1" '
               'rgba="0.2 0.85 0.3 0.6" contype="0" conaffinity="0" group="2"/></body>')
    for i in range(HEAT):
        xml.append(f'<body name="heat{i}" mocap="true" pos="0 0 -5"><geom name="heat{i}_g" type="cylinder" size="0.045 0.002" '
                   f'rgba="1 0.45 0.1 0.5" contype="0" conaffinity="0" group="2"/></body>')
    for i in range(SPOT_MAX):
        xml.append(f'<body name="spot{i}" mocap="true" pos="0 0 -5"><geom type="cylinder" size="0.1 0.003" rgba="1 0.85 0.1 0.9" '
                   f'contype="0" conaffinity="0" group="2"/></body>')
    for k, m in enumerate(LANDMARKS):
        xml.append(f'<body name="lm{k}" pos="{m["x"]} {m["y"]} 0"><geom type="cylinder" size="0.04 {max(0.05, m["z"] / 2):.3f}" '
                   f'pos="0 0 {max(0.05, m["z"] / 2):.3f}" rgba="0.9 0.2 0.5 0.7" contype="0" conaffinity="0" group="2"/></body>')
    return "\n".join(xml)


def set_mocap(model, data, name, pos, quat=None):
    mid = model.body_mocapid[model.body(name).id]
    data.mocap_pos[mid] = pos
    if quat is not None:
        data.mocap_quat[mid] = quat


def mat_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).flatten())
    return q


def ray_quat(az, el):
    """Turns +x to the direction (azimuth, elevation) in degrees."""
    qz = np.array([math.cos(math.radians(az) / 2), 0, 0, math.sin(math.radians(az) / 2)])
    qy = np.array([math.cos(math.radians(-el) / 2), 0, math.sin(math.radians(-el) / 2), 0])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, qz, qy)
    return q


def update_voice_markers(model, data, smooth):
    now = time.time()
    with LIVE.lock:
        seen = LIVE.person
        T = None if LIVE.pose is None else LIVE.pose.copy()
    v = VIEW["voice"]
    fresh = v is not None and now - v["at"] < 8
    set_mocap(model, data, "voice_ray", np.array(v["phone"]) if fresh else np.array([0, 0, -5]),
              ray_quat(v["az"], v["el"]) if fresh else None)
    top = np.argsort(v["post"])[::-1][:HEAT] if fresh else []
    pmax = float(v["post"][top[0]]) if len(top) else 1.0
    for i in range(HEAT):
        if i < len(top):
            c = CELLS[top[i]]
            set_mocap(model, data, f"heat{i}", np.array([c[0], c[1], 0.006]))
            model.geom_rgba[model.geom(f"heat{i}_g").id][3] = 0.15 + 0.7 * float(v["post"][top[i]]) / pmax
        else:
            set_mocap(model, data, f"heat{i}", np.array([0, 0, -5]))
    for i in range(SPOT_MAX):
        sp = VIEW["spots"][i] if i < len(VIEW["spots"]) else None
        set_mocap(model, data, f"spot{i}", np.array([sp[0], sp[1], 0.004]) if sp is not None else np.array([0, 0, -5]))
    seen_ok = seen is not None and now - seen[0] < SEEN_FRESH
    set_mocap(model, data, "seen", np.array([seen[1][0], seen[1][1], 0.0]) if seen_ok else np.array([0, 0, -5]))
    if VIEW["fixed"]:                                                 # the phone stays put: the person is where they are heard/seen
        if T is not None:
            set_mocap(model, data, "phone_live", ark_to_mj(T[:3, 3]), mat_to_quat(C @ T[:3, :3]))
        q = (np.array([seen[1][0], seen[1][1], 0.0]) if seen_ok else
             np.array([v["best"][0], v["best"][1], 0.0]) if v is not None and now - v["at"] < 30 else None)
        set_mocap(model, data, "person", q if q is not None else np.array([0, 0, -5]))
        return True
    return False


def update_markers(model, data, smooth):
    with LIVE.lock:
        T = None if LIVE.pose is None else LIVE.pose.copy()
    now = time.time()
    if update_voice_markers(model, data, smooth):
        T = None
    if T is not None:
        p = ark_to_mj(T[:3, 3])
        smooth["phone"] = p if smooth.get("phone") is None else smooth["phone"] + 0.35 * (p - smooth["phone"])
        set_mocap(model, data, "phone_live", smooth["phone"], mat_to_quat(C @ T[:3, :3]))
        px, py = person_xy(T)
        q = np.array([px, py, 0.0])
        smooth["person"] = q if smooth.get("person") is None else smooth["person"] + 0.35 * (q - smooth["person"])
        set_mocap(model, data, "person", smooth["person"])
        trail = VIEW["trail"]
        if not trail or np.hypot(*(trail[-1][:2] - smooth["person"][:2])) > 0.12:
            trail.append(smooth["person"].copy())
            del trail[:-TRAIL]
        for i, t in enumerate(trail):
            set_mocap(model, data, f"trail{TRAIL - len(trail) + i}", t + np.array([0, 0, 0.02]))
    s = VIEW["sound"]
    gid = model.geom("sound_ring").id
    if s and now - VIEW["sound_at"] < 2.5:
        k = (now - VIEW["sound_at"]) % 0.8 / 0.8
        set_mocap(model, data, "sound_mark", np.array([s[2][0], s[2][1], 0.01]))
        model.geom_size[gid][0] = 0.08 + 0.5 * k
        model.geom_rgba[gid][3] = 0.7 * (1 - k)
    else:
        set_mocap(model, data, "sound_mark", np.array([0, 0, -5]))
    if now - VIEW["where_at"] < 3.0 and smooth.get("person") is not None:
        set_mocap(model, data, "where_mark", smooth["person"] + np.array([0, 0, 0.012]))
    else:
        set_mocap(model, data, "where_mark", np.array([0, 0, -5]))
    g = VIEW["goal"]
    set_mocap(model, data, "goal_mark", np.array([g[0], g[1], 0.008]) if g is not None else np.array([0, 0, -5]))


# ---------------------------------------------------------------- film: a view from above the room + the robot's phone view
class Film:
    def __init__(self, model, folder):
        self.r = mujoco.Renderer(model, 720, 1080)
        self.eye = mujoco.Renderer(model, 360, 270)
        self.cam = mujoco.MjvCamera()
        fl = np.argwhere(FLOOR)
        mid = ORIGIN + (fl.mean(axis=0) + 0.5) * CELL
        self.cam.lookat[:] = (mid[0], mid[1], 0.2)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 5.2, -90, -62
        self.out = mujoco.MjvOption()
        self.out.geomgroup[:] = [1, 1, 1, 0, 0, 1]
        self.inn = mujoco.MjvOption()
        self.inn.geomgroup[:] = [1, 1, 1, 0, 1, 0]
        self.folder, self.n = folder, 0
        folder.mkdir(parents=True, exist_ok=True)
        self.font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
        self.small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 19)

    def project(self, p):
        c = self.r.scene.camera[0]
        pos, fwd, up = np.array(c.pos), np.array(c.forward), np.array(c.up)
        right = np.cross(fwd, up)
        v = np.array(p) - pos
        z = v @ fwd
        if z <= 0.01:
            return None
        x, y = c.frustum_near * (v @ right) / z, c.frustum_near * (v @ up) / z
        u = (x - (c.frustum_center - c.frustum_width)) / (2 * c.frustum_width) * 1080
        w = (c.frustum_top - y) / (c.frustum_top - c.frustum_bottom) * 720
        return u, w

    def frame(self, data, status):
        self.r.update_scene(data, self.cam, self.out)
        sheet = Image.new("RGB", (1080, 860), (20, 20, 22))
        sheet.paste(Image.fromarray(self.r.render()), (0, 70))
        draw = ImageDraw.Draw(sheet)
        for m in LANDMARKS:
            uv = self.project((m["x"], m["y"], max(0.1, m["z"])))
            if uv:
                draw.text((uv[0] + 8, uv[1] + 60), m["name"], fill=(255, 120, 190), font=self.small)
        self.eye.update_scene(data, "phone", self.inn)
        eye = Image.fromarray(self.eye.render())
        sheet.paste(eye, (1080 - 280, 80))
        draw.rectangle([1080 - 281, 79, 1080 - 9, 80 + 360], outline=(200, 200, 200))
        draw.text((1080 - 276, 444), "robot's phone camera", fill=(220, 220, 220), font=self.small)
        heard = f'You: "{VIEW["heard"]}"' if VIEW["heard"] else ""
        draw.text((14, 8), heard[:80], fill=(255, 255, 255), font=self.font)
        draw.text((14, 40), (f'Robot: "{VIEW["answer"]}"' if VIEW["answer"] else "")[:100], fill=(140, 220, 255), font=self.small)
        draw.text((14, 798), status[:140], fill=(255, 215, 70), font=self.small)
        for i, sp in enumerate(VIEW["spots"]):
            uv = self.project((sp[0], sp[1], 0.0))
            if uv:
                draw.text((uv[0] - 6, uv[1] + 58), str(i + 1), fill=(255, 220, 40), font=self.font)
        legend = ("blue figure = you (where your voice came from); orange ray and patch = heard direction and likely place; green = "
                  "seen by the camera; yellow numbers = markers" if VIEW["fixed"] else
                  "blue figure = you (25 cm behind the phone, estimate); orange ring = a sound; yellow = robot's goal; pink = named places")
        draw.text((14, 826), legend, fill=(150, 150, 150), font=self.small)
        sheet.save(self.folder / f"{self.n:05d}.jpg", quality=90)
        self.n += 1


# ---------------------------------------------------------------- stand-in phone (--replay): the scan's own walk
def replay(scan, seconds):
    metas = sorted(Path(scan).glob("k*-meta.json"))
    keys = []
    for f in metas:
        m = json.loads(f.read_text())
        keys.append((m["t_s"], np.array(m["camera_transform"]).T, f))
    keys.sort(key=lambda k: k[0])
    t0 = keys[0][0] + 10.0
    script = [(6, "heard", "Where am I?"), (14, "heard", "Come here."), (40, "sound", "clapping"), (62, "heard", "Follow me."),
              (100, "heard", "What did you hear?"), (106, "heard", "Where are you?"), (112, "heard", "Stop.")]
    if LANDMARKS:
        script.append((118, "heard", f"Go to the {LANDMARKS[0]['name']}."))
    url = f"http://127.0.0.1:{PORT}/live"
    began, seq, n = time.time(), 0, 0
    while time.time() - began < seconds:
        t = time.time() - began
        tk = t0 + t
        i = min(range(len(keys)), key=lambda k: abs(keys[k][0] - tk))
        a = keys[max(0, i - 1)] if keys[i][0] > tk else keys[i]
        b = keys[min(len(keys) - 1, i + 1)] if keys[i][0] <= tk else keys[i]
        T = a[1].copy()
        if b[0] > a[0]:
            w = np.clip((tk - a[0]) / (b[0] - a[0]), 0, 1)
            T[:3, 3] = (1 - w) * a[1][:3, 3] + w * b[1][:3, 3]
        events = []
        while n < len(script) and script[n][0] <= t:
            kind, what = script[n][1], script[n][2]
            events.append({"kind": "heard", "text": what, "id": n} if kind == "heard" else
                          {"kind": "sound", "label": what, "conf": 0.95, "id": n})
            n += 1
        msg = {"seq": seq, "pose": T.T.flatten().tolist(), "tracking": "normal", "relocalized": True, "events": events,
               "info": {"stand_in": "replay of " + Path(scan).name}}
        if seq % 10 == 0:                                             # the scan's own LiDAR points (must lie on the mesh)
            meta = json.loads(a[2].read_text())
            base = str(a[2])[:-len("-meta.json")]
            dep = np.fromfile(base + "-depth.bin", dtype=np.float32).reshape(meta["depth_height"], meta["depth_width"])
            pts = []
            for v in range(12, dep.shape[0], 24):
                for u in range(16, dep.shape[1], 32):
                    d = float(dep[v, u])
                    if 0.2 < d < 4:
                        U, V = u * meta["image_width"] / dep.shape[1], v * meta["image_height"] / dep.shape[0]
                        q = a[1] @ np.array([(U - meta["cx"]) / meta["fx"] * d, -(V - meta["cy"]) / meta["fy"] * d, -d, 1])
                        pts.extend(q[:3].round(4).tolist())
            msg["depth"] = pts
        sent = time.time()
        req = urllib.request.Request(url, json.dumps(msg).encode(), {"Content-Type": "application/json", "X-Pet-Token": TOKEN})
        try:
            with urllib.request.urlopen(req, timeout=2) as r:
                back = json.loads(r.read())
            for s in back.get("say", []):
                log("stand_in_heard_say", text=s["text"], to=s.get("to"))
        except Exception as e:
            log("stand_in_error", error=str(e)[:80])
        rtt = (time.time() - sent) * 1000
        seq += 1
        msg_next = max(0.0, 0.1 - (time.time() - sent))
        time.sleep(msg_next)
        with LIVE.lock:
            LIVE.rtt_phone.append(round(rtt, 1))


# ---------------------------------------------------------------- stand-in phone (--replay-voice): synthetic FOA
def replay_voice(seconds):
    """A fixed stand-in phone for E26's pipeline and its spoken guide: at a keyframe pose of the scan near the middle of the room
    it surveys six markers in the registered order (saying "Stay here" too early once, which must be refused), stays, then asks
    "Where am I?" three times from each marker (only the very first names the spot) and claps there: synthetic FOA (free field,
    noise 20 dB below, the speech-like test signal) encoded with the upright-phone axes R_H0, so calibration must pick R_H0.
    In view (within 30 deg of where the camera looks) it also reports camera sightings. Synthetic: a pipeline check only."""
    scan = ROOT / INFO["scan"]
    keys = []
    for f in sorted(scan.glob("k*-meta.json")):
        T = np.array(json.loads(f.read_text())["camera_transform"]).T
        if abs((-T[:3, 2])[1]) < 0.35:                                # looking roughly level
            keys.append(T)
    T_fix = min(keys, key=lambda T: np.hypot(*(ark_to_mj(T[:3, 3])[:2] - FREE_CENTRE)))
    phone = ark_to_mj(T_fix[:3, 3])
    fwd = C @ -T_fix[:3, 2]
    yaw = math.atan2(fwd[1], fwd[0])
    free = FLOOR & ~GRID["occupied"]
    spots = []
    for want in (0, 90, -45, -90, 145, -145):                         # E26 order: front, left, front right, right, behind l/r
        for rel, d in sorted(((want + da, d) for da in range(-60, 61, 10) for d in (2.0, 1.6, 2.4, 1.2, 2.8, 1.0, 0.8)),
                             key=lambda c: abs(c[0] - want) / 20 + abs(c[1] - 1.8)):
            xy = phone[:2] + d * np.array([math.cos(yaw + math.radians(rel)), math.sin(yaw + math.radians(rel))])
            if free[cell_of(*xy)] and all(np.hypot(*(xy - q)) > 0.6 for q, _ in spots):
                spots.append((xy, rel))
                break
    rate, rot = 16000, vd.R_H0.T @ T_fix[:3, :3].T @ C.T              # room vector -> FOA vector
    speech = 0.3 * vd.speechlike(rate, 2.0, seed=4)
    clap = np.random.default_rng(5).standard_normal(int(0.03 * rate)) * np.exp(-np.arange(int(0.03 * rate)) / (0.006 * rate)) * 0.5
    plan, t = [], 2.0                                                 # (phone s, what, data)
    for k, (xy, rel) in enumerate(spots):
        plan.append((t, "pose", xy))
        plan.append((t + 1.5, "heard", ("Mark", t + 0.9, t + 1.0)))
        t += 3.0
        if k == 1:                                                    # too early on purpose: the robot must refuse
            plan.append((t + 0.5, "heard", ("Stay here", t + 0.2, t + 0.4)))
            t += 2.0
    plan.append((t, "pose", None))
    plan.append((t + 1.5, "heard", ("Stay here", t + 0.9, t + 1.0)))
    t += 4.0
    per_spot = 3.0 * ASKS + 4.0
    audio_len = int((t + per_spot * len(spots) + 5) * rate)
    rng = np.random.default_rng(6)
    audio = rng.standard_normal((audio_len, 4)) * 0.003
    audio[:, 1:] /= np.sqrt(3)
    for k, (xy, rel) in enumerate(spots):
        foa = vd.simulate(speech, rate, (xy[0], xy[1], MOUTH_STANDING), phone, (1, 1, 1), rot=rot)
        for i in range(ASKS):                                         # first question names the spot, the rest do not
            s0 = t + 1.0 + 3.0 * i
            audio[int(s0 * rate):int(s0 * rate) + len(foa)] += foa
            words = f"Spot {SPOT_WORDS[k + 1]}, where am I?" if (i == 0 and k == 0) else "Where am I?"
            plan.append((s0 + 2.0 + 0.9, "heard", (words, s0 + 0.6, s0 + 1.9)))
        c0 = t + 1.0 + 3.0 * ASKS
        foa = vd.simulate(clap, rate, (xy[0], xy[1], 1.3), phone, (1, 1, 1), rot=rot)
        audio[int(c0 * rate):int(c0 * rate) + len(foa)] += foa
        plan.append((c0 + 0.8, "sound", c0))
        if abs(rel) < 30:
            plan += [(t + 0.5 + 0.5 * i, "person", xy) for i in range(16)]
        t += per_spot
    plan.sort(key=lambda p: p[0])
    pcm_all = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    url = f"http://127.0.0.1:{PORT}/live"
    began, seq, n, sent_to, pose, eid = time.time(), 0, 0, 0, T_fix, 0
    log("stand_in_voice", phone=[round(float(v), 3) for v in phone], yaw_deg=round(math.degrees(yaw), 1),
        spots=[[round(float(v), 3) for v in xy] for xy, _ in spots], rels=[r for _, r in spots])
    while time.time() - began < seconds:
        now_s = time.time() - began
        events = []
        while n < len(plan) and plan[n][0] <= now_s:
            _, what, dat = plan[n]
            n += 1
            if what == "pose":
                pose = T_fix.copy()
                if dat is not None:
                    pose[:3, 3] = mj_to_ark(np.array([dat[0], dat[1], 0.02]))
            elif what == "heard":
                events.append({"kind": "heard", "text": dat[0], "id": eid, "n": 10_000 + eid,
                               "t_first_ms": int(dat[1] * 1000), "t_last_ms": int(dat[2] * 1000)})
                eid += 1
            elif what == "sound":
                events.append({"kind": "sound", "label": "slap_smack", "conf": 0.95, "n": 20_000 + n,
                               "t_ms": int((dat - 0.3) * 1000), "dur_ms": 1000})
            elif what == "person":
                events.append({"kind": "person", "p": mj_to_ark(np.array([dat[0], dat[1], 1.1])).round(3).tolist(), "conf": 0.9,
                               "depth_m": 2.0, "t_ms": int(now_s * 1000), "n": 30_000 + n})
        upto = min(len(pcm_all), int(now_s * rate))
        chunk = [] if upto <= sent_to else [{"t0_ms": sent_to / rate * 1000, "rate": rate,
                                             "pcm": base64.b64encode(pcm_all[sent_to:upto].tobytes()).decode()}]
        sent_to = max(sent_to, upto)
        msg = {"seq": seq, "pose": pose.T.flatten().tolist(), "tracking": "normal", "relocalized": True, "events": events,
               "foa": chunk, "info": {"stand_in": "synthetic voice"}}
        req = urllib.request.Request(url, json.dumps(msg).encode(), {"Content-Type": "application/json", "X-Pet-Token": TOKEN})
        try:
            with urllib.request.urlopen(req, timeout=2) as r:
                for s_ in json.loads(r.read()).get("say", []):
                    log("stand_in_heard_say", text=s_["text"], to=s_.get("to"))
        except Exception as e:
            log("stand_in_error", error=str(e)[:80])
        seq += 1
        time.sleep(max(0.0, 0.1 - (time.time() - began - now_s)))


def foa_levels():
    """Level (dB) of each FOA channel W Y Z X over the last 2 s: silent dipoles (-inf / far below W) = no direction possible."""
    end = EARS.end_ms()
    w = EARS.window(end - 2000, end) if end is not None else None
    if w is None:
        return None
    return [round(float(20 * np.log10(np.sqrt(np.mean(w[:, k] ** 2)) + 1e-9)), 1) for k in range(4)]


# ---------------------------------------------------------------- main loop
def main():
    global ROOM_TREE
    LOG.parent.mkdir(exist_ok=True)
    ROOM_TREE = room_tree()
    srv = serve()
    cut = tasks.cutaway(ROOM_DIR)
    model, data = twin.scene(ROOM_DIR, [], cutaway=cut, extra=markers_xml())
    (sx, sy), _ = tasks.open_spot(GRID)
    q = data.joint("base").qpos
    q[0], q[1], q[3:7] = sx, sy, (1, 0, 0, 0)
    mujoco.mj_forward(model, data)
    bot.step(model, data, 0.5)
    log("start", room=ROOM_DIR.name, landmarks=[m["name"] for m in LANDMARKS], port=PORT, replay=REPLAY, film=FILM,
        window=WINDOW, robot=[round(sx, 3), round(sy, 3)], passable_cells=int(PASSABLE.sum()))
    print(f"live room: {ROOM_DIR.name}, {len(LANDMARKS)} named places, listening on port {PORT}; log {LOG.relative_to(ROOT)}",
          flush=True)
    drv = Driver()
    mind = Mind(model, data, drv)
    viewer = None
    if WINDOW:
        from mujoco import viewer as mjviewer
        viewer = mjviewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
        with viewer.lock():
            viewer.opt.geomgroup[4], viewer.opt.geomgroup[5] = 0, 1
            fl = np.argwhere(FLOOR)
            mid = ORIGIN + (fl.mean(axis=0) + 0.5) * CELL
            viewer.cam.lookat[:] = (mid[0], mid[1], 0.2)
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 5.2, -90, -62
    film = Film(model, ROOT / "build" / "live" / STAMP / "frames") if FILM else None
    if REPLAY:
        threading.Thread(target=replay, args=(REPLAY, SECONDS or 130), daemon=True).start()
    if REPLAY_VOICE:
        threading.Thread(target=replay_voice, args=(SECONDS or 80,), daemon=True).start()
    smooth = {}
    wall0, sim0 = time.time(), data.time
    last_view = last_film = last_ctl = last_rt = 0.0
    rt_wall, rt_sim, dropped, steps = time.time(), data.time, 0.0, 0
    ctl_dt = 0.02
    try:
        while True:
            now = time.time()
            if SECONDS and now - wall0 > SECONDS + 2:
                break
            if viewer is not None and not viewer.is_running():
                break
            target = now - wall0
            lag = target - (data.time - sim0)
            if lag > 0.5:                                             # the Mac fell behind: do not race, drop the time
                wall0 += lag - 0.05
                dropped += lag - 0.05
            end = min(target, data.time - sim0 + 0.1)
            while data.time - sim0 < end:
                if data.time - last_ctl >= ctl_dt:
                    last_ctl = data.time
                    drv.tick(data)
                mujoco.mj_step(model, data)
                steps += 1
            with LIVE.lock:
                events, LIVE.events = LIVE.events, []
                T = None if LIVE.pose is None else LIVE.pose.copy()
                stale = time.time() - LIVE.pose_at if LIVE.pose_at else None
                tracking, reloc = LIVE.tracking, LIVE.relocalized
            for e in events:
                if e.get("kind") == "heard" and e.get("text"):
                    mind.heard(e["text"], e.get("id"), e)
                elif e.get("kind") == "sound":
                    where = person_xy(T) if T is not None else bot.axle_pose(data)[:2]
                    mind.sound(e.get("label", ""), e.get("conf", 0), where, e)
                elif e.get("kind") == "spoke":
                    mind.spoke.append((e.get("t0_ms", 0), e.get("t1_ms", 0)))
                elif e.get("kind") == "person":
                    log("person_seen", p=[round(float(v), 3) for v in ark_to_mj(e["p"])], conf=e.get("conf"),
                        depth_m=e.get("depth_m"), t_ms=e.get("t_ms"))
            VIEW["fixed"], VIEW["spots"] = mind.fixed is not None, mind.spots
            if stale is not None and stale > 2.0 and mind.mode == "follow":
                mind.mode = "idle"
                drv.stop(data)
                log("link_lost", stale_s=round(stale, 1))
            mind.tick()
            update_markers(model, data, smooth)
            if now - last_rt > 5:
                rtf = (data.time - rt_sim) / max(1e-6, now - rt_wall) if last_rt else None
                with LIVE.lock:
                    rx = LIVE.rx
                    errs = [e[1] for e in LIVE.depth_err[-5:]]
                if last_rt:
                    log("tick", realtime_factor=round(rtf, 3), dropped_s=round(dropped, 2), rx=rx, mode=mind.mode,
                        tracking=tracking, relocalized=reloc, depth_med_m=round(float(np.median(errs)), 4) if errs else None,
                        foa_s=round((EARS.end_ms() - EARS.t0_ms) / 1000, 1) if EARS.rate else None, foa_chunks=EARS.chunks,
                        foa_late=EARS.late, foa_filled_s=round(EARS.filled / EARS.rate, 2) if EARS.rate else None,
                        fixed=mind.fixed is not None, spots=len(mind.spots), foa_db=foa_levels())
                rt_wall, rt_sim, last_rt = now, data.time, now
            with LIVE.lock:
                errs = [e[1] for e in LIVE.depth_err[-3:]]
                rtts = LIVE.rtt_phone[-20:]
            VIEW["status"] = (f"phone: {tracking}{' (found its place)' if reloc else ''}"
                              + (f"   link {np.median(rtts):.0f} ms" if rtts else "")
                              + (f"   LiDAR vs room copy {np.median(errs) * 100:.1f} cm" if errs else "")
                              + f"   robot: {'staying put (listening)' if mind.fixed is not None else mind.mode}"
                              + (f"   ears: 4-channel, {len(mind.spots)} markers" if EARS.rate else ""))
            if viewer is not None and now - last_view > 1 / 30:
                last_view = now
                # set_texts must NOT be called inside viewer.lock(): it waits for the window's drawing thread, which waits for
                # the same lock (deadlocked the first walking run of E25 after 10 s). robot_v3._watch calls it the same way.
                try:
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      f'You: "{VIEW["heard"]}"' if VIEW["heard"] else "Live room copy",
                                      f'Robot: "{VIEW["answer"]}"\n{VIEW["status"]}'))
                except Exception:
                    pass
                viewer.sync()
            if film is not None and data.time - last_film >= 0.1:
                last_film = data.time
                film.frame(data, VIEW["status"])
            time.sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        EARS.close()
        summary(film, dropped)
        if viewer is not None:
            viewer.close()


def summary(film, dropped):
    rows = [json.loads(l) for l in LOG.read_text().splitlines()] if LOG.exists() else []
    with LIVE.lock:
        rx_t = np.array(LIVE.rx_times)
        rtts = list(LIVE.rtt_phone)
        depth = list(LIVE.depth_err)
        info = dict(LIVE.phone_info)
    out = {"log": str(LOG.relative_to(ROOT)), "messages": int(len(rx_t)), "phone_info": info,
           "gap_ms_median": round(float(np.median(np.diff(rx_t)) * 1000), 1) if len(rx_t) > 2 else None,
           "gap_ms_p95": round(float(np.percentile(np.diff(rx_t), 95) * 1000), 1) if len(rx_t) > 2 else None,
           "rtt_ms_median": round(float(np.median(rtts)), 1) if rtts else None,
           "rtt_ms_p95": round(float(np.percentile(rtts, 95)), 1) if rtts else None,
           "depth_checks": len(depth),
           "depth_median_m_relocalized": round(float(np.median([d[1] for d in depth if d[2]])), 4) if any(d[2] for d in depth) else None,
           "depth_median_m_not_relocalized": round(float(np.median([d[1] for d in depth if not d[2]])), 4) if any(not d[2] for d in depth) else None,
           "intents": [{k: r.get(k) for k in ("text", "intent", "how")} for r in rows if r["kind"] == "intent"],
           "jobs": [{k: v for k, v in r.items() if k not in ("t", "kind")} for r in rows if r["kind"] == "job_done"],
           "says": [r["text"] for r in rows if r["kind"] == "say"],
           "realtime_factor_median": round(float(np.median([r["realtime_factor"] for r in rows if r["kind"] == "tick"])), 3)
           if any(r["kind"] == "tick" for r in rows) else None, "dropped_s": round(dropped, 2)}
    voice = [r for r in rows if r["kind"] == "voice" and "az_err" in r]
    if EARS.rate or voice:
        med = lambda xs: round(float(np.median(xs)), 2) if len(xs) else None
        test = [r for r in voice if not r.get("calibration_sentence")]
        heard = [r for r in test if r["of"] == "heard"]
        claps = [r for r in test if r["of"] == "sound"]
        out["voice"] = {
            "foa_wav": str(EARS.path.relative_to(ROOT)) if EARS.rate else None, "foa_chunks": EARS.chunks,
            "foa_late": EARS.late, "foa_filled_s": round(EARS.filled / EARS.rate, 2) if EARS.rate else None,
            "estimates": sum(1 for r in rows if r["kind"] == "voice"),
            "no_usable_sound": sum(1 for r in rows if r["kind"] == "voice" and r.get("result")),
            "calibrated": next(({k: r[k] for k in ("rotation", "mean_err_deg", "second_best_deg", "h0")} for r in rows
                                if r["kind"] == "calibrated"), None),
            "test_sentences": len(heard), "spots_heard": sorted({r["spot"] for r in heard}),
            "az_err_deg_median": med([abs(r["az_err"]) for r in heard]),
            "az_err_deg_worst": max((abs(r["az_err"]) for r in heard), default=None),
            "front_back_share": round(sum(abs(r["az_err"]) > 90 for r in heard) / len(heard), 2) if heard else None,
            "ahead_err_deg_median": med([abs(r["ahead_err"]) for r in heard]),
            "plain_az_err_deg_median": med([abs(r["plain_az_err"]) for r in heard if "plain_az_err" in r]),
            "claps": len(claps), "clap_az_err_deg_median": med([abs(r["az_err"]) for r in claps]),
            "place_err_m_median": med([r["place_err"] for r in heard]),
            "centre_err_m_median": med([r["centre_err"] for r in heard]),
            "seen_err_m_median": med([r["seen_err"] for r in test if "seen_err" in r]),
            "seen_sentences": sum(1 for r in test if "seen_err" in r)}
    log("summary", **out)
    print(json.dumps(out, indent=1))
    if film is not None and film.n:
        mp4 = film.folder.parent / "live.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", str(film.folder / "%05d.jpg"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", str(mp4)], check=False)
        print(f"film: {mp4.relative_to(ROOT)} ({film.n} frames)")


if __name__ == "__main__":
    main()
