#!/usr/bin/env python3
"""The pet's brain on the Mac. The phone sends the conversation, the Mac's language model
answers, the answer streams back over the local network. No internet.

  .venv/bin/python tools/pet/brain_server.py [ollama model, default qwen3:14b]

- Listens on port 8765 on the local network. Only requests that carry the secret in
  build/pet-brain-token (made on first start; tools/pet/run_mac_brain.sh gives it to the app) are served.
- POST /chat  {"messages": [...]}  -> lines of JSON as the answer is made (Ollama's stream),
  the last line carries the Mac's own timings. GET /ping -> "ok" (no model work).
- The model runs in Ollama on this Mac (must be running: `ollama serve`), kept loaded.
"""
import base64
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# gemma4:12b since 2026-12-06: better answers, twice as fast as qwen3:14b in our test, and it takes pictures.
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemma4:12b"
PORT = 8765
TOKEN_FILE = os.path.join(ROOT, "build", "pet-brain-token")
if not os.path.exists(TOKEN_FILE):
    with open(TOKEN_FILE, "w") as f:
        f.write(secrets.token_hex(16))
    os.chmod(TOKEN_FILE, 0o600)
TOKEN = open(TOKEN_FILE).read().strip()
# Field order = writing order: feeling (face changes), say (voice starts), then the job details.
SCHEMA = {"type": "object", "required": ["feeling", "say", "job", "target"], "properties": {
    "feeling": {"enum": ["neutral", "happy", "excited", "love", "sad", "angry", "surprised", "curious", "sleepy", "shy"]},
    "say": {"type": "string"}, "job": {"enum": ["chat", "look", "go_to", "pick", "place"]}, "target": {"type": "string"}}}


# Ollama's MLX runner (used for gemma4 here) cannot force the answer shape: then it is asked for in words.
FORCE = True
SHAPE = ('\nAnswer with one JSON object and nothing else, keys in this order: {"feeling": one of neutral, happy, excited, love, sad, '
         'angry, surprised, curious, sleepy, shy; "say": what you say aloud; "job": one of chat, look, go_to, pick, place; "target": "..."}')
EYES = os.path.join(ROOT, "build", "pet-eyes")
# Test switches (experiment E10), off unless set: PET_BRAIN_SLOW_AT=N makes the N-th chat request wait 6 s before answering;
# PET_BRAIN_STOP_AT=N makes the server stop itself at the N-th chat request (as if the Mac went away).
SLOW_AT = int(os.environ.get("PET_BRAIN_SLOW_AT", "0"))
STOP_AT = int(os.environ.get("PET_BRAIN_STOP_AT", "0"))
CHATS = [0]           # the last pictures the phone sent, for checking by eye


def ollama(messages, stream=True, predict=140):
    if not FORCE and messages and messages[0].get("role") == "system":
        messages = [dict(messages[0], content=messages[0]["content"] + SHAPE)] + messages[1:]
    body = json.dumps({"model": MODEL, "messages": messages, "stream": stream, "think": False, **({"format": SCHEMA} if FORCE else {}),
                       "keep_alive": -1, "options": {"temperature": 0.8, "num_predict": predict, "num_ctx": 8192}}).encode()
    return urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", body,
                                                         {"Content-Type": "application/json"}), timeout=60)


class Brain(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"          # keeps the connection open between turns

    def log_message(self, *_):
        pass

    def allowed(self):
        if secrets.compare_digest(self.headers.get("X-Pet-Token", ""), TOKEN):
            return True
        self.send_response(403)
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def do_GET(self):
        if not self.allowed():
            return
        body = json.dumps({"ok": True, "model": MODEL}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def point(self, asked):
        """{"query": "the pen", "picture": base64 JPEG} -> {"text": the model's answer, "mac_ms": time here}.
        Asked the way that worked on the public benchmark (EXPERIMENTS E2): the answer is [{"point": [y, x], ...}] on 0-1000."""
        began = time.time()
        body = json.dumps({"model": MODEL, "stream": False, "think": False, "keep_alive": -1,
                           "messages": [{"role": "user", "content": f"Locate the points of {asked['query']}.", "images": [asked["picture"]]}],
                           "options": {"temperature": 0, "num_predict": 200, "num_ctx": 8192}}).encode()
        code = 200
        try:
            with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", body,
                                                               {"Content-Type": "application/json"}), timeout=60) as r:
                text = json.loads(r.read())["message"]["content"]
        except Exception as error:
            text, code = str(error), 500
        os.makedirs(EYES, exist_ok=True)
        with open(os.path.join(EYES, "point.jpg"), "wb") as f:
            f.write(base64.b64decode(asked["picture"]))
        out = json.dumps({"text": text, "mac_ms": int((time.time() - began) * 1000)}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)
        print(f"point query={asked['query']!r} all_ms={int((time.time() - began) * 1000)} {'ok' if code == 200 else 'error'}", flush=True)

    def do_POST(self):
        if not self.allowed():
            return
        asked = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if self.path.rstrip("/").endswith("/point"):
            return self.point(asked)
        CHATS[0] += 1
        if CHATS[0] == STOP_AT and asked.get("predict", 140) != 1:
            print(f"test switch: stopping at chat request {CHATS[0]}", flush=True)
            os._exit(0)
        if CHATS[0] == SLOW_AT:
            print(f"test switch: chat request {CHATS[0]} waits 6 s", flush=True)
            time.sleep(6)
        # Pictures from the phone's cameras ({"back": base64 JPEG, "front": ...}) go with the newest message.
        pictures = asked.get("pictures") or {}
        began = time.time()
        if pictures:
            asked["messages"][-1]["images"] = list(pictures.values())
            os.makedirs(EYES, exist_ok=True)
            for name, data in pictures.items():
                if name in ("back", "front"):
                    with open(os.path.join(EYES, name + ".jpg"), "wb") as f:
                        f.write(base64.b64decode(data))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def send(line):
            self.wfile.write(f"{len(line):x}\r\n".encode() + line + b"\r\n")
            self.wfile.flush()
        first, end = None, "whole"
        try:
            with ollama(asked["messages"], predict=int(asked.get("predict", 140))) as answer:   # predict 1 = a warm-up (PetMacBrain.warm)
                for line in answer:
                    first = first or time.time()
                    send(line)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            end = "dropped"
            # The phone dropped this question (the person kept talking). Leaving the `with` closes
            # the model's stream, which makes Ollama stop writing the unwanted answer.
            self.close_connection = True
        except Exception as error:                      # the phone falls back to its own model
            end = "error"
            send(json.dumps({"error": str(error)}).encode() + b"\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        # one line per question, for measuring: which cameras, time to the first piece and in all
        print(f"asked pictures={'+'.join(pictures) or 'none'} first_ms={int(((first or time.time()) - began) * 1000)} "
              f"all_ms={int((time.time() - began) * 1000)} {end}", flush=True)


if __name__ == "__main__":
    print(f"loading {MODEL} ...", flush=True)
    try:
        ollama([{"role": "user", "content": "hi"}], stream=False, predict=20).read()
    except urllib.error.HTTPError as error:
        if error.code != 501:
            raise
        FORCE = False
        ollama([{"role": "user", "content": "hi"}], stream=False, predict=20).read()
    print("answer shape:", "forced" if FORCE else "asked for in words", flush=True)
    print(f"pet brain ready on port {PORT} with {MODEL}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Brain).serve_forever()
