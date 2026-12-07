#!/usr/bin/env python3
"""How fast and how right is a vision model on this Mac when the pet asks "what do you see?"

  .venv/bin/python tools/pet/mac_vision_test.py <ollama model> <picture> [picture ...]

Each picture is sent at three sizes (long side 448, 768, 1024) with the pet's answer shape.
Prints the time to the first piece, the first sentence and the whole answer. Ollama must be running.
"""
import base64
import io
import json
import re
import sys
import time
import urllib.request

from PIL import Image

MODEL = sys.argv[1]
SYSTEM = ("You are Bolt, a small pet robot with a camera. You talk like a cheerful, curious child. "
          "The picture is what your camera sees right now. Say only what is really in the picture. "
          "Reply with one or two short sentences, at most 25 words. No emoji.")
SCHEMA = {"type": "object", "required": ["feeling", "say", "things"], "properties": {
    "feeling": {"enum": ["neutral", "happy", "excited", "surprised", "curious"]}, "say": {"type": "string"},
    "things": {"type": "array", "items": {"type": "string"}}}}


import os
FORCED = {} if os.environ.get("FORMAT") == "0" else {"format": SCHEMA}
if not FORCED:
    SYSTEM += ' Answer with one JSON object and nothing else: {"feeling": one of neutral/happy/excited/surprised/curious, "say": "...", "things": ["...", ...]}'


def ask(picture, side, question):
    image = Image.open(picture).convert("RGB")
    image.thumbnail((side, side))
    data = io.BytesIO()
    image.save(data, "JPEG", quality=80)
    body = json.dumps({"model": MODEL, "stream": True, "think": False, **FORCED, "keep_alive": "30m",
                       "options": {"temperature": 0.3, "num_predict": 140},
                       "messages": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": question, "images": [base64.b64encode(data.getvalue()).decode()]}]}).encode()
    start, first, sentence, text = time.time(), None, None, ""
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", body, {"Content-Type": "application/json"})) as r:
        for raw in r:
            piece = json.loads(raw).get("message", {}).get("content", "")
            if piece and first is None:
                first = time.time() - start
            text += piece
            said = text.split('"say"', 1)[1] if '"say"' in text else ""
            if sentence is None and re.search(r'[.!?]["\s]', said):
                sentence = time.time() - start
    total = time.time() - start
    try:
        a = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        a = {"say": text, "things": []}
    print(f"{side:5} px {len(data.getvalue()) // 1024:4} KB  first {first * 1000:5.0f}  sentence {(sentence or total) * 1000:5.0f}  whole {total * 1000:5.0f} ms | {a['say']} {a.get('things')}")


ask(sys.argv[2], 448, "Hello")          # loads the model; not a measurement
for picture in sys.argv[2:]:
    print(picture)
    for side in (448, 768, 1024):
        ask(picture, side, "What can you see?")
