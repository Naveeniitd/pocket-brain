#!/usr/bin/env python3
"""Sound samples of the Kokoro voice model for the pet, made on the Mac.

  .venv/bin/python tools/pet/voice_samples.py [voice ...]

For each voice: the plain voice, and the same pitched up (child-robot tone).
Files land in docs/voice/. Prints how long each took (Mac, not the phone).
"""
import sys
import time
from pathlib import Path

import numpy as np
import wave
from mlx_audio.tts.utils import load_model

TEXT = "Hi! I am Bolt, your little desk robot. Shall we tidy up together? I found a red block!"
VOICES = sys.argv[1:] or ["af_heart", "af_bella", "af_nicole", "af_sky", "bf_lily", "am_puck"]
UP = 1.22            # pitch factor for the child tone (about 3.4 semitones)
out = Path(__file__).resolve().parents[2] / "docs" / "voice"
out.mkdir(parents=True, exist_ok=True)


def save(path, audio):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(24000)
        f.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


model = load_model("mlx-community/Kokoro-82M-bf16")


def speak(voice, speed):
    start = time.time()
    parts = [np.array(r.audio) for r in model.generate(text=TEXT, voice=voice, speed=speed, lang_code=voice[0])]
    return np.concatenate(parts), time.time() - start


for voice in VOICES:
    audio, took = speak(voice, 1.0)
    save(out / f"{voice}.wav", audio)
    # Child tone: speak slower by UP, then play faster by UP: same length, higher pitch.
    slow, _ = speak(voice, 1 / UP)
    idx = np.arange(0, len(slow) - 1, UP)
    high = np.interp(idx, np.arange(len(slow)), slow)
    save(out / f"{voice}-child.wav", high)
    print(f"{voice}: {len(audio) / 24000:.1f} s of sound made in {took:.1f} s")
