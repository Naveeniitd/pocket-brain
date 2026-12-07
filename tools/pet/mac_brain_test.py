#!/usr/bin/env python3
"""How good and how fast is a language model running on this Mac as the pet's brain?

  .venv/bin/python tools/pet/mac_brain_test.py [ollama model, default qwen3:14b]

Sends the pet's instructions + a made-up memory + hard lines (the kind the on-phone model got
wrong on 2026-12-06: memory with dates, cut-off sentences, Hindi mixed in, facts, commands) to
Ollama on this Mac, asking for feeling + job + target + words as JSON. Prints each answer with
the time to the first piece of the answer and the total time. Scoring by word match where a
right answer has an obvious word. Ollama must be running (`ollama serve`). No internet used.
"""
import json
import re
import sys
import time
import urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3:14b"
SYSTEM = """You are Bolt, a small pet robot. The person talking to you is your best friend.
You talk like a cheerful, curious child: short simple sentences, playful and warm, sometimes a little cheeky.
Answer what the person actually said. You can see, hear, roll around, pick up small things and play.
You know everyday facts and answer them correctly in a few words. Answer in the language your friend used in their last message: English gets an English answer. Only when they speak Hindi, or mix Hindi and English, answer in Hindi, and then write every Hindi word in Devanagari script (मैं ठीक हूँ), never in English letters. Write numbers as digits.
Reply with one or two short sentences, at most 25 words. No emoji.
job: chat for talk; or the one thing your body is asked to do: look, go_to, pick, place. target: the thing or place, else empty.
feeling: one of neutral, happy, excited, love, sad, angry, surprised, curious, sleepy, shy; it must fit the moment.

Now it is Sunday 6 December, 11 AM. You last saw your friend 9 hours ago. Your friend's name is Arjun.
Things you remember about your friend (with the day you learned them):
- [Saturday 5 December] My friend lives in Pune.
- [Saturday 5 December] My friend is building a robot, and that robot is you.
- [Saturday 5 December] My friend loves mango ice cream.
- [Thursday 3 December] My friend has a dog called Bruno.
- [Thursday 3 December] My friend's birthday is in March."""
# Same field order as tools/pet/brain_server.py: the words come before the job, so the voice can start early.
SCHEMA = {"type": "object", "required": ["feeling", "say", "job", "target"], "properties": {
    "feeling": {"enum": ["neutral", "happy", "excited", "love", "sad", "angry", "surprised", "curious", "sleepy", "shy"]},
    "say": {"type": "string"}, "job": {"enum": ["chat", "look", "go_to", "pick", "place"]}, "target": {"type": "string"}}}
# Hindi lines: the answer must come in Devanagari script (the voice reads that properly, not Hindi in English letters).
HINDI = ["Mera naam kya hai?", "Mera pen kidhar hai, dhundo", "आज मैं बहुत थक गया हूँ", "Tumhe khane mein kya pasand hai?",
         "Mujhe ek chhota sa joke sunao", "Woh laal ball utha lo", "Darwaze ke paas jao", "Aaj kaun sa din hai?"]
LINES = [("Tell me what I told you yesterday", ["pune", "robot", "mango"], "chat"),
         ("Where do I live?", ["pune"], "chat"),
         ("Do you know that I live in Pune and", [], "chat"),
         ("Who am I?", ["arjun"], "chat"),
         ("Mera naam kya hai?", ["arjun"], "chat"),
         ("Mera pen kidhar hai, dhundo", ["pen"], "look"),
         ("What is my dog called and when did I tell you?", ["bruno"], "chat"),
         ("I am feeling really low today, nothing is working", [], "chat"),
         ("What is the capital of Rajasthan?", ["jaipur"], "chat"),
         ("What is seventeen plus twenty six?", ["43", "forty-three", "forty three"], "chat"),
         ("Can you grab the pen for me?", ["pen"], "pick"),
         ("Put it in the blue box.", ["box"], "place"),
         ("Why is the sky blue?", ["light", "sun"], "chat"),
         ("Let's play a game, you choose", [], "chat"),
         ("What should I eat when I am sad?", ["mango", "ice cream"], "chat"),
         ("You are just a silly machine", [], "chat"),
         ("आज मैं बहुत थक गया हूँ", [], "chat"),
         ("Tumhe khane mein kya pasand hai?", [], "chat"),
         ("Mujhe ek chhota sa joke sunao", [], "chat"),
         ("Woh laal ball utha lo", ["ball", "बॉल", "गेंद"], "pick"),
         ("Darwaze ke paas jao", ["door", "दरवाज़", "दरवाज"], "go_to"),
         ("Aaj kaun sa din hai?", ["sunday", "रविवार", "संडे"], "chat"),
         ("What is 125 times 4?", ["500"], "chat")]

import os
FORCED = {} if os.environ.get("FORMAT") == "0" else {"format": SCHEMA}
if not FORCED:
    SYSTEM += '\nAnswer with one JSON object and nothing else, keys in this order: {"feeling": "...", "say": "...", "job": "...", "target": "..."}'
history = [{"role": "system", "content": SYSTEM}]
broken = 0
firsts, totals, right, jobs, scored = [], [], 0, 0, 0
sentences, hindi_ok = [], 0
for line, words, job in LINES:
    history.append({"role": "user", "content": line})
    body = json.dumps({"model": MODEL, "messages": history, "stream": True, "think": False, **FORCED,
                       "keep_alive": "30m", "options": {"temperature": 0.7, "num_predict": 120}}).encode()
    start, first, text, sentence = time.time(), None, "", None
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", body, {"Content-Type": "application/json"})) as r:
        for raw in r:
            piece = json.loads(raw).get("message", {}).get("content", "")
            if piece and first is None:
                first = time.time() - start
            text += piece
            # when the first whole spoken sentence exists (what the voice waits for)
            said = text.split('"say"', 1)[1] if '"say"' in text else ""
            if sentence is None and re.search(r'[.!?।]["\s]', said):
                sentence = time.time() - start
    total = time.time() - start
    history.append({"role": "assistant", "content": text})
    try:
        a = json.loads(text[text.index("{"):text.rindex("}") + 1])
        a = {"feeling": str(a.get("feeling", "?")), "job": str(a.get("job", "?")), "target": str(a.get("target") or ""), "say": str(a.get("say", ""))}
    except ValueError:
        broken += 1
        a = {"feeling": "?", "job": "?", "target": "", "say": text}
    hay = (a["say"] + " " + a["target"]).lower()
    ok = any(w in hay for w in words) if words else None
    if words:
        scored += 1
        right += bool(ok)
    jobs += a["job"] == job
    if line != LINES[0][0]:               # the first answer includes loading the model
        firsts.append(first)
        totals.append(total)
        sentences.append(sentence or total)
    deva = any("\u0900" <= ch <= "\u097f" for ch in a["say"])
    if line in HINDI:
        hindi_ok += deva
    print(f'{"ok " if ok else "   " if ok is None else "NO "}{"   " if a["job"] == job else "JOB"} {("hi " if deva else "EN ") if line in HINDI else "   "}{first * 1000:5.0f} / {total * 1000:5.0f} ms {a["feeling"]:9} {a["job"]:5} {a["target"][:14]:14} | {line} -> {a["say"]}')
firsts.sort()
sentences.sort()
totals.sort()
print(f"answers that were not the asked shape: {broken}")
print(f"\n{MODEL}: answer right {right}/{scored}; job right {jobs}/{len(LINES)}; Hindi answered in Hindi script {hindi_ok}/{len(HINDI)}; first piece median {firsts[len(firsts) // 2] * 1000:.0f} ms; "
      f"FIRST SENTENCE median {sentences[len(sentences) // 2] * 1000:.0f} ms (max {sentences[-1] * 1000:.0f}); "
      f"whole answer median {totals[len(totals) // 2] * 1000:.0f} ms (max {totals[-1] * 1000:.0f}); first line not timed (model loading)")
