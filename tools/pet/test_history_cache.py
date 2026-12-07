#!/usr/bin/env python3
"""Does cutting the conversation history make the Mac read the whole talk again? (experiment E7; Mac only, no phone)

  .venv/bin/python tools/pet/test_history_cache.py [runs, default 3]

A SYNTHETIC talk of our own: 24 short questions, asked one after another to gemma4:12b in Ollama with the pet's options. The model's
own answers are kept as history. Three ways to keep history are compared on the same questions:
  sliding  the last 12 exchanges (what the app does: PetMacBrain.reply, turns.suffix(24))
  blocks   keep everything until 24 exchanges, then cut to the last 12 at once
  all      never cut
Per turn: time from the request to the first piece of the answer, and Ollama's own count of prompt tokens it read.
Needs `ollama serve` with gemma4:12b loaded and nothing else big. Writes logs/history-cache-<time>.json.
"""
import json
import statistics as st
import sys
import time
import urllib.request

MODEL = "gemma4:12b"
SYSTEM = ("You are Pocket, a small pet robot that lives on a desk. Your head is a phone; its screen is your face. You have two wheels "
          "and one small hand. You are curious, warm and a little playful. You speak in short, simple sentences, never more than two. "
          "You talk like a friend, not like an assistant. If your friend speaks Hindi, answer in Hindi; otherwise in English. "
          "You can see with your cameras, hear with your microphones and move a little. You cannot lift heavy things. "
          "What you remember about your friend: they like tea in the morning; they work at a desk with a laptop; they have a sister; "
          "they are building you; their favourite colour is blue; they go for a walk in the evening; they like old film songs. "
          "Answer with what you say, then a line 'feeling: ' with one of calm, happy, curious, surprised, love, sleepy, shy. ") * 2
ASK = ["Hello, how are you today?", "What can you see on my desk?", "Tell me a short joke.", "What is your name?", "Do you like music?",
       "What colour do I like?", "Are you tired?", "What is two plus five?", "Can you wave at me?", "What do I drink in the morning?",
       "Say something nice.", "Do you remember my sister?", "What is the capital of France?", "Are you happy?", "What should I eat?",
       "Is it late?", "Do you like walks?", "Sing one line.", "What is your hand for?", "Who is building you?", "Tell me a fact.",
       "Are you bored?", "What do you want to do?", "Good night, Pocket."]


def ask(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "stream": True, "think": False, "keep_alive": -1,
                       "options": {"temperature": 0.8, "num_predict": 140, "num_ctx": 8192}}).encode()
    began, first, text, last = time.time(), None, "", {}
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", body, {"Content-Type": "application/json"}), timeout=120) as r:
        for line in r:
            piece = json.loads(line)
            got = piece.get("message", {}).get("content", "")
            if got and first is None:
                first = time.time()
            text += got
            last = piece
    return {"first_ms": round(((first or time.time()) - began) * 1000), "all_ms": round((time.time() - began) * 1000),
            "read_tokens": last.get("prompt_eval_count", 0), "read_ms": round(last.get("prompt_eval_duration", 0) / 1e6), "text": text}


def talk(policy, tag):
    turns, rows = [], []
    for n, q in enumerate(ASK, 1):
        if policy == "sliding":
            history = turns[-24:]
        elif policy == "blocks":
            if len(turns) >= 48:
                turns = turns[-24:]
            history = turns
        else:
            history = turns
        a = ask([{"role": "system", "content": f"(talk {tag}) " + SYSTEM}] + history + [{"role": "user", "content": q}])
        turns += [{"role": "user", "content": q}, {"role": "assistant", "content": a["text"]}]
        rows.append({"policy": policy, "run": tag, "turn": n, "history_exchanges": len(history) // 2, **{k: a[k] for k in ("first_ms", "all_ms", "read_tokens", "read_ms")}})
    return rows


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rows = []
    for run in range(runs):
        for policy in ("sliding", "blocks", "all"):
            got = talk(policy, f"{policy}-{run}-{int(time.time())}")
            rows += got
            print(f"run {run} {policy:8} first piece by turn: " + " ".join(f"{r['first_ms']}" for r in got), flush=True)
    print()
    for policy in ("sliding", "blocks", "all"):
        mine = [r for r in rows if r["policy"] == policy]
        early = sorted(r["first_ms"] for r in mine if 2 <= r["turn"] <= 12)
        late = sorted(r["first_ms"] for r in mine if 14 <= r["turn"] <= 24)
        read_early = st.median(r["read_tokens"] for r in mine if 2 <= r["turn"] <= 12)
        read_late = st.median(r["read_tokens"] for r in mine if 14 <= r["turn"] <= 24)
        print(f"{policy:8} first piece, turns 2-12: median {st.median(early):.0f} ms ({early[0]}-{early[-1]}); turns 14-24: median {st.median(late):.0f} ms "
              f"({late[0]}-{late[-1]}); ratio {st.median(late) / st.median(early):.2f}; prompt tokens reported, median: {read_early:.0f} -> {read_late:.0f}")
    out = f"logs/history-cache-{time.strftime('%Y%m%d-%H%M%S')}.json"
    json.dump(rows, open(out, "w"), indent=1)
    print(f"{runs} runs each, {len(ASK)} turns, SYNTHETIC talk, {MODEL}; log {out}")
