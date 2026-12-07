#!/usr/bin/env python3
"""Where does the time from the person's last sound to the pet's first sound go? Breaks every logged pet turn into stages.

  .venv/bin/python tools/pet/turn_stages.py logs/run-<time>.log [more logs] [--json out.json]

Uses only what the app already writes (events pet_ears_end, pet_turn_start, pet_turn). Stages in ms (experiment E6):
  wait     sound stopped -> the ears declare the turn over            (pet_ears_end.after_sound_ms)
  hand     ears end -> turn starts                                    (difference of the two events' times)
  asked    turn start -> the request that gave the answer leaves for the Mac (remainder: to_first_sound - voice - mac_sentence).
           NEGATIVE = it had already left that long before the turn ended ("answering early" had a head start)
  first    request -> first piece of the answer                       (mac_first_ms)
  sentence first piece -> first whole sentence                        (mac_sentence_ms - mac_first_ms)
  voice    sentence handed to the voice -> first sound                (first_sound_ms)
"sum" is the six stages added; "logged" is last_word_to_sound_ms; they should agree. "guessed" = the answer came from a question sent
while the person was still talking (every change of the heard words drops the old question and asks again).
"""
import json
import statistics as st
import sys
from datetime import datetime

STAGES = ["wait", "hand", "asked", "first", "sentence", "voice"]


def when(e):
    return datetime.fromisoformat(e["t"].replace("Z", "+00:00")).timestamp() * 1000


def turns(path):
    events = [json.loads(l[6:]) for l in open(path, errors="replace") if l.startswith("BRAIN {")]
    out, end, start = [], None, None
    for e in events:
        if e["event"] == "pet_ears_end":
            end = e
        elif e["event"] == "pet_turn_start":
            start = e
        elif e["event"] == "pet_turn":
            row = {"log": path.split("/")[-1], "n": len(out) + 1, "heard": e["heard"], "brain_kind": e["brain"], "guessed": e.get("guessed", False),
                   "logged": e.get("last_word_to_sound_ms", 0), "reason": (end or {}).get("reason", ""), "pictures": e.get("pictures", 0)}
            if end and start and end.get("heard") == e["heard"]:
                voice = e["first_sound_ms"]
                brain = e["to_first_sound_ms"] - voice
                row.update(wait=end["after_sound_ms"], hand=round(when(start) - when(end)), voice=voice, brain=brain)
                if e["brain"] == "mac" and e["mac_sentence_ms"]:
                    row.update(first=e["mac_first_ms"], sentence=e["mac_sentence_ms"] - e["mac_first_ms"], asked=brain - e["mac_sentence_ms"],
                               guesses=e.get("guesses", 0), mac_own=e.get("mac_own_ms", 0))
                row["sum"] = row["wait"] + row["hand"] + brain + voice
            out.append(row)
            end = start = None
    return out


def rank_corr(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    a, b = ranks(xs), ranks(ys)
    ma, mb = st.mean(a), st.mean(b)
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / den if den else 0.0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    save = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    if save:
        args.remove(save)
    everything = []
    for path in args:
        rows = turns(path)
        everything += rows
        print(f"\n{path}: {len(rows)} turns")
        print(f"{'n':>2} {'wait':>5} {'hand':>5} {'asked':>6} {'first':>5} {'sent.':>5} {'voice':>5} {'sum':>5} {'logged':>6}  kind")
        for r in rows:
            kind = ("guessed " if r["guessed"] else "") + r["brain_kind"] + ("" if "sum" in r else " (no ears event: left out)") \
                   + (f", ended by: {r['reason']}" if r["reason"] else "") + (f", {r['pictures']} picture" if r["pictures"] else "")
            cell = lambda k: f"{r[k]:>5}" if k in r else "    -"
            print(f"{r['n']:>2} {cell('wait')} {cell('hand')} {cell('asked'):>6} {cell('first')} {cell('sentence')} {cell('voice')} {cell('sum')} {r['logged']:>6}  {kind}")
        full = [r for r in rows if "asked" in r and r["reason"] == "model"]
        off = [r for r in rows if "sum" in r and abs(r["sum"] - r["logged"]) > 50]
        print(f"stages do not add up to the logged total (more than 50 ms off) on {len(off)} of {len([r for r in rows if 'sum' in r])} turns")
        if full:
            print(f"Mac turns ended by the turn-end model: {len(full)}. median (smallest to largest) per stage:")
            for k in STAGES + ["sum"]:
                v = sorted(r[k] for r in full)
                print(f"  {k:9} {st.median(v):6.0f}  ({v[0]}-{v[-1]})")
            if len(full) >= 6:
                print("does a stage grow during the talk? rank correlation with the turn number: "
                      + ", ".join(f"{k} {rank_corr([r['n'] for r in full], [r[k] for r in full]):+.2f}" for k in STAGES + ["sum"]))
            early = [r for r in full if r["asked"] < 0]
            print(f"head start: the question had left before the turn ended on {len(early)} of {len(full)} turns"
                  + (f" (by {sorted(-r['asked'] for r in early)} ms)" if early else ""))
    if save:
        json.dump(everything, open(save, "w"), indent=1)
