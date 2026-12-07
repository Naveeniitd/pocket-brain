#!/usr/bin/env python3
"""Does the pet get slower in a long talk? 30 typed lines to the real app with the Mac brain (experiment E8).

  .venv/bin/python tools/pet/test_long_talk.py [sliding|blocks ...]      default: sliding blocks     --no-build: do not rebuild

For each way of keeping history (app setting BRAIN_PET_HISTORY) one launch with the 30 lines of tools/pet/long_talk.json (our own
SYNTHETIC lines; typed, cameras off). Reports the time from the request to the Mac's first piece (`mac_first_ms`) per turn.
Phone plugged in and unlocked, same Wi-Fi as the Mac. About 5 minutes per way. Log: logs/long-talk-<time>.json
"""
import glob
import json
import os
import statistics as st
import subprocess
import sys
import time

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
lines = json.load(open(os.path.join(root, "tools/pet/long_talk.json")))
ways = [a for a in sys.argv[1:] if a in ("sliding", "blocks")] or ["sliding", "blocks"]
build = [] if "--no-build" not in sys.argv else ["--no-build"]
out = {}
for i, way in enumerate(ways):
    subprocess.run(["pkill", "-f", "brain_server.py"], check=False)      # a fresh server: nothing remembered from the run before
    time.sleep(1)
    subprocess.run([os.path.join(root, "tools/pet/run_mac_brain.sh"), *(build if i == 0 else ["--no-build"]), "--seconds", "420",
                    "--env", "BRAIN_PET_SAY=" + json.dumps(lines), "--env", "BRAIN_PET_LOOK=0", "--env", "BRAIN_PET_OWNER_CHECK=0",
                    "--env", f"BRAIN_PET_HISTORY={way}"], cwd=root, check=True, stdout=subprocess.DEVNULL)
    log = sorted(glob.glob(os.path.join(root, "logs/run-*.log")))[-1]
    events = [json.loads(l[6:]) for l in open(log, errors="replace") if l.startswith("BRAIN {")]
    turns = [e for e in events if e["event"] == "pet_turn"]
    cuts = [{k: e[k] for k in ("kept_exchanges", "warm_ok", "warm_ms")} for e in events if e["event"] == "pet_history_cut"]
    first = [t["mac_first_ms"] for t in turns]
    out[way] = {"log": os.path.basename(log), "first_ms": first, "brains": [t["brain"] for t in turns], "cuts": cuts,
                "memory_kept_after_turn": [n for n, e in enumerate(events) if e["event"] == "pet_memory" and e.get("kept")],
                "thermal": sorted({e.get("thermal", "") for e in turns})}
    early, late = first[1:12], first[13:]
    print(f"{way:8} {len(turns)}/{len(lines)} turns, brains {sorted(set(out[way]['brains']))}, thermal {out[way]['thermal']}, log {out[way]['log']}")
    print("  first piece by turn (ms): " + " ".join(str(v) for v in first))
    if early and late:
        print(f"  turns 2-12: median {st.median(early):.0f} ({min(early)}-{max(early)});  turns 14-{len(first)}: median {st.median(late):.0f} "
              f"({min(late)}-{max(late)});  ratio {st.median(late) / st.median(early):.2f};  turns from 14 on above 2x the early median: "
              f"{[n + 14 for n, v in enumerate(late) if v > 2 * st.median(early)]}")
    print(f"  history cuts: {cuts}", flush=True)
path = os.path.join(root, "logs", f"long-talk-{time.strftime('%Y%m%d-%H%M%S')}.json")
json.dump(out, open(path, "w"), indent=1)
print("log:", path)
