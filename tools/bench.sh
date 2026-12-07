#!/usr/bin/env bash
# Run one benchmark condition: wait for a cool phone, do N model runs, quit.
#
#   tools/bench.sh <label> [N] [--env KEY=VALUE ...]
#   tools/bench.sh units-ane 25 --env BRAIN_VISION_UNITS=ane
#
# Does not rebuild or reinstall: run tools/run.sh once first if code changed.
# Keep the phone plugged in, unlocked, untouched and pointed at the same scene.
# Prints the per-condition numbers, skipping the first 2 runs (warm-up).
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
label="$1"; shift
count=25
if [[ $# -gt 0 && "$1" != --* ]]; then count="$1"; shift; fi

tools/run.sh --no-build --seconds 900 --env BRAIN_WAIT_NOMINAL=1 \
  --env BRAIN_MAX_GENERATIONS="$count" "$@" > /dev/null
log="$(ls -t logs/run-*.log | head -1)"
mv "$log" "logs/bench-$label-$(date +%H%M%S).log"
log="$(ls -t logs/bench-"$label"-*.log | head -1)"

python3 - "$log" "$label" <<'PY'
import json, statistics as st, sys
path, label = sys.argv[1], sys.argv[2]
events = [json.loads(l[6:]) for l in open(path, errors="replace") if l.startswith("BRAIN {")]
runs = [e for e in events if e["event"] == "generate"][2:]
wait = next((e.get("waited_s") for e in events if e["event"] == "cooling_wait_end"), "-")
load = next((e for e in events if e["event"] == "model_loaded"), {})
done = any(e["event"] == "bench_done" for e in events)
if not runs:
    sys.exit(f"{label}: no runs in {path}")
med = lambda key: st.median(r[key] for r in runs)
thermal = sorted({r["thermal"] for r in runs})
print(f"{label:14} n={len(runs):3} units={load.get('vision_units','?'):4} "
      f"vision_ms med={med('vision_ms'):5.0f} max={max(r['vision_ms'] for r in runs):5} | "
      f"ttft_ms med={med('ttft_ms'):5.0f} max={max(r['ttft_ms'] for r in runs):5} | "
      f"tok/s med={med('gen_tok_per_s'):5.1f} | thermal={','.join(thermal)} "
      f"end={runs[-1]['thermal']} | cool_wait_s={wait} complete={done} | {path}")
PY
