#!/usr/bin/env python3
"""Summarise RobotBrain logs.

  tools/summarize.py logs/run-20261204-201500.log     (captured over the cable)
  tools/summarize.py logs/phone/Documents/*.jsonl     (pulled from the phone)

Prints model speed per thermal state: median and worst case, never the best run.
"""
import json
import statistics
import sys
from collections import defaultdict


def events(path):
    with open(path, errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith("BRAIN "):
                line = line[6:]
            if not line.startswith("{"):
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def main(paths):
    if not paths:
        sys.exit(__doc__)
    for path in paths:
        records = list(events(path))
        print(f"\n== {path}: {len(records)} events")
        for record in records:
            name = record.get("event")
            if name == "app_start":
                print(f"device {record.get('device')}  {record.get('os')}  "
                      f"RAM {record.get('ram_mb')} MB  low power: {record.get('low_power')}")
            elif name == "model_loaded":
                print(f"model {record.get('model')} loaded in {record.get('load_ms')} ms, "
                      f"free memory after load {record.get('mem_free_mb')} MB")
            elif name in ("thermal_change", "memory_warning", "error"):
                detail = record.get("message", "")
                print(f"  [{record.get('uptime_s')} s] {name}: thermal={record.get('thermal')} {detail}")

        runs = [r for r in records if r.get("event") == "generate" and not r.get("cancelled")]
        if not runs:
            print("no completed generations")
            continue
        by_thermal = defaultdict(list)
        for run in runs:
            by_thermal[run.get("thermal", "?")].append(run)
        by_thermal["ALL"] = runs
        print(f"{'thermal':9} {'n':>4} {'ttft ms med':>12} {'ttft ms max':>12} "
              f"{'tok/s med':>10} {'tok/s min':>10} {'out tok med':>12} {'free MB min':>12}")
        for state, group in by_thermal.items():
            ttft = [g["ttft_ms"] for g in group]
            speed = [g["gen_tok_per_s"] for g in group]
            tokens = [g["gen_tokens"] for g in group]
            memory = [g["mem_free_mb"] for g in group]
            print(f"{state:9} {len(group):>4} {statistics.median(ttft):>12.0f} {max(ttft):>12} "
                  f"{statistics.median(speed):>10.1f} {min(speed):>10.1f} "
                  f"{statistics.median(tokens):>12.0f} {min(memory):>12}")
        span = runs[-1]["uptime_s"] - runs[0]["uptime_s"]
        print(f"{len(runs)} generations over {span:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
