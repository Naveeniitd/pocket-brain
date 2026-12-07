#!/usr/bin/env bash
# One world-sensing run with the phone carried by hand.
#   tools/world/carry.sh [seconds, default 90] [noface] [scan|scan2] [--no-build]
# scan: photos and mesh for the room copy (BRAIN_WORLD_SCAN=1, see WorldSense.swift); walk slowly, about 0.3 m/s
# scan2: the same with high-resolution stills and on-screen guidance (BRAIN_WORLD_SCAN=2)
# Starts the app in mode BRAIN_WORLD (the screen says what to do: keep still on the mark, walk, put it back), waits,
# copies the phone's files to logs/phone/ and prints the numbers and a picture of the mapped room (tools/world/summary.py).
# The cable may be pulled after the app has started: the phone keeps its own log. Plug it in again before the copy.
set -euo pipefail
cd "$(dirname "$0")/../.."
seconds=90; extra=()
for a in "$@"; do
  case "$a" in
    noface) extra+=(--env BRAIN_WORLD_FACE=0) ;;
    scan) extra+=(--env BRAIN_WORLD_SCAN=1) ;;
    scan2) extra+=(--env BRAIN_WORLD_SCAN=2) ;;
    --no-build) extra+=(--no-build) ;;
    *) seconds="$a" ;;
  esac
done
tools/run.sh --seconds $((seconds + 20)) --env "BRAIN_WORLD=$seconds" ${extra[@]+"${extra[@]}"} || true
for try in 1 2 3 4 5 6; do
  if tools/pull-logs.sh > /dev/null 2>&1; then break; fi
  echo "waiting for the phone (plug it in and unlock it) ..."; sleep 10
done
.venv/bin/python tools/world/summary.py
