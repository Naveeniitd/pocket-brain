#!/usr/bin/env bash
# One world-sensing run with the phone carried by hand.
#   tools/world/carry.sh [seconds, default 90 | stop] [noface] [scan|scan2] [--no-build]
# stop: no time limit (BRAIN_WORLD=stop); the carrier presses "Stop scan" on the phone when every room is covered. The cable
# may be pulled during the walk; this script waits (up to 3 h) until the phone has written summary.json, the scan's last file,
# then copies that one scan folder.
# scan: photos and mesh for the room copy (BRAIN_WORLD_SCAN=1, see WorldSense.swift); walk slowly, about 0.3 m/s
# scan2: the same with high-resolution stills and on-screen guidance (BRAIN_WORLD_SCAN=2)
# Starts the app in mode BRAIN_WORLD (the screen says what to do: keep still on the mark, walk, put it back), waits,
# copies the phone's files to logs/phone/ and prints the numbers and a picture of the mapped room (tools/world/summary.py).
# The cable may be pulled after the app has started: the phone keeps its own log. Plug it in again before the copy.
# stop mode launches DETACHED (tools/run.sh --detach): nothing on the Mac can end the scan; only Stop scan on the phone does.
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
if [[ "$seconds" == "stop" ]]; then
  # DETACHED launch: with the console link a kill of devicectl (end of the wait, Ctrl-C) is forwarded to the app and ends the
  # scan before Stop. The app's events are then only in the phone's brainlog-<time>.jsonl.
  tools/run.sh --detach --env "BRAIN_WORLD=stop" ${extra[@]+"${extra[@]}"}
  source tools/config.sh
  ls_logs() { xcrun devicectl device info files --device "$DEVICE_ID" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
    --subdirectory Documents/logs 2>/dev/null | awk '{print $1}'; }
  folder=""
  for try in $(seq 1 10); do
    sleep 3
    folder=$(ls_logs | grep -E '^world-[0-9T:-]+Z$' | sort | tail -1)
    [[ -n "$folder" && "$folder" > "world-$(date -u -v-2M +%Y-%m-%dT%H%M%SZ)" ]] && break; folder=""
  done
  if [[ -z "$folder" ]]; then echo "no new scan folder on the phone: is the app open on the scan screen?"; exit 1; fi
  brainlog=$(ls_logs | grep -E '^brainlog-[0-9-]+\.jsonl$' | sort | tail -1)
  echo "scan folder $folder (events: $brainlog). Unplug and walk; press Stop scan, then plug the phone in again and unlock it"
  tmp=$(mktemp -d)
  for try in $(seq 1 540); do
    if xcrun devicectl device copy from --device "$DEVICE_ID" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
         --source "Documents/logs/$folder/summary.json" --destination "$tmp/summary.json" > /dev/null 2>&1 && [[ -s "$tmp/summary.json" ]]; then
      break
    fi
    sleep 20
  done
  [[ -s "$tmp/summary.json" ]] || { echo "the phone did not finish within 3 h"; exit 1; }
  # The copy goes over whatever link CoreDevice has: over Wi-Fi ("localNetwork") a 6 GB scan takes ~30 min (~3.5 MB/s).
  link=$(xcrun devicectl device info details --device "$DEVICE_ID" 2>/dev/null | awk -F': ' '/Transport Type/ {print $2; exit}')
  echo "copying over: ${link:-unknown} (wired = cable; localNetwork = Wi-Fi, slow: plug the phone into the Mac with a data cable)"
  mkdir -p logs/phone
  xcrun devicectl device copy from --device "$DEVICE_ID" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
    --source "Documents/logs/$folder" --destination "logs/phone/$folder" > /dev/null
  xcrun devicectl device copy from --device "$DEVICE_ID" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
    --source "Documents/logs/$brainlog" --destination "logs/phone/$folder/events.jsonl" > /dev/null || true
  echo "copied logs/phone/$folder ($(ls "logs/phone/$folder" | wc -l | tr -d ' ') files, events.jsonl = the phone's log)"
  .venv/bin/python tools/world/summary.py "logs/phone/$folder"
  exit 0
fi
tools/run.sh --seconds $((seconds + 20)) --env "BRAIN_WORLD=$seconds" ${extra[@]+"${extra[@]}"} || true
for try in 1 2 3 4 5 6; do
  if tools/pull-logs.sh > /dev/null 2>&1; then break; fi
  echo "waiting for the phone (plug it in and unlock it) ..."; sleep 10
done
.venv/bin/python tools/world/summary.py
