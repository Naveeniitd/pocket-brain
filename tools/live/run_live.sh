#!/usr/bin/env bash
# The live room: the phone finds its place in a scanned room and the Mac's simulator copy shows it, with a robot that answers.
#
#   tools/live/run_live.sh <scan name> [--seconds N] [--no-window] [--film] [--no-map] [--foa] [any tools/run.sh options]
#   e.g. tools/live/run_live.sh world-<time> --seconds 300 --film
#
# 1. puts the scan's ARKit map (logs/phone/<scan>/world.arworldmap) on the phone as Documents/live/room.arworldmap
#    (--no-map: the phone starts without it, the baseline for the relocalisation check)
# 2. starts sim/live_room.py on build/twin/<scan> (live window unless --no-window), detached, log build/live-room.log
# 3. builds, installs and launches the app with BRAIN_LIVE=N and the Mac's address and secret (tools/run.sh)
# --foa: the phone hears with its 4-channel spatial microphones and streams them to the Mac, which finds where each sentence
#   and clap came from; "Mark", "Stay here", "Spot N, where am I?" (E26; sim/live_room.py). Also turns on camera sightings.
# Phone and Mac on the same Wi-Fi; phone unlocked. Needs Ollama only for sentences the word rules do not catch.
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/config.sh
scan="$1"; shift
seconds=300; window=1; film=0; map=1; foa=0; rest=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seconds) seconds="$2"; shift ;;
    --no-window) window=0 ;;
    --film) film=1 ;;
    --no-map) map=0 ;;
    --foa) foa=1 ;;
    *) rest+=("$1") ;;
  esac
  shift
done
[[ -f build/pet-brain-token ]] || { echo "no build/pet-brain-token: run tools/pet/run_mac_brain.sh once" >&2; exit 1; }
if [[ $map -eq 1 ]]; then
  echo "== room map to the phone"
  xcrun devicectl device copy to --device "$DEVICE_ID" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
    --source "logs/phone/$scan/world.arworldmap" --destination Documents/live/room.arworldmap 2>&1 | tail -1
fi
echo "== live room on the Mac"
args=("build/twin/$scan" --seconds $((seconds + 60)))
[[ $window -eq 0 ]] && args+=(--no-window)
[[ $film -eq 1 ]] && args+=(--film)
py=.venv/bin/mjpython; [[ $window -eq 0 ]] && py=.venv/bin/python
.venv/bin/python - "$py" "${args[@]}" <<'EOF'
import subprocess, sys
log = open("build/live-room.log", "w")
subprocess.Popen([sys.argv[1], "sim/live_room.py", *sys.argv[2:]], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                 start_new_session=True)
EOF
alive() { curl -s -m 2 -o /dev/null -w '%{http_code}' -H "X-Pet-Token: $(cat build/pet-brain-token)" http://127.0.0.1:8766/ | grep -q 200; }
for _ in $(seq 60); do alive && break; sleep 1; done
alive || { echo "the live room did not start: see build/live-room.log" >&2; exit 1; }
head -1 build/live-room.log
name="$(scutil --get LocalHostName).local"
envs=(--env "BRAIN_LIVE=$seconds" --env "BRAIN_LIVE_MAC=http://$name:8766" --env "BRAIN_LIVE_TOKEN=$(cat build/pet-brain-token)")
[[ $map -eq 0 ]] && envs+=(--env BRAIN_LIVE_MAP=none)
[[ $foa -eq 1 ]] && envs+=(--env BRAIN_LIVE_EARS=foa)
exec tools/run.sh "${envs[@]}" --seconds $((seconds + 15)) ${rest[@]+"${rest[@]}"}
