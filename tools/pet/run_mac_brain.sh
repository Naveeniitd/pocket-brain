#!/usr/bin/env bash
# Start the pet with its brain on this Mac (no internet): makes sure Ollama and
# tools/pet/brain_server.py are running, then launches the app with the Mac's address and secret.
#
#   tools/pet/run_mac_brain.sh [any tools/run.sh options, e.g. --no-build --seconds 120 --env BRAIN_PET_SAY='["Hi"]']
#
# Phone and Mac must be on the same Wi-Fi (or the phone's hotspot). The phone remembers the Mac,
# so later starts from the phone's home screen use it too. Server log: build/pet-brain.log
set -euo pipefail
cd "$(dirname "$0")/../.."
pgrep -f "ollama serve" > /dev/null || { (nohup ollama serve > build/ollama.log 2>&1 &); sleep 3; }
# Ask the server itself whether it is there (a process that is still shutting down does not count).
alive() { [[ -f build/pet-brain-token ]] && curl -s -m 2 -o /dev/null -H "X-Pet-Token: $(cat build/pet-brain-token)" http://127.0.0.1:8765/ping; }
if ! alive; then
  pkill -f brain_server.py 2>/dev/null || true
  (nohup .venv/bin/python tools/pet/brain_server.py > build/pet-brain.log 2>&1 &)
  for _ in $(seq 60); do alive && break; sleep 1; done
  alive || { echo "the Mac brain did not start: see build/pet-brain.log" >&2; exit 1; }
fi
tail -1 build/pet-brain.log
name="$(scutil --get LocalHostName).local"
exec tools/run.sh --env BRAIN_PET=1 --env "BRAIN_PET_MAC=http://$name:8765" \
  --env "BRAIN_PET_MAC_TOKEN=$(cat build/pet-brain-token)" "$@"
