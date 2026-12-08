#!/usr/bin/env bash
# Build, install and launch RobotBrain on the iPhone, and record everything the
# app prints to logs/run-<time>.log on the Mac (over the cable).
#
#   tools/run.sh                 build + install + launch, log until Ctrl-C
#   tools/run.sh --no-build      launch what is already installed
#   tools/run.sh --seconds 120   stop the app and the log after 120 s (or
#                                earlier, if the app quits by itself)
#   tools/run.sh --env BRAIN_VISION_UNITS=ane --env BRAIN_MAX_GENERATIONS=25
#                                pass experiment settings to the app
#   tools/run.sh --detach        launch WITHOUT the console link and return: the app runs on its own (the cable may be
#                                pulled) and its events go only to Documents/logs/brainlog-<time>.jsonl on the phone.
#                                Needed for runs the person ends on the phone: devicectl --console forwards a kill of
#                                devicectl to the app (its help: "Catchable signals sent to devicectl are forwarded").
#
# Phone must be plugged in and unlocked. Lines starting with "BRAIN " are
# structured events; tools/summarize.py reads them.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"

build=1; seconds=0; detach=0; env_pairs=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-build) build=0 ;;
    --seconds) seconds="$2"; shift ;;
    --detach) detach=1 ;;
    --env) env_pairs+=("$2"); shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

mkdir -p build logs
if [[ $build -eq 1 ]]; then
  echo "== build"
  if ! xcodebuild -project "$PROJECT" -scheme "$SCHEME" -destination "id=$DEVICE_ID" \
      -derivedDataPath build/DerivedData -skipMacroValidation -skipPackagePluginValidation \
      -allowProvisioningUpdates build > build/build-device.log 2>&1; then
    grep -E "error:|errSec" build/build-device.log | head -20
    echo "BUILD FAILED (full log: build/build-device.log)"; exit 1
  fi
  echo "== install"
  start=$(date +%s)
  xcrun devicectl device install app --device "$DEVICE_ID" "$APP_PATH" > build/install.log 2>&1 \
    || { tail -5 build/install.log; echo "INSTALL FAILED"; exit 1; }
  echo "installed in $(( $(date +%s) - start )) s"
fi

log="logs/run-$(date +%Y%m%d-%H%M%S).log"
echo "== launch (log: $log)"
launch=(xcrun devicectl device process launch --device "$DEVICE_ID" --terminate-existing)
[[ $detach -eq 1 ]] || launch+=(--console)
if [[ ${#env_pairs[@]} -gt 0 ]]; then
  env_json="$(python3 -c 'import json,sys; print(json.dumps(dict(p.split("=",1) for p in sys.argv[1:])))' "${env_pairs[@]}")"
  launch+=(--environment-variables "$env_json")
fi
if [[ $detach -eq 1 ]]; then
  "${launch[@]}" "$BUNDLE_ID" > "$log" 2>&1 || true
  if grep -q "could not be, unlocked" "$log"; then echo "LAUNCH FAILED: the phone is locked. Unlock it and run again." >&2; exit 1; fi
  grep -qi "launched application" "$log" || { tail -3 "$log" | cut -c1-200 >&2; echo "LAUNCH FAILED" >&2; exit 1; }
  echo "== launched detached; events only on the phone (Documents/logs/brainlog-*.jsonl)"; exit 0
elif [[ $seconds -gt 0 ]]; then
  "${launch[@]}" "$BUNDLE_ID" > "$log" 2>&1 &
  pid=$!
  # A locked phone makes the launch hang without printing anything. Fail fast.
  for _ in $(seq 20); do [[ -s "$log" ]] && break; sleep 1; done
  if [[ ! -s "$log" ]]; then
    kill "$pid" 2>/dev/null || true
    echo "LAUNCH FAILED: no response from the phone in 20 s. Is it unlocked?" >&2
    rm -f "$log"; exit 1
  fi
  waited=0
  while kill -0 "$pid" 2>/dev/null && [[ $waited -lt $seconds ]]; do sleep 1; waited=$((waited + 1)); done
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
else
  "${launch[@]}" "$BUNDLE_ID" 2>&1 | tee "$log"
fi
if grep -q "could not be, unlocked" "$log"; then
  echo "LAUNCH FAILED: the phone is locked. Unlock it and run again." >&2
  rm -f "$log"; exit 1
fi
echo "== done: $(grep -c '^BRAIN ' "$log" || true) events in $log"
