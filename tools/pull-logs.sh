#!/usr/bin/env bash
# Copy the log files and saved frames from the phone (Documents/logs) into
# logs/phone/ on the Mac. Phone must be plugged in and unlocked.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
mkdir -p logs/phone
xcrun devicectl device copy from --device "$DEVICE_ID" \
  --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
  --source Documents/logs --destination logs/phone 2>&1 | tail -1
find logs/phone -name '*.jsonl' | sort | tail -3
echo "$(find logs/phone -name '*.jpg' | wc -l | tr -d ' ') saved frames in logs/phone"
