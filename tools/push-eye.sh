#!/usr/bin/env bash
# Put a set of test pictures on the phone for the robot-eye screen (app/RobotBrain/RobotEye.swift).
#   tools/push-eye.sh <local folder with set.json and the pictures> <name on the phone>
# They land in the app's Documents/eye/<name>/. Phone must be plugged in and unlocked.
set -euo pipefail
source "$(dirname "$0")/config.sh"
xcrun devicectl device copy to --device "$DEVICE_ID" \
  --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
  --source "$1" --destination "Documents/eye/$2" 2>&1 | tail -1
