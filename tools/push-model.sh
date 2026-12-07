#!/usr/bin/env bash
# Copy a model folder from the Mac to the phone, once. The app loads models
# from its Documents/models/<name>/ folder, so they are not part of the app
# install and survive reinstalls.
#
#   tools/push-model.sh                          pushes models/fastvlm-0.5b-fp16
#   tools/push-model.sh models/<other-model>
#
# The folder must hold config.json, the weights, tokenizer files and the
# compiled vision encoder (fastvithd.mlmodelc). The app must already be
# installed. Phone plugged in and unlocked.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"

model_dir="${1:-models/fastvlm-0.5b-fp16}"
model_dir="${model_dir%/}"
name="$(basename "$model_dir")"
[[ -f "$model_dir/config.json" ]] || { echo "no config.json in $model_dir" >&2; exit 1; }

echo "== pushing $name ($(du -sh "$model_dir" | cut -f1)) to the phone"
start=$(date +%s)
xcrun devicectl device copy to --device "$DEVICE_ID" \
  --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
  --source "$model_dir" --destination "Documents/models/$name" 2>&1 | tail -3
echo "== done in $(( $(date +%s) - start )) s"
