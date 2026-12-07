#!/usr/bin/env bash
# Fetch the Google Scanned Objects listed in sim/assets/scanned_objects.txt (MuJoCo versions) into sim/assets/gso/ (not in git).
# Source: https://github.com/kevinzakka/mujoco_scanned_objects (repo MIT, object data CC BY 4.0, Google Research). About 41 MB.
set -euo pipefail
cd "$(dirname "$0")/../.."
dest=sim/assets/gso
if [[ ! -d $dest/.git ]]; then
  git clone --quiet --filter=blob:none --sparse --depth 1 https://github.com/kevinzakka/mujoco_scanned_objects.git "$dest"
fi
git -C "$dest" sparse-checkout set $(sed 's#^#models/#' sim/assets/scanned_objects.txt)
echo "$(ls "$dest/models" | wc -l | tr -d ' ') objects, $(du -sh "$dest/models" | cut -f1) in $dest/models (commit $(git -C "$dest" rev-parse --short HEAD))"
