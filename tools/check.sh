#!/bin/bash
# Regression check: every test that needs no phone, no Mac model and no simulator window, and that FAILS with a non-zero exit.
# Runs here and on every push (.github/workflows/check.yml). Add each new hardware-free test to TESTS.
#   tools/check.sh
cd "$(dirname "$0")/.." || exit 1
TESTS=(
  firmware/reflex/test_rules.py   # reflex rules of the motor board (E14, E15)
  firmware/bus/test_bus.py        # Feetech servo protocol against published packets and a fake bus (E16)
  firmware/board/test_board.py    # the board's whole loop (E17), once it is in the repository
  tools/world/test_room_to_mujoco.py  # scanned room -> MuJoCo scene, on a synthetic room (needs mujoco, numpy, pillow)
  cad/test_viewer_data.py         # the public 3D viewer's data matches the simulator (needs mujoco, numpy)
  sim/test_voice_dir.py           # direction of a voice from 4-channel ambisonics, on synthetic rooms (E26; numpy)
  tools/world/test_scan_to_colmap.py  # phone scan -> COLMAP model for NVIDIA 3DGUT, on synthetic cameras (E27; numpy, pillow)
  tools/world/test_scan_coverage.py   # scan coverage measure (same rule as the phone's map), on synthetic cameras (E27; numpy)
  tools/world/test_score_heldout.py   # held-out scoring with the export masks, on synthetic pictures (E27; numpy, pillow, scipy)
  tools/world/test_cousin.py          # object from one photo placed by LiDAR, vs a box, and in MuJoCo, on a synthetic laptop (E28)
  tools/world/test_clean_room.py      # clean room to a scan's size: walls, holes, lights, daylight, sound room, on a synthetic L room (E30; scipy, pyroomacoustics)
)
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
failed=0; ran=0
for t in "${TESTS[@]}"; do
  [ -f "$t" ] || { echo "skip  $t (not here)"; continue; }
  start=$(date +%s)
  if out=$($PY "$t" 2>&1); then
    echo "pass  $t ($(( $(date +%s) - start )) s)"
  else
    echo "FAIL  $t"; echo "$out" | tail -20; failed=$((failed + 1))
  fi
  ran=$((ran + 1))
done
echo "$ran run, $failed failed"
[ "$failed" -eq 0 ]
