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
