#!/bin/bash
# On the cloud machine: run tools/cloud/trellis/generate.py in the trellis:cu121 container (build: docker build -t trellis:cu121
# tools/cloud/trellis). Weights are cached in ~/trellis-cache; ~/trellis is the microsoft/TRELLIS checkout; ~/cousin holds the
# photo and the outputs.
#   bash run.sh prepare|generate <photo file name in ~/cousin> <out folder name in ~/cousin>
set -euo pipefail
mode=$1; photo=$2; out=$3
gpu=(); [ "$mode" = generate ] && gpu=(--gpus all)
mkdir -p ~/trellis-cache ~/cousin
docker run --rm "${gpu[@]}" -v ~/trellis:/trellis -v ~/trellis-cache:/root/.cache -v ~/cousin:/work \
  -e U2NET_HOME=/root/.cache/u2net -e HF_HOME=/root/.cache/huggingface trellis:cu121 \
  python /work/generate.py "$mode" "/work/$photo" "/work/$out"
