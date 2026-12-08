#!/usr/bin/env bash
# Runs ON the G4 machine (tools/cloud/g4.sh train <scan> [run]): NVIDIA 3DGUT with MCMC densification on ~/data/<scan>
# (COLMAP model from ARKit poses, room frame: metres, z up, floor at 0 -> NO normalizing transform, so the USDZ stays in that
# frame and lines up with the LiDAR collision mesh; export_usd = OpenUSD ParticleField, the format 3dgrut dfd3d54 recommends). Every 8th photo held out (dataset test_split_interval 8, as E19-E21).
# Writes ~/runs/<scan>/<run>/ and logs train.log there; prints the held-out metrics at the end.
set -euo pipefail
# DOWNSAMPLE=4 (env) trains on images_4 instead of images_2 (default 2).
scan="${1:?scan}"; run="${2:-3dgut_mcmc}"; shift $(( $# < 2 ? $# : 2 ))   # further args: extra overrides (e.g. n_iterations=100)
mkdir -p ~/runs/"$scan"
start=$(date +%s)
# The image holds the code and its Python environment in /workspace (Dockerfile: COPY . . + install_env_uv.sh -> /workspace/.venv):
# do NOT mount the repository over /workspace (it hides .venv: "python: not found"), and ACTIVATE the venv (slangc lives in
# .venv/bin; the image activates it only for interactive shells). Compiled CUDA extensions are kept in ~/cache-3dgrut.
mkdir -p ~/cache-3dgrut
sudo docker run --rm --gpus all --ipc=host -v ~/data:/data -v ~/runs:/runs -v ~/cache-3dgrut:/root/.cache -w /workspace 3dgrut:cuda12 \
  bash -c 'source /workspace/.venv/bin/activate && exec python train.py "$@"' train \
    --config-name apps/colmap_3dgut_mcmc.yaml \
    path=/data/"$scan" out_dir=/runs/"$scan" experiment_name="$run" \
    dataset.downsample_factor="${DOWNSAMPLE:-2}" dataset.test_split_interval=8 dataset.load_exif=false \
    export_usd.enabled=true export_usd.apply_normalizing_transform=false "$@" \
  2>&1 | tee ~/runs/"$scan"/"$run"-train.log
echo "train_seconds $(( $(date +%s) - start ))" | tee -a ~/runs/"$scan"/"$run"-train.log
grep -iE 'psnr|ssim|lpips' ~/runs/"$scan"/"$run"-train.log | tail -5 || true
