#!/usr/bin/env bash
# Runs ON the G4 machine (tools/cloud/g4.sh setup). Safe to run again. Steps from the official guides:
#   NVIDIA driver (Google's installer), Docker, NVIDIA Container Toolkit (Isaac Sim 6.2 container guide), then the 3dgrut image
#   built with CUDA 12.8.1 (3dgrut README: Blackwell support) and the Isaac Sim 6.2.0 image pulled. Prints versions at the end.
set -euo pipefail
log() { echo "== $*"; }
if ! command -v nvidia-smi > /dev/null || ! nvidia-smi > /dev/null 2>&1; then
  # Ubuntu's PREBUILT NVIDIA modules for the running GCP kernel (no DKMS build, no reboot), server branch for data-centre GPUs.
  # Not Google's cuda_installer: it installs the CUDA-repo driver 620.70.10 through DKMS, whose open module does not compile on
  # Ubuntu's kernel 7.0.0-1021-gcp (dma_buf_move_notify missing) -> apt exits with 100.
  # The training and Isaac Sim containers bring their own CUDA, so the host needs only the driver.
  B="${NVIDIA_BRANCH:-620}"
  log "NVIDIA driver: Ubuntu prebuilt $B-server-open modules for $(uname -r)"
  export DEBIAN_FRONTEND=noninteractive
  sudo apt-get update -q > /dev/null
  sudo apt-get install -y -q "linux-modules-nvidia-$B-server-open-gcp" "nvidia-headless-no-dkms-$B-server-open" "nvidia-utils-$B-server"
  sudo modprobe nvidia || true
  nvidia-smi > /dev/null 2>&1 || sudo nvidia-smi > /dev/null 2>&1 || { echo "driver not working: dmesg | grep -i nvrm"; exit 3; }
fi
[[ "${1:-}" == driver ]] && { echo "driver ready"; exit 0; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
if ! command -v docker > /dev/null; then
  log "Docker"
  curl -fsSL https://get.docker.com -o get-docker.sh && sudo sh get-docker.sh
  sudo usermod -aG docker "$USER"
fi
if ! command -v nvidia-ctk > /dev/null; then
  log "NVIDIA Container Toolkit"
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null
  sudo apt-get update -q && sudo apt-get install -y -q nvidia-container-toolkit acl
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
fi
D="sudo docker"
log "GPU inside a container"
$D run --rm --gpus all nvcr.io/nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi --query-gpu=name --format=csv,noheader
if [[ ! -d ~/3dgrut ]]; then git clone --recursive https://github.com/nv-tlabs/3dgrut.git ~/3dgrut; fi
if ! $D image inspect 3dgrut:cuda12 > /dev/null 2>&1; then
  log "3dgrut image (CUDA 12.8.1), several minutes"
  (cd ~/3dgrut && $D build --build-arg CUDA_VERSION=12.8.1 -t 3dgrut:cuda12 .)
fi
log "Isaac Sim 6.2.0 image"
$D pull -q nvcr.io/nvidia/isaac-sim:6.2.0
mkdir -p ~/data ~/runs ~/docker/isaac-sim/{cache/main,cache/computecache,cache/kit,config,data,logs,pkg} ~/.cache/ov/hub
sudo chown -R 1234:1234 ~/docker/isaac-sim ~/.cache/ov/hub
log "versions"
echo "3dgrut $(cd ~/3dgrut && git rev-parse --short HEAD)"; $D image ls --format '{{.Repository}}:{{.Tag}} {{.Size}}' | grep -E '3dgrut|isaac-sim'
echo "setup done"
