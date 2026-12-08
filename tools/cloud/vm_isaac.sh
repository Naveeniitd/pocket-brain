#!/usr/bin/env bash
# Runs ON the G4 machine (tools/cloud/g4.sh isaac, only once NVIDIA's Omniverse License Agreement is accepted):
# Isaac Sim 6.2.0 container, headless, WebRTC livestream (Isaac Sim container guide). Telemetry stays OFF (PRIVACY_CONSENT unset).
# ~/runs and ~/data are mounted at /workspace/runs and /workspace/data so the USDZ files can be opened in it.
# Connect with NVIDIA's "Isaac Sim WebRTC Streaming Client" on the Mac to this machine's address (tools/cloud/g4.sh ip),
# after `tools/cloud/g4.sh open-stream`. Wait for "Isaac Sim Full Streaming App is loaded" (first start: shader cache, minutes).
set -euo pipefail
ip=$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip)
for d in ~/runs ~/data; do sudo setfacl -R -m u:1234:rwx "$d"; sudo setfacl -R -d -m u:1234:rwx "$d"; done
sudo docker rm -f isaac-sim > /dev/null 2>&1 || true
sudo docker run --name isaac-sim -d --gpus all --network=host -e "ACCEPT_EULA=Y" -e "ISAACSIM_HOST=$ip" \
  -v ~/docker/isaac-sim/cache/main:/isaac-sim/.cache:rw \
  -v ~/docker/isaac-sim/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
  -v ~/docker/isaac-sim/cache/kit:/isaac-sim/kit/cache:rw \
  -v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
  -v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw \
  -v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \
  -v ~/docker/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw \
  -v ~/.cache/ov/hub:/var/cache/hub:rw \
  -v ~/runs:/workspace/runs:rw -v ~/data:/workspace/data:rw \
  -u 1234:1234 --entrypoint ./runheadless.sh nvcr.io/nvidia/isaac-sim:6.2.0 -v
echo "Isaac Sim starting; streaming address $ip. Follow: sudo docker logs -f isaac-sim | grep -m1 'Streaming App is loaded'"
