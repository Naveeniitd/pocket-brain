#!/usr/bin/env bash
# The Google Cloud G4 machine (1x NVIDIA RTX PRO 6000 Blackwell, 96 GB) for the room copy: NVIDIA 3DGUT training and Isaac Sim.
#   tools/cloud/g4.sh zones                 zones that offer the RTX PRO 6000 (read only)
#   tools/cloud/g4.sh create [zone]         create the machine (billed from here on: g4-standard-48)
#   tools/cloud/g4.sh setup                 driver (Ubuntu prebuilt modules), then Docker, toolkit, 3dgrut + Isaac images detached
#   tools/cloud/g4.sh setup-log             how far the detached setup is ("setup done" at the end)
#   tools/cloud/g4.sh push <colmap folder>  upload sparse/ and images_2/ (tools/world/scan_to_colmap.py output) to ~/data/<scan>/
#   tools/cloud/g4.sh train <scan> [name]   train 3DGUT (MCMC) on it, export USDZ, held-out every 8th photo (vm_train.sh)
#   tools/cloud/g4.sh pull <scan> [name]    copy the run (metrics, USDZ, renders; no checkpoints) to build/twin/<scan>/3dgut/
#   tools/cloud/g4.sh isaac                 start Isaac Sim headless with WebRTC streaming (needs ISAAC_EULA=accept: the licence accepted)
#   tools/cloud/g4.sh open-stream           firewall: let ONLY this Mac's public address reach the stream ports (49100/tcp, 47998/udp)
#   tools/cloud/g4.sh ssh | ip | status     shell on it | its address | machines, disks and firewall rules of this project
#   tools/cloud/g4.sh stop | start          stop (pay only for the disk) | start again
#   tools/cloud/g4.sh delete                delete the machine AND its disk (asks first); then `status` to check nothing is left
# ssh keys go into this machine's metadata only (project keys blocked), so deleting it removes them.
# Needs: gcloud signed in (`gcloud auth login`) and G4_PROJECT=<your Google Cloud project>. Never prints keys or tokens.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CLOUDSDK_PYTHON="${CLOUDSDK_PYTHON:-/opt/homebrew/bin/python3.15}"
PROJECT="${G4_PROJECT:?set G4_PROJECT to your Google Cloud project}"
# Another machine of the same kind with G4_MACHINE / G4_GPU / G4_NAME, e.g. the L4 (where no RTX PRO 6000 quota is granted):
#   G4_MACHINE=g2-standard-16 G4_GPU=nvidia-l4 G4_NAME=pb-l4 tools/cloud/g4.sh create <zone>   (and the same env for the rest)
NAME="${G4_NAME:-pb-g4}"
MACHINE="${G4_MACHINE:-g4-standard-48}"
GPU="${G4_GPU:-nvidia-rtx-pro-6000}"
DISK_GB="${G4_DISK_GB:-400}"
DISK_TYPE=pd-balanced; [[ "$MACHINE" == g4-* ]] && DISK_TYPE=hyperdisk-balanced     # G4 takes Hyperdisk only
STATE="build/cloud"; mkdir -p "$STATE"
zone_file="$STATE/$NAME-zone"
zone() { [[ -s "$zone_file" ]] && cat "$zone_file" || { echo "no zone yet: tools/cloud/g4.sh create <zone>" >&2; exit 1; }; }
g() { gcloud --project "$PROJECT" "$@"; }
remote() { g compute ssh "$NAME" --zone "$(zone)" --command "$1"; }

cmd="${1:-status}"; shift || true
case "$cmd" in
  zones)
    g compute accelerator-types list --filter="name=$GPU" --format="value(zone)" | sort ;;
  create)
    z="${1:-}"
    if [[ -z "$z" ]]; then z=$(g compute accelerator-types list --filter="name=$GPU" --format="value(zone)" | sort | grep -m1 '^us-' || true); fi
    [[ -n "$z" ]] || { echo "no zone with $GPU found: tools/cloud/g4.sh zones"; exit 1; }
    echo "creating $NAME ($MACHINE, 1x $GPU) in $z, Ubuntu 24.04, ${DISK_GB} GB $DISK_TYPE"
    g compute instances create "$NAME" --zone "$z" --machine-type "$MACHINE" \
      --maintenance-policy TERMINATE --provisioning-model STANDARD \
      --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
      --boot-disk-size "${DISK_GB}GB" --boot-disk-type "$DISK_TYPE" \
      --metadata block-project-ssh-keys=TRUE --labels purpose=room-copy,owner=pocket-brain
    echo "$z" > "$zone_file"                                  # only once it exists
    date -u +%FT%TZ > "$STATE/$NAME-started"
    echo "created. Next: tools/cloud/g4.sh setup   (stop it with tools/cloud/g4.sh stop when idle)" ;;
  setup)
    # 1) driver (Ubuntu prebuilt modules; no reboot expected, but the loop tolerates one): wait for ssh, run the driver step, repeat until
    #    nvidia-smi works. 2) the rest (Docker, toolkit, 3dgrut image, Isaac Sim image) runs DETACHED on the machine, log
    #    ~/setup.log: follow it with `tools/cloud/g4.sh setup-log` (ends with "setup done").
    for try in 1 2 3 4 5 6 7 8; do
      for wait in $(seq 1 30); do remote "true" > /dev/null 2>&1 && break; sleep 10; done
      g compute scp --zone "$(zone)" tools/cloud/vm_setup.sh tools/cloud/vm_train.sh tools/cloud/vm_isaac.sh "$NAME":~/ > /dev/null 2>&1 || continue
      if remote "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader" 2>/dev/null; then break; fi
      echo "driver step, try $try (the machine may reboot)"
      remote "bash ~/vm_setup.sh driver" 2>&1 | grep -E '^==|driver|rror' | tail -3 || true
      sleep 30
    done
    remote "nvidia-smi > /dev/null" || { echo "driver still not working after 8 tries: look at ~/setup.log on the machine"; exit 1; }
    remote "nohup bash ~/vm_setup.sh > ~/setup.log 2>&1 < /dev/null &"
    echo "driver ready; the rest of the setup runs on the machine: tools/cloud/g4.sh setup-log" ;;
  setup-log)
    remote "grep -E '^== |setup done|rror' ~/setup.log | tail -8; tail -2 ~/setup.log | cut -c1-200" ;;
  push)
    src="${1:?colmap folder (tools/world/scan_to_colmap.py output)}"
    scan=$(basename "$(dirname "$src")")
    remote "mkdir -p ~/data/$scan"
    g compute scp --zone "$(zone)" --recurse "$src/sparse" "$src/images_2" "$src/export.json" "$NAME":~/data/"$scan"/
    echo "uploaded to ~/data/$scan" ;;
  train)
    scan="${1:?scan name}"; run="${2:-3dgut_mcmc}"
    remote "bash ~/vm_train.sh $scan $run" ;;
  pull)
    scan="${1:?scan name}"; run="${2:-3dgut_mcmc}"
    mkdir -p "build/twin/$scan/3dgut"
    remote "cd ~/runs/$scan && tar czf ~/pull-$run.tgz --exclude='*.pt' --exclude='ckpt*' $run"
    g compute scp --zone "$(zone)" "$NAME":~/pull-"$run".tgz "build/twin/$scan/3dgut/"
    tar xzf "build/twin/$scan/3dgut/pull-$run.tgz" -C "build/twin/$scan/3dgut/" && rm "build/twin/$scan/3dgut/pull-$run.tgz"
    echo "-> build/twin/$scan/3dgut/$run" ;;
  isaac)
    [[ "${ISAAC_EULA:-}" == "accept" ]] || { echo "Isaac Sim needs the NVIDIA Omniverse License Agreement accepted: run with ISAAC_EULA=accept once it is"; exit 1; }
    remote "bash ~/vm_isaac.sh" ;;
  open-stream)
    me=$(curl -fsS https://checkip.amazonaws.com | tr -d '[:space:]')
    [[ "$me" =~ ^[0-9.]+$ ]] || { echo "could not find this Mac's public address"; exit 1; }
    if g compute firewall-rules describe pb-isaac-stream > /dev/null 2>&1; then
      g compute firewall-rules update pb-isaac-stream --source-ranges "$me/32"
    else
      g compute firewall-rules create pb-isaac-stream --direction INGRESS --allow tcp:49100,udp:47998 \
        --source-ranges "$me/32" --target-tags pb-isaac
      g compute instances add-tags "$NAME" --zone "$(zone)" --tags pb-isaac
    fi
    echo "stream ports open to this Mac only. Isaac Sim WebRTC Streaming Client -> $(g compute instances describe "$NAME" --zone "$(zone)" --format='value(networkInterfaces[0].accessConfigs[0].natIP)')" ;;
  ssh) g compute ssh "$NAME" --zone "$(zone)" ;;
  ip) g compute instances describe "$NAME" --zone "$(zone)" --format='value(networkInterfaces[0].accessConfigs[0].natIP)' ;;
  stop) g compute instances stop "$NAME" --zone "$(zone)" ;;
  start) g compute instances start "$NAME" --zone "$(zone)" ;;
  delete)
    read -r -p "Delete $NAME and its disk (the trained runs on it are lost)? type yes: " ok
    [[ "$ok" == "yes" ]] || { echo "not deleted"; exit 1; }
    g compute instances delete "$NAME" --zone "$(zone)" --delete-disks=all --quiet
    g compute firewall-rules delete pb-isaac-stream --quiet 2>/dev/null || true
    rm -f "$zone_file" ;;
  status)
    g compute instances list --format='table(name,zone.basename(),machineType.basename(),status)'
    g compute disks list --format='table(name,zone.basename(),sizeGb,status)'
    g compute firewall-rules list --filter='name~pb-' --format='table(name,sourceRanges.list(),allowed[].map().firewall_rule().list())' ;;
  *) sed -n 2,17p "$0"; exit 1 ;;
esac
