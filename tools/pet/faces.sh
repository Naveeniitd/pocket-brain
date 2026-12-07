#!/usr/bin/env bash
# Picture of every pet face, drawn on the Mac with the phone app's own drawing code.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build/pet
swiftc -O -parse-as-library -o build/pet/faces app/RobotBrain/PetFace.swift tools/pet/main.swift 2>&1 | grep -v warning || true
build/pet/faces "${1:-docs/pet-faces.png}"
