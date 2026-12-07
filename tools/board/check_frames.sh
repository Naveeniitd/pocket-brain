#!/bin/zsh
# Is the phone's frame code (Swift) the same as the board's (C)? Compiles both on the Mac and compares 2000 frames and 500 byte streams.
set -e
cd "$(dirname "$0")/../.."
mkdir -p build/board
xcrun swiftc -swift-version 5 -parse-as-library -O -o build/board/frame_check app/RobotBrain/BoardFrame.swift tools/board/frame_check.swift
python3 tools/board/frame_vectors.py | build/board/frame_check
