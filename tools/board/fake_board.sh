#!/bin/zsh
# Build and start (or stop) the stand-in board radio on this Mac.   tools/board/fake_board.sh [stop]
# It is an app bundle because macOS allows Bluetooth only to programs that say why they want it; the first start asks once.
# Log: build/board/fake_board.log
set -e
cd "$(dirname "$0")/../.."
APP=build/board/FakeBoard.app
if [[ -f build/board/fake_board.pid ]]; then kill "$(cat build/board/fake_board.pid)" 2>/dev/null || true; rm -f build/board/fake_board.pid; fi
[[ "$1" == "stop" ]] && exit 0
mkdir -p $APP/Contents/MacOS
xcrun swiftc -swift-version 5 -parse-as-library -O -o $APP/Contents/MacOS/FakeBoard app/RobotBrain/BoardFrame.swift tools/board/fake_board.swift
cat > $APP/Contents/Info.plist <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>pocketbrain.fakeboard</string>
<key>CFBundleName</key><string>FakeBoard</string>
<key>CFBundleExecutable</key><string>FakeBoard</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>LSUIElement</key><true/>
<key>NSBluetoothAlwaysUsageDescription</key><string>Stands in for the robot's motor board in tests</string>
</dict></plist>
PLIST
codesign --force --sign - $APP >/dev/null 2>&1
rm -f build/board/fake_board.log
open -n $APP --args "$PWD/build/board/fake_board.log"
for i in 1 2 3 4 5 6 7 8 9 10; do [[ -s build/board/fake_board.log ]] && break; /bin/sleep 0.5; done
pgrep -x FakeBoard | head -1 > build/board/fake_board.pid
/bin/sleep 3
cat build/board/fake_board.log
