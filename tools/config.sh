# Shared settings for the tools. Sourced by the other scripts.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
# The phone's ID is kept out of git: tools/config.local.sh (copy tools/config.example.sh).
if [[ -f "$ROOT/tools/config.local.sh" ]]; then source "$ROOT/tools/config.local.sh"; else echo "missing tools/config.local.sh (copy tools/config.example.sh)" >&2; fi
BUNDLE_ID="robotbrain.app.VKCQ29KVDD"
PROJECT="app/RobotBrain.xcodeproj"
SCHEME="RobotBrain"
APP_PATH="build/DerivedData/Build/Products/Release-iphoneos/RobotBrain.app"
