//
// For licensing see accompanying LICENSE file.
// Copyright (C) 2025 Apple Inc. All Rights Reserved.
//

import SwiftUI

@main
struct RobotBrainApp: App {
    init() {
        BrainLog.start()
    }

    var body: some Scene {
        WindowGroup {
            // BRAIN_INTENT_COMMANDS (a JSON list of commands) runs the text-only
            // action chooser test instead of the camera screen, then quits.
            if let commands = BrainLog.setting("BRAIN_INTENT_COMMANDS") {
                Text("Action chooser test")
                    .task { await runIntentTest(commands) }
            } else if let frames = BrainLog.setting("BRAIN_LIDAR") {
                // BRAIN_LIDAR=N: save N LiDAR depth pictures, then quit.
                LidarCaptureView(frames: Int(frames) ?? 5).ignoresSafeArea()
            } else if let seconds = BrainLog.setting("BRAIN_LIVE") {
                // BRAIN_LIVE=N: the phone finds its place in a scanned room and streams it to the Mac's live room copy. See LiveRoom.swift.
                LiveRoomScreen(seconds: Double(seconds) ?? 0)
            } else if let seconds = BrainLog.setting("BRAIN_WORLD") {
                // BRAIN_WORLD=N: carry the phone for N seconds; position, room mesh, surfaces, faces. See WorldSense.swift.
                // BRAIN_WORLD=stop: no time limit, the carrier presses Stop when every room is covered.
                WorldSenseScreen(seconds: seconds == "stop" ? 0 : (Double(seconds) ?? 60))
            } else if let seconds = BrainLog.setting("BRAIN_BOARD") {
                // BRAIN_BOARD=N: the Bluetooth link to the motor board for N seconds. See BoardLink.swift.
                BoardLinkScreen(seconds: Double(seconds) ?? 60)
            } else if BrainLog.setting("BRAIN_CAMERA_PROBE") != nil {
                // BRAIN_CAMERA_PROBE=1: report what the cameras can do, then quit.
                Text("Camera probe")
                    .task { await CameraProbe.shared.run() }
            } else if BrainLog.setting("BRAIN_GATE") != nil {
                // BRAIN_GATE=measure|gated|always: the gate experiment. See PetGate.swift.
                GateView()
            } else if BrainLog.setting("BRAIN_EYE") != nil || BrainLog.setting("BRAIN_EYE_SET") != nil {
                // BRAIN_EYE=live or BRAIN_EYE_SET=<folder>: the robot's eye. Both brains point at a named thing. See RobotEye.swift.
                EyeView()
            } else if BrainLog.setting("BRAIN_PET_FACES") != nil {
                // BRAIN_PET_FACES=1: save a picture of every face, then quit.
                PetFacesSheet()
            } else if BrainLog.setting("BRAIN_PET") != nil || BrainLog.setting("BRAIN_PET_SAY") != nil {
                // BRAIN_PET=1: the pet (face, listening, talking). See PetView.swift.
                PetView()
            } else {
                ContentView()
            }
        }
    }
}

/// Runs each command through the action chooser, logs one "intent" event per
/// command, then quits.
func runIntentTest(_ commandsJSON: String) async {
    let commands =
        (try? JSONDecoder().decode([String].self, from: Data(commandsJSON.utf8))) ?? []
    if #available(iOS 26.0, *) {
        BrainLog.event("intent_start", ["availability": ActionChooser.availability,
                                        "commands": commands.count])
        for command in commands {
            do {
                // BRAIN_INTENT_MODE=plan: action + target. BRAIN_INTENT_PREWARM=1:
                // get a session ready first and wait 2 s (as between commands).
                if BrainLog.setting("BRAIN_INTENT_MODE") == "plan" {
                    if BrainLog.setting("BRAIN_INTENT_PREWARM") != nil {
                        await ActionChooser.prewarm()
                        try await Task.sleep(for: .seconds(2))
                    }
                    let result = try await ActionChooser.plan(command)
                    BrainLog.event("intent", ["command": command, "action": result.action,
                                              "target": result.target, "ms": result.ms])
                    continue
                }
                let result = try await ActionChooser.choose(command)
                BrainLog.event("intent", ["command": command, "action": result.action,
                                          "ms": result.ms])
            } catch {
                BrainLog.event("error", ["where": "intent", "command": command,
                                         "message": "\(error)"])
            }
        }
    } else {
        BrainLog.event("error", ["where": "intent", "message": "needs iOS 26"])
    }
    BrainLog.event("bench_done", ["intents": commands.count])
    BrainLog.flush()
    exit(0)
}
