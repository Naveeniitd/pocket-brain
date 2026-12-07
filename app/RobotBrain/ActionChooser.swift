// Text-only action chooser: picks one robot action from a spoken command using
// Apple's on-device language model (FoundationModels, iOS 26+ / macOS 26+).
// No camera, no network. This file is shared: the phone app compiles it, and
// tools/test_intent.py compiles it for the Mac with tools/intent/main.swift.
import Foundation
import FoundationModels

@available(iOS 26.0, macOS 26.0, *)
@Generable
enum RobotAction: String, CaseIterable {
    case look
    case go_to
    case pick
    case place
    case say
}

/// One step for the robot: what to do, and to what.
@available(iOS 26.0, macOS 26.0, *)
@Generable
struct RobotStep {
    @Guide(description: "The one action the command asks for.")
    var action: RobotAction
    @Guide(
        description:
            "The thing or place the action applies to, as a short noun phrase copied from the command, for example: the red mug. For place, this is where to put the object. Empty if the command names nothing."
    )
    var target: String
}

@available(iOS 26.0, macOS 26.0, *)
enum ActionChooser {
    static let instructions = """
        You choose one action for a small robot that has a camera, an arm with \
        a gripper, wheels and a speaker. The user gives a command. Choose the \
        one action that the command asks for. Do not plan earlier steps.
        look: point the camera at something, search for it, or observe it.
        go_to: drive the robot to another location.
        pick: take hold of an object with the gripper.
        place: let go of the object the gripper is holding, or put it somewhere.
        say: speak aloud; use this to greet, announce, or answer a question.
        """

    /// "available", or the reason the model cannot be used.
    static var availability: String {
        switch SystemLanguageModel.default.availability {
        case .available: return "available"
        case .unavailable(let reason): return "unavailable: \(reason)"
        }
    }

    /// A session made ahead of time, so the model is already loaded and has
    /// already read the instructions when the command arrives.
    @MainActor private static var ready: LanguageModelSession?

    /// Call at launch and after each command: loads the model and the
    /// instructions in the background. Costs nothing if never used.
    @MainActor static func prewarm() {
        let session = LanguageModelSession(instructions: instructions)
        session.prewarm(promptPrefix: Prompt("Command: "))
        ready = session
    }

    /// Returns the action, the target phrase to point at, and the time in ms.
    /// Uses the prewarmed session if there is one (each session answers one
    /// command only, so earlier commands cannot influence the answer).
    @MainActor
    static func plan(_ command: String) async throws -> (action: String, target: String, ms: Int) {
        let start = Date()
        let session = ready ?? LanguageModelSession(instructions: instructions)
        ready = nil
        let response = try await session.respond(
            to: "Command: \(command)", generating: RobotStep.self)
        return (
            response.content.action.rawValue,
            response.content.target.trimmingCharacters(in: .whitespacesAndNewlines),
            Int(Date().timeIntervalSince(start) * 1000)
        )
    }

    /// Returns the chosen action and the time it took in ms. A fresh session
    /// per command, so earlier commands cannot influence the answer.
    static func choose(_ command: String) async throws -> (action: String, ms: Int) {
        let start = Date()
        let session = LanguageModelSession(instructions: instructions)
        let response = try await session.respond(
            to: "Command: \(command)", generating: RobotAction.self)
        return (response.content.rawValue, Int(Date().timeIntervalSince(start) * 1000))
    }
}
