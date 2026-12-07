// What the pet remembers about its friend between days. Kept in one small file on
// the phone (Documents/pet/memory.json); nothing leaves the phone.
//
// After each thing the person says, a second, separate question goes to the on-device
// language model: "does this tell a lasting fact about the person?" If yes, the fact is
// saved. At the next start the saved facts are given to the pet as part of who it is.
//
// BRAIN_PET_MEMORY_FILE=name.json uses another file (tests). BRAIN_PET_MEMORY_RESET=1 empties it first.

import Foundation
import FoundationModels

struct PetMemoryData: Codable {
    struct Fact: Codable {
        var text: String
        var day: Date
    }
    var friendName = ""
    var facts: [Fact] = []
    var lastSeen: Date?
    var meetings = 0
}

@available(iOS 26.0, *)
@Generable
struct MemoryNote {
    @Guide(description: "True only if the message states a lasting fact about the speaker: their name, what they like or dislike, family, friends, pets, work, home, birthday, or a plan. False for questions, commands, greetings and passing moods.")
    var keep: Bool
    @Guide(description: "The fact as one short sentence that starts with 'My friend', for example: My friend has a dog called Bruno. Empty if keep is false.")
    var fact: String
    @Guide(description: "The speaker's own first name, only if they say it in this message. Otherwise empty.")
    var name: String
}

@MainActor
final class PetMemory {
    private(set) var data = PetMemoryData()
    private let file: URL
    /// How long since the pet last saw its friend, measured at this start (nil = first meeting).
    let away: TimeInterval?

    init() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let folder = docs.appendingPathComponent("pet")
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        file = folder.appendingPathComponent(BrainLog.setting("BRAIN_PET_MEMORY_FILE") ?? "memory.json")
        if BrainLog.setting("BRAIN_PET_MEMORY_RESET") != nil { try? FileManager.default.removeItem(at: file) }
        if let saved = try? Data(contentsOf: file),
           let decoded = try? JSONDecoder().decode(PetMemoryData.self, from: saved) {
            data = decoded
        }
        away = data.lastSeen.map { Date().timeIntervalSince($0) }
        data.lastSeen = Date()
        data.meetings += 1
        save()
        BrainLog.event("pet_memory_loaded", [
            "facts": data.facts.count, "has_name": !data.friendName.isEmpty,
            "meetings": data.meetings, "away_s": Int(away ?? -1),
        ])
    }

    private func save() {
        if let encoded = try? JSONEncoder().encode(data) { try? encoded.write(to: file, options: .atomic) }
    }

    /// The part of the pet's instructions that holds its memories and the time.
    var forInstructions: String {
        let clock = DateFormatter()
        clock.dateFormat = "EEEE d MMMM, h a"
        var text = "\nNow it is \(clock.string(from: Date())). "
        if let away {
            text += "You last saw your friend \(PetMemory.span(away)) ago. "
        } else {
            text += "You are meeting this person for the first time: you do not know their name yet, so ask for it soon. "
        }
        if !data.friendName.isEmpty { text += "Your friend's name is \(data.friendName). " }
        if !data.facts.isEmpty {
            text += "Things you remember about your friend (with the day you learned them):\n"
            let day = DateFormatter()
            day.dateFormat = "EEEE d MMMM"
            // Each memory carries the day it was learned, so "yesterday" and "last week" can be answered.
            text += data.facts.suffix(40).map { "- [\(day.string(from: $0.day))] \($0.text)" }.joined(separator: "\n")
            text += "\nUse what you remember when it fits, like a friend would. Do not recite the list."
        }
        return text
    }

    static func span(_ seconds: TimeInterval) -> String {
        switch seconds {
        case ..<120: return "a moment"
        case ..<5400: return "\(Int(seconds / 60)) minutes"
        case ..<129600: return "\(Int((seconds / 3600).rounded())) hours"
        default: return "\(Int((seconds / 86400).rounded())) days"
        }
    }

    /// Asks the model whether `heard` holds something worth keeping, and keeps it.
    @available(iOS 26.0, *)
    func learn(from heard: String) async {
        let start = Date()
        let session = LanguageModelSession(instructions: """
            You keep the memory of a pet robot. You are given one thing its friend said. \
            Decide whether it states a lasting fact about the friend that the pet should still know next week.
            """)
        guard let note = try? await session.respond(to: heard, generating: MemoryNote.self).content else { return }
        var name = note.name.trimmingCharacters(in: .whitespacesAndNewlines)
        // The model often leaves the name field empty; then take it from the words themselves.
        if name.isEmpty, let found = heard.firstMatch(of: /(?i)\bmy name is ([\p{L}]+)|\bcall me ([\p{L}]+)/) {
            name = String(found.1 ?? found.2 ?? "")
        }
        let fact = note.fact.trimmingCharacters(in: .whitespacesAndNewlines)
        var kept = false
        // The name is trusted only if the person really said that word.
        if !name.isEmpty, name.count < 25, heard.lowercased().contains(name.lowercased()), name != data.friendName {
            data.friendName = name
            kept = true
        }
        if note.keep, !fact.isEmpty, !data.facts.contains(where: { $0.text.lowercased() == fact.lowercased() }) {
            data.facts.append(.init(text: fact, day: Date()))
            if data.facts.count > 200 { data.facts.removeFirst(data.facts.count - 200) }
            kept = true
        }
        if kept { save() }
        // The words themselves are not logged: memories are private and stay on the phone.
        BrainLog.event("pet_memory", [
            "kept": kept, "facts": data.facts.count, "has_name": !data.friendName.isEmpty,
            "ms": Int(Date().timeIntervalSince(start) * 1000),
        ])
    }
}
