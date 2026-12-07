// The pet screen: face + conversation loop (listen -> think -> speak -> listen).
//
// Settings (see tools/run.sh --env):
//   BRAIN_PET=1                 the pet: listens, answers aloud, shows feelings
//   BRAIN_PET_SAY='["Hi","..."]' test without the microphone: these lines are
//                               treated as heard, one after another; then it quits
//   BRAIN_PET_FACES=1           save a picture of every feeling to Documents/logs, quit
//   BRAIN_PET_NAME, BRAIN_PET_PITCH (default 1.6), BRAIN_PET_RATE (0.52),
//   BRAIN_PET_VOICE, BRAIN_PET_LOCALE (en-IN), BRAIN_PET_PAUSE (1.1 s of quiet = done talking)

import AVFoundation
import SwiftUI

/// An answer the Mac started writing while the person was still talking.
@MainActor
final class PetGuess {
    let heard: String
    var feeling: Feeling?
    var sentences: [String] = []
    var live: ((String) -> Void)?        // set when the guess is taken: later sentences go straight to the voice
    var task: Task<MacBrainAnswer?, Never>?
    var pictures = 0                     // how many camera pictures went with it
    init(_ heard: String) { self.heard = heard }
}

@MainActor
final class PetBrain: ObservableObject {
    private var guess: PetGuess?
    private var guessCount = 0
    private let guessing = BrainLog.setting("BRAIN_PET_GUESS") != "0"
    // Off by default: on 2026-12-06 making the sound ahead made every sentence 2-3 times slower to make (see LOG).
    private let soundAhead = BrainLog.setting("BRAIN_PET_SOUND_AHEAD") == "1"

    /// The gate (first, crude version): do these words need eyes? Then the brain gets the cameras' pictures.
    /// English and Hindi (both scripts) words about seeing, showing, finding, colours, "this/that".
    static let eyeWords = ["see", "look", "watch", "show", "find", "where", "what is this", "what's this", "what is that", "who is",
                           "colour", "color", "wearing", "holding", "in front", "how many", "read", "this", "that",
                           "dekh", "dikh", "kahan", "kidhar", "yeh kya", "ye kya", "rang", "dhund", "kitne",
                           "देख", "दिख", "कहाँ", "कहां", "किधर", "यह क्या", "ये क्या", "रंग", "ढूँढ", "ढूंढ", "कितने", "यह", "ये"]
    static let personWords = ["who", "wearing", "my face", "looking at you", "do i look", "am i ", "see me", "my hand", "my shirt",
                              "kaun", "pehna", "mujhe dekh", "mera chehra", "कौन", "पहन", "मुझे देख", "चेहरा"]
    private func pictures(for heard: String) -> [(name: String, jpeg: Data)] {
        guard BrainLog.setting("BRAIN_PET_SEE") != "0" else { return [] }
        let low = " " + heard.lowercased() + " "
        guard BrainLog.setting("BRAIN_PET_SEE") == "always" || PetBrain.eyeWords.contains(where: { low.contains($0) }) else { return [] }
        // One camera per question (two pictures took twice as long): the front one when the words are about the
        // person, else the back one. BRAIN_PET_SEE=both sends both.
        let person = PetBrain.personWords.contains(where: { low.contains($0) })
        let names = BrainLog.setting("BRAIN_PET_SEE") == "both" ? ["back", "front"] : [person ? "front" : "back"]
        return names.compactMap { name in eyes.picture(name).map { (name, $0) } }
    }

    /// Called on every change of the heard words. Drops the answer being written for the older
    /// words and starts one for these. If the person stops here, that answer is already on its way.
    @available(iOS 26.0, *)
    private func thinkAhead(_ text: String, _ mind: PetMind) {
        guard guessing, mind.mac != nil, isOwner || !ownerChecked else { return }
        guess?.task?.cancel()
        let g = PetGuess(text)
        guess = g
        g.task = Task { [weak self, weak g] in
            try? await Task.sleep(for: .milliseconds(120))      // words arriving in a burst cost one question, not five
            if Task.isCancelled { return nil }
            let seen = self?.pictures(for: text) ?? []
            if !seen.isEmpty {                                  // a question with a picture costs the Mac more: wait a little longer
                try? await Task.sleep(for: .milliseconds(180))
                if Task.isCancelled { return nil }
            }
            self?.guessCount += 1
            g?.pictures = seen.count
            return await mind.guess(to: text, pictures: seen, onFeeling: { g?.feeling = $0 }, onSentence: {
                guard let g else { return }
                g.sentences.append($0)
                if let live = g.live {
                    live($0)
                } else if g.sentences.count == 1, self?.guess === g, self?.soundAhead == true {
                    self?.voice.makeAhead($0)       // the person may be done: have the sound ready too
                }
            })
        }
    }
    private var ownerChecked: Bool { BrainLog.setting("BRAIN_PET_OWNER_CHECK") != "0" && BrainLog.setting("BRAIN_PET_SAY") == nil }

    let face = FaceInput()
    @Published var caption = ""
    private let voice = PetVoice()
    private var ears: PetEars?
    private let eyes = PetEyes()
    private var memory: PetMemory?
    private var learning: Task<Void, Never>?
    private var isOwner = true          // false after Face ID said "not the owner"
    private var needsOwnerCheck = false // set when a face comes back after a minute away
    private var ownerKnown = false      // true once Face ID has given a real yes or no
    private var lastOwnerAsk = Date.distantPast
    private var faceLog = (seen: 0, missed: 0, ms: 0, last: Date())
    private let name = BrainLog.setting("BRAIN_PET_NAME") ?? "Bolt"

    func run() async {
        UIApplication.shared.isIdleTimerDisabled = true      // keep the screen on
        voice.onWord = { [face] in face.lastWord = Date() }
        guard #available(iOS 26.0, *) else {
            caption = "I need iOS 26 or newer to think."
            return
        }
        guard ActionChooser.availability == "available" else {
            BrainLog.event("error", ["where": "pet", "message": "language model: \(ActionChooser.availability)"])
            face.feeling = .sad
            caption = "My thinking part is not ready (Apple Intelligence)."
            return
        }
        let memory = PetMemory()
        self.memory = memory
        let mind = PetMind(name: name, memory: memory)
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker])
            try session.setActive(true)
        } catch {
            BrainLog.event("error", ["where": "pet_audio", "message": "\(error)"])
        }

        await voice.prepare()
        if let mac = mind.mac {
            var pings: [Int] = []
            for _ in 0..<5 { if let ms = await mac.ping() { pings.append(ms) } }
            BrainLog.event("pet_mac", ["reachable": !pings.isEmpty, "ping_ms": pings])
            if pings.isEmpty { mac.failed() }
        }
        if BrainLog.setting("BRAIN_PET_LOOK") != "0" {
            eyes.onFace = { [weak self] face, ms in self?.saw(face, ms) }
            let ok = await eyes.start()
            BrainLog.event("pet_eyes", ["started": ok, "cameras": eyes.cameras])
        }

        // BRAIN_PET_SPEAK='["...","..."]': say these lines exactly (no brain), log how they were read, quit.
        if let json = BrainLog.setting("BRAIN_PET_SPEAK") {
            for line in (try? JSONDecoder().decode([String].self, from: Data(json.utf8))) ?? [] {
                let pieces = PetSpeechText.pieces(line)
                BrainLog.event("pet_speak", ["text": line, "pieces": pieces.map { "\($0.language): \($0.text)" },
                    "hindi_sounds": pieces.filter { $0.language == "hi" }.flatMap { $0.text.split(separator: " ").map { PetSpeechText.hindiSounds(String($0)) } }])
                caption = line
                face.speaking = true
                await voice.speak(line)
                face.speaking = false
                BrainLog.event("pet_spoken", ["first_sound_ms": voice.firstSoundMs, "sound_ms": voice.soundMs])
                try? await Task.sleep(for: .milliseconds(500))
            }
            BrainLog.event("bench_done", [:])
            BrainLog.flush()
            exit(0)
        }

        // Test mode: lines given by the Mac instead of the microphone.
        if let json = BrainLog.setting("BRAIN_PET_SAY") {
            let lines = (try? JSONDecoder().decode([String].self, from: Data(json.utf8))) ?? []
            // BRAIN_PET_SAY_SPOKEN=1: the line arrives word by word (4 words a second) like speech,
            // then the usual quiet wait, so thinking ahead can be measured without a microphone.
            let spoken = BrainLog.setting("BRAIN_PET_SAY_SPOKEN") == "1"
            let pause = Double(BrainLog.setting("BRAIN_PET_PAUSE") ?? "") ?? 1.1
            for line in lines {
                var lastWord: Date?
                if spoken {
                    var partial = ""
                    for word in line.split(separator: " ") {
                        if !partial.isEmpty { try? await Task.sleep(for: .milliseconds(250)) }
                        partial += (partial.isEmpty ? "" : " ") + word
                        caption = partial
                        thinkAhead(partial, mind)
                    }
                    lastWord = Date()
                    try? await Task.sleep(for: .milliseconds(Int(pause * 1000)))
                }
                await turn(mind, heard: line, listenMs: 0, lastWord: lastWord)
                await learning?.value            // tests wait until the memory is written
            }
            BrainLog.event("bench_done", ["pet_turns": lines.count])
            BrainLog.flush()
            exit(0)
        }

        guard await PetEars.permission() else {
            BrainLog.event("error", ["where": "pet", "message": "microphone or speech permission refused"])
            face.feeling = .sad
            caption = "I cannot hear: allow Microphone and Speech Recognition in Settings."
            return
        }
        let ears = PetEars()
        self.ears = ears
        ears.onLevel = { [face] in face.micLevel = $0 }
        ears.onPartial = { [weak self] in
            self?.caption = $0
            self?.thinkAhead($0, mind)
        }

        await checkOwner(mind)
        // The pet greets in its own words, from what it remembers (name, how long it has been).
        if let hello = try? await mind.reply(to: "(Your friend has just come to you. Greet them in your own way, in one short sentence.)") {
            await say(hello.say, feeling: hello.feeling)
        } else {
            await say("Hi! I am \(name).", feeling: .happy)
        }
        while !Task.isCancelled {
            if needsOwnerCheck {
                await checkOwner(mind)
                if let hello = try? await mind.reply(to: "(Someone has just come to you. Greet them in one short sentence.)") {
                    await say(hello.say, feeling: hello.feeling)
                }
            }
            face.feeling = .listening
            let start = Date()
            let heard = await ears.listen()
            if heard.isEmpty {
                face.feeling = .neutral
                try? await Task.sleep(for: .milliseconds(300))
                continue
            }
            await turn(mind, heard: heard, listenMs: Int(Date().timeIntervalSince(start) * 1000), lastWord: ears.lastWordAt)
        }
    }

    /// One answer from the face finder. Logs a summary once a second.
    private func saw(_ found: (x: Double, y: Double, size: Double)?, _ ms: Int) {
        if let found {
            // Ask "is this my owner?" when a face shows up and the pet does not know who it is:
            // nobody was checked yet, or the last person left more than a minute ago.
            let cameBack = face.lookSeen != .distantPast && Date().timeIntervalSince(face.lookSeen) > 60
            if (!ownerKnown || cameBack), !needsOwnerCheck, Date().timeIntervalSince(lastOwnerAsk) > 30 {
                needsOwnerCheck = true
                ears?.cancel()          // stop waiting for speech, so the check can happen now
            }
            face.look = (found.x, found.y)
            face.lookSeen = Date()
            faceLog.seen += 1
        } else {
            faceLog.missed += 1
        }
        faceLog.ms += ms
        if Date().timeIntervalSince(faceLog.last) >= 1 {
            let n = faceLog.seen + faceLog.missed
            BrainLog.event("pet_face", [
                "seen": faceLog.seen, "looks": n, "find_ms": faceLog.ms / max(1, n),
                "x": (found?.x ?? 0), "y": (found?.y ?? 0), "size": (found?.size ?? 0),
            ])
            faceLog = (0, 0, 0, Date())
        }
    }

    /// Waits (up to 8 s) until a face is in view, then asks Face ID whether it is the owner.
    @available(iOS 26.0, *)
    private func checkOwner(_ mind: PetMind) async {
        needsOwnerCheck = false
        guard BrainLog.setting("BRAIN_PET_OWNER_CHECK") != "0" else { return }
        face.feeling = .curious
        caption = "Is that you?"
        for _ in 0..<40 where Date().timeIntervalSince(face.lookSeen) > 0.5 {
            try? await Task.sleep(for: .milliseconds(200))
        }
        guard Date().timeIntervalSince(face.lookSeen) <= 0.5 else {
            // Nobody in view: do not ask Face ID (it would give up and call it a "no").
            // Until someone is checked, the pet keeps its memories to itself.
            isOwner = false
            ownerKnown = false
            mind.setOwner(false)
            BrainLog.event("pet_owner", ["owner": false, "face_id_asked": false, "why": "no face in view", "ms": 0])
            return
        }
        lastOwnerAsk = Date()
        let answer = await PetOwner.check()
        isOwner = answer.ok
        // "Cancelled" (the phone locked, the app left the screen) is not an answer: ask again later.
        ownerKnown = answer.ok || !answer.why.lowercased().contains("cancel")
        needsOwnerCheck = false     // a face seen while Face ID was busy must not cause a second question
        mind.setOwner(isOwner)
        BrainLog.event("pet_owner", ["owner": answer.ok, "face_id_asked": answer.checked, "why": answer.why,
                                     "ms": answer.ms, "known": ownerKnown])
    }

    @available(iOS 26.0, *)
    private func turn(_ mind: PetMind, heard: String, listenMs: Int, lastWord: Date? = nil) async {
        caption = heard
        face.feeling = .thinking
        do {
            let heardAt = Date()
            var speaking = false, shown = ""
            // The answer arrives in pieces: the feeling first (the face changes at once), then each
            // sentence, which is spoken while the rest is still being written.
            let speak: (String) -> Void = { [self] sentence in
                if !speaking {
                    speaking = true
                    voice.begin()
                    face.speaking = true
                }
                shown += (shown.isEmpty ? "" : " ") + sentence
                caption = shown
                voice.add(sentence)
            }
            BrainLog.event("pet_turn_start", ["heard": heard, "guess_for": guess?.heard ?? "", "sentences": guess?.sentences ?? []])
            var answer: (say: String, feeling: Feeling, job: String, target: String, ms: Int)?
            let guesses = guessCount
            guessCount = 0
            var guessReady = 0
            var sent = 0
            // Was an answer to exactly these words already started while the person was talking? Then use it.
            if let g = guess, g.heard == heard {
                if let feeling = g.feeling { face.feeling = feeling }
                guessReady = g.sentences.count
                sent = g.pictures
                g.sentences.forEach(speak)
                g.live = speak
                if let a = await g.task?.value {
                    mind.adopt(heard, a)
                    answer = (a.say, Feeling(rawValue: a.feeling) ?? .neutral, a.job, a.target, Int(Date().timeIntervalSince(heardAt) * 1000))
                }
            }
            let guessed = answer != nil
            guess?.task?.cancel()
            guess = nil
            if answer == nil {
                let seen = pictures(for: heard)
                sent = seen.count
                answer = try await mind.reply(to: heard, pictures: seen, onFeeling: { [face] in face.feeling = $0 }, onSentence: speak)
            }
            guard let answer else { return }
            // While it speaks, a second question to the model: is this worth remembering?
            if isOwner { learning = Task { [memory] in await memory?.learn(from: heard) } }   // strangers are not remembered
            let start = Date()
            face.feeling = answer.feeling
            await voice.finish()
            face.speaking = false
            try? await Task.sleep(for: .milliseconds(400))     // let its own sound die away (see say)
            BrainLog.event("pet_turn", [
                "pictures": sent, "sound_ready": voice.usedReady, "guessed": guessed, "guesses": guesses, "guess_sentences_ready": guessReady,
                "last_word_to_sound_ms": lastWord.map { Int((voice.firstSoundAt ?? Date()).timeIntervalSince($0) * 1000) } ?? 0,
                "to_first_sound_ms": Int((voice.firstSoundAt ?? Date()).timeIntervalSince(heardAt) * 1000),
                "mac_feeling_ms": mind.lastBrain == "mac" ? mind.lastMac.feelingMs : 0,
                "mac_sentence_ms": mind.lastBrain == "mac" ? mind.lastMac.sentenceMs : 0,
                "heard": heard, "say": answer.say, "feeling": answer.feeling.rawValue, "job": answer.job, "target": answer.target,
                "listen_ms": listenMs, "think_ms": answer.ms, "first_sound_ms": voice.firstSoundMs,
                "brain": mind.lastBrain, "mac_first_ms": mind.lastBrain == "mac" ? mind.lastMac.firstMs : 0,
                "mac_own_ms": mind.lastBrain == "mac" ? mind.lastMac.macMs : 0,
                "tts": voice.engine, "tts_make_ms": voice.makeMs, "tts_sound_ms": voice.soundMs,
                "speak_ms": Int(Date().timeIntervalSince(start) * 1000),
            ])
        } catch {
            BrainLog.event("error", ["where": "pet_mind", "heard": heard, "message": "\(error)"])
            await say("Oops, my brain got tangled. Say it again?", feeling: .shy)
        }
    }

    private func say(_ text: String, feeling: Feeling) async {
        caption = text
        face.feeling = feeling
        face.speaking = true
        await voice.speak(text)
        face.speaking = false
        // Let the last of its own sound die away, or it hears itself ("I am Bolt" came back as "I am bored").
        try? await Task.sleep(for: .milliseconds(400))
    }
}

struct PetView: View {
    @StateObject private var brain = PetBrain()

    var body: some View {
        ZStack(alignment: .bottom) {
            PetFaceView(input: brain.face)
            Text(brain.caption)
                .font(.system(size: 17, weight: .medium, design: .rounded))
                .foregroundStyle(.white.opacity(0.55))
                .multilineTextAlignment(.center)
                .padding(.horizontal, 28)
                .padding(.bottom, 36)
        }
        .statusBarHidden()
        .persistentSystemOverlays(.hidden)
        .task { await brain.run() }
    }
}

/// BRAIN_PET_FACES=1: one picture with every feeling, saved next to the logs.
struct PetFacesSheet: View {
    var body: some View {
        Text("Saving faces").task {
            let sheet = VStack(spacing: 6) {
                ForEach(0..<3, id: \.self) { row in
                    HStack(spacing: 6) {
                        ForEach(0..<4, id: \.self) { column in
                            let feeling = Feeling.allCases[row * 4 + column]
                            ZStack(alignment: .top) {
                                PetFaceStill(feeling: feeling)
                                Text(feeling.rawValue).font(.system(size: 22, weight: .bold))
                                    .foregroundStyle(.white).padding(.top, 60)
                            }
                            .frame(width: 402, height: 874)
                            .clipShape(RoundedRectangle(cornerRadius: 40))
                        }
                    }
                }
            }
            .padding(6)
            .background(Color(white: 0.15))
            let renderer = ImageRenderer(content: sheet)
            renderer.scale = 1
            var saved = false
            if let data = renderer.uiImage?.jpegData(compressionQuality: 0.9),
               let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
                let folder = docs.appendingPathComponent("logs")
                try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                saved = (try? data.write(to: folder.appendingPathComponent("pet-faces.jpg"))) != nil
            }
            BrainLog.event("bench_done", ["pet_faces_saved": saved])
            BrainLog.flush()
            exit(0)
        }
    }
}
