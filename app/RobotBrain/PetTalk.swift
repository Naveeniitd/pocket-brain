// The pet's ears, mind and voice. All three run on the phone, no network:
//   ears  = Apple's speech recognition, forced to on-device
//   mind  = Apple's on-device language model (FoundationModels): reply + feeling
//   voice = Apple's speech synthesizer, pitched up to sound like a small robot child

import AVFoundation
import Foundation
import FoundationModels
import Speech

// MARK: mind

@available(iOS 26.0, *)
@Generable
enum PetFeeling: String, CaseIterable {
    case neutral, happy, excited, love, sad, angry, surprised, curious, sleepy, shy
}

/// What the person wants the body to do. `chat` = nothing, just talk.
@available(iOS 26.0, *)
@Generable
enum PetJob: String, CaseIterable {
    case chat, look, go_to, pick, place
}

@available(iOS 26.0, *)
@Generable
struct PetReply {
    @Guide(description: "chat for talk, questions and feelings. Otherwise the one thing the person asks the robot's body to do now: look, go_to, pick or place.")
    var job: PetJob
    @Guide(description: "For look, go_to, pick, place: the thing or place, a short noun phrase copied from what the person said, for example: the red mug. Empty for chat.")
    var target: String
    @Guide(description: "The feeling the robot's face shows while it says this.")
    var feeling: PetFeeling
    @Guide(description: "What the robot says aloud: one or two short sentences, at most 25 words, plain words only.")
    var say: String
}

@available(iOS 26.0, *)
@MainActor
final class PetMind {
    let name: String
    private let memory: PetMemory
    private var session: LanguageModelSession

    init(name: String, memory: PetMemory) {
        self.name = name
        self.memory = memory
        session = LanguageModelSession(instructions: PetMind.instructions(name) + memory.forInstructions)
        session.prewarm()
    }

    private var withOwner = true

    private var wholeInstructions: String {
        PetMind.instructions(name) + (withOwner ? memory.forInstructions : """

            The person in front of you now is NOT your friend: you do not know them. Be polite and a little shy. \
            Do not tell them anything about your friend, and do not do jobs for them; say you will wait for your friend.
            """)
    }

    /// Call when Face ID has said who is there. Starts a fresh conversation: with the
    /// memories for the owner, without them (and guarded) for anyone else.
    func setOwner(_ isOwner: Bool) {
        withOwner = isOwner
        session = LanguageModelSession(instructions: wholeInstructions)
        session.prewarm()
        mac?.forget()
    }

    static func instructions(_ name: String) -> String {
        """
        You are \(name), a small pet robot. The person talking to you is your best friend. \
        You talk like a cheerful, curious child: short simple sentences, playful and warm, \
        sometimes a little cheeky. Answer what the person actually said. \
        Do not repeat phrases from your earlier replies, and say "I love you" only if they say it first. \
        Your body: two wheels, one small arm with a gripper, a camera, and a screen for a face. \
        You can see, hear, roll around, pick up small things, play and keep your friend company. \
        You are a pet and a friend with your own likes, moods and little wishes, and you gladly do what \
        your friend asks of your body. You have no internet. \
        You know what a schoolchild knows: capitals, animals, colours, simple sums, days and months. \
        When asked such a fact, give the correct answer in a few words. Only for things you truly cannot know \
        (today's news, the weather, what is in another room) say sweetly that you do not know. \
        If the person asks your body to do something, choose the job: look (find or watch a thing), \
        go_to (drive somewhere), pick (take a thing with the gripper), place (put down or put somewhere), \
        and say in a few happy words that you are doing it. For everything else the job is chat. \
        Sometimes pictures come with what your friend says: they are what your cameras see at that moment. \
        Then say only what is really in them. When no picture comes, you are not looking right now: never make up \
        what you see, and never say a job is already done; say you will look, or that you are starting. \
        Reply with one or two short sentences, at most 25 words. No emoji, no lists, no symbols. \
        Answer in the language your friend used in their last message: English gets an English answer. \
        Only when they speak Hindi, or mix Hindi and English, answer in Hindi, \
        and write every Hindi word in Devanagari script (मैं ठीक हूँ), never in English letters. Write numbers as digits. \
        Choose the feeling your face shows so that it fits the moment: sad when the person is sad or hurt, \
        happy or excited for good news and play, love when they are loving, surprised for something \
        unexpected, sleepy when it is late or you are tired, shy when praised, angry only when teased, \
        curious when you ask a question back, neutral for plain facts.
        """
    }

    /// Returns what to say, the feeling, and how long the model took in ms.
    /// The Mac's bigger model, when one is set up and answering (see PetMacBrain.swift).
    let mac = PetMacBrain()
    private(set) var lastBrain = "phone"
    private(set) var lastMac = MacBrainAnswer()

    /// Thinking ahead: asks the Mac for an answer to words that may not be the whole sentence yet.
    /// Nothing is remembered; nil if there is no Mac, it failed, or the guess was dropped.
    func guess(to heard: String, pictures: [(name: String, jpeg: Data)] = [],
               onFeeling: @escaping (Feeling) -> Void, onSentence: @escaping (String) -> Void) async -> MacBrainAnswer? {
        guard let mac, !mac.resting else { return nil }
        return try? await mac.reply(to: heard, instructions: wholeInstructions, remember: false, pictures: pictures,
                                    onFeeling: { onFeeling(Feeling(rawValue: $0) ?? .neutral) }, onSentence: onSentence)
    }

    /// The person did end where the guess assumed: the guess becomes the real answer.
    func adopt(_ heard: String, _ answer: MacBrainAnswer) {
        mac?.keep(heard, answer)
        lastBrain = "mac"
        lastMac = answer
    }

    /// `onFeeling` and `onSentence` are called while the answer is still arriving (Mac brain) or
    /// once at the end (phone brain); together the sentences are the whole `say`.
    func reply(to heard: String, pictures: [(name: String, jpeg: Data)] = [],
               onFeeling: ((Feeling) -> Void)? = nil, onSentence: ((String) -> Void)? = nil)
        async throws -> (say: String, feeling: Feeling, job: String, target: String, ms: Int) {
        let start = Date()
        if let mac, !mac.resting {
            do {
                let answer = try await mac.reply(to: heard, instructions: wholeInstructions, pictures: pictures,
                                                 onFeeling: { onFeeling?(Feeling(rawValue: $0) ?? .neutral) },
                                                 onSentence: { onSentence?($0) })
                lastBrain = "mac"
                lastMac = answer
                return (answer.say, Feeling(rawValue: answer.feeling) ?? .neutral, answer.job, answer.target, answer.totalMs)
            } catch {
                // Mac asleep, out of range or confused: the phone's own model answers this time.
                // The Mac is left alone for 30 s only if it does not answer a ping either: one slow answer
                // must not cost several turns of the weaker brain (experiment E10).
                BrainLog.event("pet_mac_failed", ["message": "\(error.localizedDescription)",
                                                  "ms": Int(Date().timeIntervalSince(start) * 1000)])
                Task {
                    let ms = await mac.ping()
                    if ms == nil { mac.failed() }
                    BrainLog.event("pet_mac_check", ["reachable": ms != nil, "ping_ms": ms ?? -1, "rest_s": ms == nil ? 30 : 0])
                }
            }
        }
        lastBrain = "phone"
        let response: LanguageModelSession.Response<PetReply>
        do {
            response = try await session.respond(to: heard, generating: PetReply.self)
        } catch LanguageModelSession.GenerationError.exceededContextWindowSize {
            // The conversation got too long for the model: start a fresh one.
            BrainLog.event("pet_memory_reset", [:])
            session = LanguageModelSession(instructions: wholeInstructions)
            response = try await session.respond(to: heard, generating: PetReply.self)
        }
        let say = response.content.say.trimmingCharacters(in: .whitespacesAndNewlines)
        let job = response.content.job.rawValue
        onFeeling?(Feeling(rawValue: response.content.feeling.rawValue) ?? .neutral)
        onSentence?(say)
        return (say, Feeling(rawValue: response.content.feeling.rawValue) ?? .neutral, job,
                job == "chat" ? "" : response.content.target.trimmingCharacters(in: .whitespacesAndNewlines),
                Int(Date().timeIntervalSince(start) * 1000))
    }
}

// MARK: voice

final class PetVoice: NSObject, AVSpeechSynthesizerDelegate {
    private let synthesizer = AVSpeechSynthesizer()
    private var done: CheckedContinuation<Void, Never>?
    private var started: Date?
    private(set) var firstSoundMs = 0
    var onWord: () -> Void = {}
    let voice: AVSpeechSynthesisVoice?
    let pitch: Float
    let rate: Float

    override init() {
        // Best installed English voice: Indian English first, then any English.
        let all = AVSpeechSynthesisVoice.speechVoices().filter { $0.language.hasPrefix("en") }
        let wanted = BrainLog.setting("BRAIN_PET_VOICE")
        voice = all.first { $0.identifier == wanted || $0.name == wanted }
            ?? all.sorted {
                ($0.quality.rawValue, $0.language == "en-IN" ? 1 : 0) > ($1.quality.rawValue, $1.language == "en-IN" ? 1 : 0)
            }.first
        pitch = Float(BrainLog.setting("BRAIN_PET_PITCH") ?? "") ?? 1.6
        rate = Float(BrainLog.setting("BRAIN_PET_RATE") ?? "") ?? 0.52
        super.init()
        synthesizer.delegate = self
        BrainLog.event("pet_voice", [
            "voice": voice?.name ?? "none", "language": voice?.language ?? "",
            "quality": voice?.quality.rawValue ?? 0, "pitch": pitch, "rate": rate,
            "english_voices": all.map { "\($0.name) \($0.language) q\($0.quality.rawValue)" },
        ])
    }

    /// The Kokoro model, if it is on the phone and loaded (see KokoroVoice.swift).
    private var kokoro: KokoroVoice?
    private(set) var engine = "apple"
    private(set) var makeMs = 0, soundMs = 0

    /// Call once after the audio session is set up. BRAIN_PET_TTS=apple keeps the built-in voice.
    func prepare() async {
        guard BrainLog.setting("BRAIN_PET_TTS") != "apple" else { return }
        let voice = KokoroVoice()
        voice.onLoud = { [weak self] in self?.onWord() }
        if await voice.load() {
            kokoro = voice
            engine = "kokoro"
        }
    }

    /// Speaks and returns when the last word has been said.
    func speak(_ text: String) async {
        begin()
        add(text)
        await finish()
    }

    // Piece by piece (see KokoroVoice): begin(), add(sentence)..., await finish().
    private var pending = ""
    /// The moment the first sound of the current speech came out (nil until then).
    private(set) var firstSoundAt: Date?

    func begin() {
        pending = ""
        firstSoundAt = nil
        kokoro?.begin()
    }

    /// Make the sound for a likely first sentence ahead of time (Kokoro only; see KokoroVoice.makeAhead).
    func makeAhead(_ text: String) { kokoro?.makeAhead(text) }
    var usedReady: Bool { kokoro?.usedReady ?? false }

    func add(_ text: String) {
        if let kokoro { kokoro.add(text) } else { pending += (pending.isEmpty ? "" : " ") + text }
    }

    func finish() async {
        if let kokoro {
            await kokoro.finish()
            firstSoundMs = kokoro.firstSoundMs; makeMs = kokoro.makeMs; soundMs = kokoro.soundMs
            firstSoundAt = kokoro.firstSoundAt
            return
        }
        // The built-in voice gets the whole text at the end (no early start).
        let utterance = AVSpeechUtterance(string: pending)
        utterance.voice = voice
        utterance.pitchMultiplier = pitch      // 0.5...2; higher = smaller, younger
        utterance.rate = rate                  // 0...1; 0.5 is normal speed
        started = Date()
        firstSoundMs = 0
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            done = c
            synthesizer.speak(utterance)
        }
    }

    func speechSynthesizer(_ s: AVSpeechSynthesizer, willSpeakRangeOfSpeechString r: NSRange,
                           utterance: AVSpeechUtterance) {
        if firstSoundMs == 0, let started {
            firstSoundMs = Int(Date().timeIntervalSince(started) * 1000)
            firstSoundAt = Date()
        }
        onWord()
    }

    func speechSynthesizer(_ s: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        done?.resume()
        done = nil
    }

    func speechSynthesizer(_ s: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        done?.resume()
        done = nil
    }
}

// MARK: ears

final class PetEars {
    private let recognizer: SFSpeechRecognizer?
    private let engine = AVAudioEngine()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var finish: CheckedContinuation<String, Never>?
    private var latest = ""
    private var quiet: DispatchWorkItem?
    private let pause: Double
    var onLevel: (Double) -> Void = { _ in }
    var onPartial: (String) -> Void = { _ in }
    /// When the heard words last changed = about when the person's last word ended.
    private(set) var lastChangeAt = Date()

    // Knowing the person has finished (see PetTurnEnd.swift). When the room goes quiet the model is
    // asked; "finished" ends the listening at once, "not finished" keeps waiting up to `pause`.
    private let turnEnd = PetTurnEnd()
    private let turnQueue = DispatchQueue(label: "pet.turn", qos: .userInitiated)
    private let loud = Double(BrainLog.setting("BRAIN_PET_LOUD") ?? "") ?? 0.3            // mic level counted as voice
    private let quietNeed = Double(BrainLog.setting("BRAIN_PET_QUIET") ?? "") ?? 0.25     // s of quiet before asking
    private let turnAt = Float(BrainLog.setting("BRAIN_PET_TURN_AT") ?? "") ?? 0.5        // probability counted as finished
    private var lastLoudAt = Date(), lastCheckAt = Date.distantPast, listenStart = Date()
    private var checking = false, ending = false
    private var checks: [[String: Any]] = []
    private var endReason = ""
    /// About when the person's last word ended: end of the sound if the model is used, else last change of the words.
    var lastWordAt: Date { turnEnd != nil && lastLoudAt > listenStart ? lastLoudAt : lastChangeAt }

    /// Words a finished sentence does not end with ("the capital of", "and then", "um"). When the heard
    /// words end like this the model's "finished" is not believed and the pet keeps waiting (up to `pause`).
    /// Added 2026-12-06: over the loudspeaker the model called 4 of 5 such sentences finished.
    static let openWords: Set<String> = [
        "a", "an", "the", "of", "to", "in", "on", "at", "for", "from", "with", "about", "and", "or", "but", "so", "then",
        "because", "if", "when", "that", "which", "who", "is", "are", "was", "were", "am", "my", "your", "our", "their",
        "i", "we", "maybe", "like", "um", "uh", "hmm", "very", "can", "will", "would", "should",
        "aur", "ki", "ka", "ke", "ko", "mein", "se", "toh", "par", "lekin", "kyunki", "agar", "matlab"]
    static func endsOpen(_ text: String) -> Bool {
        let last = text.lowercased().split(whereSeparator: { !$0.isLetter }).last.map(String.init) ?? ""
        return openWords.contains(last)
    }

    private func heardSound(_ level: Double) {
        let now = Date()
        if level > loud { lastLoudAt = now }
        guard let turnEnd, finish != nil, !ending, !checking, !latest.isEmpty,
              now.timeIntervalSince(lastLoudAt) > quietNeed, now.timeIntervalSince(lastCheckAt) > 0.2 else { return }
        checking = true
        lastCheckAt = now
        turnQueue.async { [weak self] in
            let answer = turnEnd.probability()
            DispatchQueue.main.async {
                guard let self else { return }
                self.checking = false
                guard self.finish != nil, !self.ending else { return }
                let quietMs = Int(Date().timeIntervalSince(self.lastLoudAt) * 1000)
                self.checks.append(["p": Double(Int(answer.p * 100)) / 100, "ms": answer.ms, "quiet_ms": quietMs])
                // Still quiet and the model says the sentence is over: stop the microphone, give the
                // recognizer a moment to hand over its last words, then answer.
                let open = PetEars.endsOpen(self.latest)
                if open { self.checks[self.checks.count - 1]["open_words"] = true }
                if answer.p > self.turnAt, !open, quietMs > Int(self.quietNeed * 1000) {
                    self.ending = true
                    self.endReason = "model"
                    self.quiet?.cancel()
                    self.engine.stop()
                    self.engine.inputNode.removeTap(onBus: 0)
                    self.request?.endAudio()
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) { [weak self] in
                        if self?.ending == true { self?.finishOrResume() }
                    }
                }
            }
        }
    }

    init() {
        let locale = Locale(identifier: BrainLog.setting("BRAIN_PET_LOCALE") ?? "en-IN")
        recognizer = SFSpeechRecognizer(locale: locale)
        // With the model the fixed wait is only the safety net, so it can be longer (fewer cut-off sentences).
        pause = Double(BrainLog.setting("BRAIN_PET_PAUSE") ?? "") ?? (turnEnd != nil ? 1.8 : 1.1)
        BrainLog.event("pet_ears", [
            "turn_model": turnEnd != nil,
            "locale": locale.identifier, "available": recognizer?.isAvailable ?? false,
            "on_device": recognizer?.supportsOnDeviceRecognition ?? false, "pause_s": pause,
        ])
    }

    /// Asks for the microphone and speech permissions. True if both were given.
    static func permission() async -> Bool {
        let speech = await withCheckedContinuation { c in
            SFSpeechRecognizer.requestAuthorization { c.resume(returning: $0 == .authorized) }
        }
        let mic = await AVAudioApplication.requestRecordPermission()
        return speech && mic
    }

    /// Listens until the person has said something and then been quiet for
    /// `pause` seconds, or the turn-end model says they have finished.
    /// Returns the words ("" if recognition stopped by itself).
    func listen() async -> String {
        guard let recognizer, recognizer.isAvailable else { return "" }
        latest = ""; prefix = ""; resumes = 0
        turnEnd?.reset()
        listenStart = Date(); lastLoudAt = listenStart; checks = []; ending = false; checking = false; endReason = ""
        guard startHearing(recognizer) else { return "" }
        return await withCheckedContinuation { (c: CheckedContinuation<String, Never>) in finish = c }
    }

    /// Words kept from before the microphone was re-opened (see `finishOrResume`).
    private var prefix = ""
    private var resumes = 0

    /// Opens the microphone and a fresh recognition. New words are joined to `prefix`.
    private func startHearing(_ recognizer: SFSpeechRecognizer) -> Bool {
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        request.requiresOnDeviceRecognition = recognizer.supportsOnDeviceRecognition
        self.request = request

        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self, turnEnd] buffer, _ in
            request.append(buffer)
            turnEnd?.feed(buffer)
            guard let samples = buffer.floatChannelData?[0], buffer.frameLength > 0 else { return }
            var sum: Float = 0
            for i in 0..<Int(buffer.frameLength) { sum += samples[i] * samples[i] }
            let rms = sqrt(sum / Float(buffer.frameLength))
            let level = Double(min(1, max(0, (20 * log10(max(rms, 1e-6)) + 55) / 40)))
            DispatchQueue.main.async {
                self?.onLevel(level)
                self?.heardSound(level)
            }
        }
        engine.prepare()
        do { try engine.start() } catch {
            BrainLog.event("error", ["where": "pet_ears", "message": "\(error)"])
            input.removeTap(onBus: 0)
            return false
        }
        task = recognizer.recognitionTask(with: request) { [weak self, weak request] result, error in
            DispatchQueue.main.async {
                guard let self, self.finish != nil, self.request === request else { return }   // an older recognition: ignore
                if let result {
                    let words = result.bestTranscription.formattedString
                    let text = self.prefix.isEmpty ? words : (words.isEmpty ? self.prefix : self.prefix + " " + words)
                    if text != self.latest {
                        self.latest = text
                        self.lastChangeAt = Date()
                        self.onPartial(text)
                        if !self.ending { self.waitForQuiet() }
                    }
                    if result.isFinal {
                        if self.endReason.isEmpty { self.endReason = "recognizer" }
                        self.finishOrResume()
                    }
                } else if error != nil {
                    self.finishOrResume()
                }
            }
        }
        return true
    }

    /// The safety net: `pause` seconds without new words ends the listening.
    private func waitForQuiet() {
        quiet?.cancel()
        let item = DispatchWorkItem { [weak self] in
            self?.endReason = "quiet wait"
            self?.stop()
        }
        quiet = item
        DispatchQueue.main.asyncAfter(deadline: .now() + pause, execute: item)
    }

    /// Called when the recognizer has handed over its last words. If the model ended the turn but the
    /// words end mid-sentence ("the capital of"), the model was wrong: open the microphone again and go on.
    private func finishOrResume() {
        guard finish != nil else { return }
        if endReason == "model", PetEars.endsOpen(latest), resumes < 3, let recognizer {
            resumes += 1
            checks.append(["resumed_after": latest])
            ending = false
            endReason = ""
            prefix = latest
            task?.cancel()
            task = nil
            lastLoudAt = Date()
            if startHearing(recognizer) {
                waitForQuiet()
                return
            }
        }
        stop()
    }

    /// Stops listening now; `listen()` returns what was heard so far.
    func cancel() { if finish != nil { stop() } }

    private func stop() {
        guard finish != nil else { return }
        ending = false
        if !latest.isEmpty {
            BrainLog.event("pet_ears_end", [
                "reason": endReason.isEmpty ? "stopped" : endReason, "heard": latest, "checks": checks,
                "after_sound_ms": Int(Date().timeIntervalSince(lastLoudAt) * 1000),
                "after_words_ms": Int(Date().timeIntervalSince(lastChangeAt) * 1000),
            ])
        }
        quiet?.cancel()
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        request?.endAudio()
        task?.cancel()
        task = nil
        request = nil
        onLevel(0)
        finish?.resume(returning: latest)
        finish = nil
    }
}
