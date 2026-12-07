// The pet's better voice: the Kokoro-82M speech model (Core ML, on the phone),
// played a little higher so it sounds like a small robot child.
//
// Model folder on the phone: Documents/voice/kokoro-coreml (copied once over the
// cable). Kokoro code: app/RobotBrain/Kokoro/ (from soniqo/speech-swift,
// Apache-2.0, download code removed).
//
// Sound path: speech samples -> player -> pitch shifter -> loudspeaker.
// Long replies are made sentence by sentence, so the first sentence starts
// playing while the next one is still being made.

import AVFoundation
import CoreML
import Foundation
import UIKit

final class KokoroVoice {
    private var model: KokoroTTSModel?
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let shifter = AVAudioUnitTimePitch()
    private let format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
    private let voice = BrainLog.setting("BRAIN_PET_KOKORO_VOICE") ?? "af_heart"
    /// Voice for Hindi pieces. Default = the same voice (one speaker); "hf_alpha" is Kokoro's Hindi woman.
    private lazy var hindiVoice = BrainLog.setting("BRAIN_PET_HINDI_VOICE") ?? voice
    private let speed = Float(BrainLog.setting("BRAIN_PET_SPEED") ?? "") ?? 1.0
    /// Called (main thread) whenever sound is coming out, to move the mouth.
    var onLoud: () -> Void = {}
    private(set) var firstSoundMs = 0, makeMs = 0, soundMs = 0

    /// Where the model lives on the phone, or nil if it was never copied there.
    static var folder: URL? {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return nil }
        let dir = docs.appendingPathComponent("voice/kokoro-coreml")
        return FileManager.default.fileExists(atPath: dir.appendingPathComponent("kokoro_5s.mlmodelc").path) ? dir : nil
    }

    /// Battery level 0...1 (-1 if unknown). Low battery or Low Power Mode slows the voice model.
    static func battery() -> Float {
        UIDevice.current.isBatteryMonitoringEnabled = true
        return UIDevice.current.batteryLevel
    }

    /// Loads the model and starts the sound path. False if anything is missing.
    func load() async -> Bool {
        guard let folder = KokoroVoice.folder else { return false }
        let start = Date()
        do {
            // Where the model runs. "all" (with the graphics chip) crashed inside iOS 27.2 on
            // 2026-12-06 while compiling the model, so the default avoids the graphics chip.
            let units: MLComputeUnits
            switch BrainLog.setting("BRAIN_PET_KOKORO_UNITS") ?? "ane" {
            case "all": units = .all
            case "gpu": units = .cpuAndGPU
            case "cpu": units = .cpuOnly
            default: units = .cpuAndNeuralEngine
            }
            model = try await KokoroTTSModel.fromFolder(folder, computeUnits: units)
            // 100 cents = one semitone. 350 is about the x1.22 pitch chosen from the samples.
            shifter.pitch = Float(BrainLog.setting("BRAIN_PET_CENTS") ?? "") ?? 350
            engine.attach(player)
            engine.attach(shifter)
            engine.connect(player, to: shifter, format: format)
            engine.connect(shifter, to: engine.mainMixerNode, format: format)
            engine.mainMixerNode.installTap(onBus: 0, bufferSize: 512, format: nil) { [weak self] buffer, _ in
                guard let samples = buffer.floatChannelData?[0], buffer.frameLength > 0 else { return }
                var sum: Float = 0
                for i in 0..<Int(buffer.frameLength) { sum += samples[i] * samples[i] }
                if sqrt(sum / Float(buffer.frameLength)) > 0.02 {
                    DispatchQueue.main.async { self?.onLoud() }
                }
            }
            try engine.start()
            BrainLog.event("pet_voice_kokoro", [
                "voice": voice, "cents": shifter.pitch, "speed": speed,
                "low_power": ProcessInfo.processInfo.isLowPowerModeEnabled, "battery": Self.battery(),
                "load_ms": Int(Date().timeIntervalSince(start) * 1000),
            ])
            return true
        } catch {
            BrainLog.event("error", ["where": "kokoro_load", "message": "\(error)"])
            model = nil
            return false
        }
    }

    /// Speaks and returns when the sound has finished playing.
    func speak(_ text: String) async {
        begin()
        add(text)
        await finish()
    }

    // Speaking piece by piece: begin(), add(sentence) as often as needed, then await finish().
    // Each piece is made in turn on one background queue and played as soon as it exists, so the
    // first sentence is heard while later ones are still being written by the brain.
    private let work = DispatchQueue(label: "kokoro.speak", qos: .userInitiated)
    private var began = Date()
    /// The moment the first sound of this speech was handed to the loudspeaker.
    private(set) var firstSoundAt: Date?

    func begin() {
        began = Date()
        firstSoundMs = 0; makeMs = 0; soundMs = 0; firstSoundAt = nil; usedReady = false
        if !engine.isRunning { try? engine.start() }
        player.play()
    }

    /// Sound made ahead of time for a sentence the pet will probably say (only touched on `work`).
    private var readyText = ""
    private var ready: [AVAudioPCMBuffer] = []
    private(set) var usedReady = false

    /// Makes the sound for `text` now and holds it. `add(text)` with the same words then plays at once.
    /// Used while the person may still be talking: if they go on, the sound is simply thrown away.
    func makeAhead(_ text: String) {
        guard let model else { return }
        work.async { [self] in
            guard text != readyText else { return }
            readyText = text
            ready = []
            let start = Date()
            BrainLog.event("pet_sound_ahead", ["text": text, "step": "start"])
            try? model.synthesizeChunks(text: text, voice: voice, language: "en", speed: speed) { samples, _ in
                if !samples.isEmpty, let buffer = self.buffer(samples) { self.ready.append(buffer) }
            }
            BrainLog.event("pet_sound_ahead", ["text": text, "step": "made", "pieces": ready.count,
                                               "ms": Int(Date().timeIntervalSince(start) * 1000)])
        }
    }

    func add(_ text: String) {
        guard let model else { return }
        work.async { [self] in
            if text == readyText, !ready.isEmpty {
                usedReady = true
                firstSoundAt = Date()
                firstSoundMs = Int(Date().timeIntervalSince(began) * 1000)
                for buffer in ready {
                    soundMs += Int(buffer.frameLength) * 1000 / 24000
                    player.scheduleBuffer(buffer)
                }
                readyText = ""; ready = []
                makeMs = Int(Date().timeIntervalSince(began) * 1000)
                return
            }
            do {
                // English and Hindi pieces go to their own sound rules; numbers are already words.
                for piece in PetSpeechText.pieces(text) {
                    let who = piece.language == "hi" ? self.hindiVoice : self.voice
                    try model.synthesizeChunks(text: piece.text, voice: who, language: piece.language, speed: speed) { samples, _ in
                        guard !samples.isEmpty, let buffer = self.buffer(samples) else { return }
                        if self.firstSoundAt == nil {
                            self.firstSoundAt = Date()
                            self.firstSoundMs = Int(Date().timeIntervalSince(self.began) * 1000)
                        }
                        self.soundMs += samples.count * 1000 / 24000
                        self.player.scheduleBuffer(buffer)
                    }
                }
            } catch {
                BrainLog.event("error", ["where": "kokoro_speak", "message": "\(error)"])
            }
            self.makeMs = Int(Date().timeIntervalSince(self.began) * 1000)
        }
    }

    func finish() async {
        guard model != nil else { return }
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            work.async { [self] in
                // A short silence at the end; when it has been played, the speech is over.
                let tail = self.buffer([Float](repeating: 0, count: 2400))!
                self.player.scheduleBuffer(tail, completionCallbackType: .dataPlayedBack) { _ in done.resume() }
            }
        }
    }

    private func buffer(_ samples: [Float]) -> AVAudioPCMBuffer? {
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)) else { return nil }
        buffer.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
        return buffer
    }
}
