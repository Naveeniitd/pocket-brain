// Has the person finished talking? A small sound model (Smart Turn v3.2, Core ML, 8 M numbers,
// BSD-2; from huggingface.co/aufklarer/Smart-Turn-v3.2-CoreML) listens to the last 8 seconds of
// the microphone and gives the probability that the sentence is over. It judges by the voice
// (pace, melody), not by the words. PetEars asks it whenever the person goes quiet.
//
// Model folder on the phone: Documents/voice/smart-turn-coreml (copied once over the cable).
// BRAIN_PET_TURN=0 switches it off (fixed quiet wait only).

import AVFoundation
import CoreML
import Foundation

final class PetTurnEnd {
    private let model: MLModel
    private let wanted = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!
    private var converter: AVAudioConverter?
    private var ring = [Float](repeating: 0, count: 128_000)      // 8 s at 16 kHz, newest sound last
    private let lock = NSLock()

    init?() {
        guard BrainLog.setting("BRAIN_PET_TURN") != "0",
              let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return nil }
        let url = docs.appendingPathComponent("voice/smart-turn-coreml/smart_turn.mlmodelc")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        let start = Date()
        guard let model = try? MLModel(contentsOf: url, configuration: config) else { return nil }
        self.model = model
        _ = probability()                                           // first use is slow: do it now
        BrainLog.event("pet_turn_model", ["load_ms": Int(Date().timeIntervalSince(start) * 1000)])
    }

    /// Forget the sound heard so far (call when listening starts).
    func reset() {
        lock.lock(); defer { lock.unlock() }
        for i in ring.indices { ring[i] = 0 }
    }

    /// Give it every microphone buffer (any sample rate). Runs on the sound thread.
    func feed(_ buffer: AVAudioPCMBuffer) {
        if converter == nil || converter?.inputFormat != buffer.format {
            converter = AVAudioConverter(from: buffer.format, to: wanted)
        }
        guard let converter else { return }
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * 16000 / buffer.format.sampleRate) + 32
        guard let out = AVAudioPCMBuffer(pcmFormat: wanted, frameCapacity: capacity) else { return }
        var given = false
        var error: NSError?
        converter.convert(to: out, error: &error) { _, status in
            if given { status.pointee = .noDataNow; return nil }
            given = true
            status.pointee = .haveData
            return buffer
        }
        let n = Int(out.frameLength)
        guard error == nil, n > 0, n < ring.count, let samples = out.floatChannelData?[0] else { return }
        lock.lock(); defer { lock.unlock() }
        ring.removeFirst(n)
        ring.append(contentsOf: UnsafeBufferPointer(start: samples, count: n))
    }

    /// Probability (0...1) that the person has finished, and how long the model took.
    func probability() -> (p: Float, ms: Int) {
        guard let input = try? MLMultiArray(shape: [1, 128_000], dataType: .float32) else { return (0, 0) }
        lock.lock()
        ring.withUnsafeBufferPointer { input.dataPointer.copyMemory(from: $0.baseAddress!, byteCount: 128_000 * 4) }
        lock.unlock()
        let start = Date()
        guard let out = try? model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["audio": input])),
              let p = out.featureValue(for: "probability")?.multiArrayValue?[0].floatValue else { return (0, 0) }
        return (p, Int(Date().timeIntervalSince(start) * 1000))
    }
}
