// Mac check of the turn-end model (models/smart-turn-coreml): for each 16 kHz wav file given,
// prints the probability that the speaker has finished, and the time the model took.
//   swift tools/pet/turn_check.swift models/smart-turn-coreml/smart_turn.mlmodelc a.wav b.wav ...
import AVFoundation
import CoreML

let args = CommandLine.arguments
let config = MLModelConfiguration()
config.computeUnits = .cpuAndNeuralEngine
let model = try MLModel(contentsOf: URL(fileURLWithPath: args[1]), configuration: config)
for path in args.dropFirst(2) {
    let file = try AVAudioFile(forReading: URL(fileURLWithPath: path))
    let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
    try file.read(into: buffer)
    let samples = Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength))).suffix(128000)
    let input = try MLMultiArray(shape: [1, 128000], dataType: .float32)
    let p = input.dataPointer.bindMemory(to: Float.self, capacity: 128000)
    for i in 0..<128000 { p[i] = 0 }
    for (i, s) in samples.enumerated() { p[128000 - samples.count + i] = s }      // newest sound last, zeros in front
    let start = Date()
    let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["audio": input]))
    let ms = Date().timeIntervalSince(start) * 1000
    let prob = out.featureValue(for: "probability")!.multiArrayValue![0].floatValue
    print(String(format: "%.2f  %5.1f ms  %@", prob, ms, (path as NSString).lastPathComponent))
}
