//
// The gate (layer 2 of the brain): a cheap check, many times a second, of whether what the back
// camera sees has changed, so the big scene model is woken only then.
//
// How: the picture's brightness on a 64 x 48 grid, averaged over 8 frames (about half a second), is
// compared cell by cell with a reference that follows the scene slowly. Each cell's difference is
// divided by that cell's own measured noise, so a flickering spot does not wake the brain and a quiet
// spot notices a small thing. A plain difference of two frames could not see a pen (LOG 2026-12-05).
//
// Settings: BRAIN_GATE_AT (score that wakes, default 8), BRAIN_GATE_CHANGE (smallest brightness change
// that counts, share of the picture's mean brightness, default 0.006), BRAIN_GATE_FRAMES (default 8).
//

import AVFoundation
import SwiftUI

final class PetGate {
    static let across = 64, down = 48
    private let cells = PetGate.across * PetGate.down
    private let window = Int(BrainLog.setting("BRAIN_GATE_FRAMES") ?? "") ?? 8
    let wakeAt = Float(BrainLog.setting("BRAIN_GATE_AT") ?? "") ?? 8
    let needChange = Float(BrainLog.setting("BRAIN_GATE_CHANGE") ?? "") ?? 0.006
    private var sum: [Float]
    private var frames = 0
    private var reference: [Float] = []
    private var noise2: [Float]                 // each cell's own noise (variance of its half-second averages)
    private var warm = 0                        // half-seconds seen since the start
    private var settle = 0                      // half-seconds to skip after a wake, while the scene comes to rest
    private var badFormat = false
    private(set) var checks = 0
    private(set) var wakes = 0
    /// Every half-second, on the main thread: the score (largest difference in units of noise), the largest
    /// change, the cell it was in, whether it woke the brain, and how long the sum took.
    var onCheck: (_ score: Float, _ change: Float, _ cell: Int, _ woke: Bool, _ ready: Bool) -> Void = { _, _, _, _, _ in }

    init() {
        sum = [Float](repeating: 0, count: cells)
        noise2 = [Float](repeating: 0, count: cells)
    }

    /// One camera frame (called on the camera's queue).
    func feed(_ pixels: CVPixelBuffer) {
        guard CVPixelBufferIsPlanar(pixels) else {
            if !badFormat { badFormat = true; BrainLog.event("error", ["where": "gate", "message": "picture format has no brightness plane"]) }
            return
        }
        CVPixelBufferLockBaseAddress(pixels, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(pixels, 0) else { return }
        let width = CVPixelBufferGetWidthOfPlane(pixels, 0), height = CVPixelBufferGetHeightOfPlane(pixels, 0)
        let row = CVPixelBufferGetBytesPerRowOfPlane(pixels, 0)
        let bytes = base.assumingMemoryBound(to: UInt8.self)
        let cw = width / PetGate.across, ch = height / PetGate.down
        let step = max(1, cw / 10)                              // at most about 100 points per cell
        var now = [Float](repeating: 0, count: cells)
        var total: Float = 0
        for gy in 0..<PetGate.down {
            for gx in 0..<PetGate.across {
                var s = 0, n = 0
                var y = gy * ch
                while y < (gy + 1) * ch {
                    var x = gx * cw
                    while x < (gx + 1) * cw { s += Int(bytes[y * row + x]); n += 1; x += step }
                    y += step
                }
                let v = Float(s) / Float(max(n, 1))
                now[gy * PetGate.across + gx] = v
                total += v
            }
        }
        let mean = max(total / Float(cells), 1)                 // brightness of the whole picture: takes out exposure changes
        for i in 0..<cells { sum[i] += now[i] / mean }
        frames += 1
        if frames >= window { check() }
    }

    private func check() {
        var m = sum
        for i in 0..<cells { m[i] /= Float(frames); sum[i] = 0 }
        frames = 0
        warm += 1
        if reference.isEmpty || settle > 0 {                    // first look, or just after a wake: take the scene as it is
            reference = m
            settle = max(0, settle - 1)
            return
        }
        var score: Float = 0, change: Float = 0, cell = 0
        let ready = warm > 12                                   // about 6 s to learn each cell's noise
        for i in 0..<cells {
            let d = abs(m[i] - reference[i])
            let z = d / max(noise2[i].squareRoot(), 0.0015)
            if z > score { score = z; cell = i }
            change = max(change, d)
        }
        let woke = ready && score >= wakeAt && change >= needChange
        if woke {
            wakes += 1
            settle = 1                                          // the next half-second becomes the new reference
        } else {
            for i in 0..<cells {
                let d = m[i] - reference[i]
                reference[i] += 0.1 * d                         // follow slow drift (light, exposure)
                noise2[i] += (ready ? 0.03 : 0.2) * (d * d - noise2[i])
            }
        }
        if ready { checks += 1 }
        DispatchQueue.main.async { self.onCheck(score, change, cell, woke, ready) }
    }
}

/// BRAIN_GATE=measure | gated | always: the gate experiment, without the pet. The phone looks at the
/// Mac's screen (tools/test_gate.py shows the scenes).
///   measure  log every half-second's score, never ask the scene model
///   gated    ask the Mac's scene model only when the gate wakes
///   always   ask it again as soon as the last answer is in
@MainActor
final class GateRun: ObservableObject {
    @Published var line = "starting"
    private let mode = BrainLog.setting("BRAIN_GATE") ?? "measure"
    private let eyes = PetEyes()
    private let gate = PetGate()
    private let mac = PetMacBrain()
    private var looks = 0, looking = false, again = false, announced = false
    private let quietLog = BrainLog.setting("BRAIN_GATE_LOG") == "wakes"

    func start() async {
        UIApplication.shared.isIdleTimerDisabled = true
        UIDevice.current.isBatteryMonitoringEnabled = true
        eyes.gate = gate
        gate.onCheck = { [weak self] score, change, cell, woke, ready in
            guard let self else { return }
            if ready && !self.announced {
                self.announced = true
                BrainLog.event("gate_ready", ["mode": self.mode, "wake_at": self.gate.wakeAt, "need_change": self.gate.needChange,
                                              "mac": self.mac != nil, "cameras": self.eyes.cameras])
                if self.mode == "always" { Task { await self.look("always") } }
            }
            if ready && (woke || !self.quietLog) {
                BrainLog.event("gate", ["score": score, "change": change, "cell": cell, "woke": woke])
            }
            if woke && self.mode == "gated" {
                // wait for the scene to come to rest (the half-second after a wake), then look
                Task { try? await Task.sleep(for: .milliseconds(600)); await self.look("wake") }
            }
            self.line = "\(self.mode)  score \(String(format: "%.1f", score))  wakes \(self.gate.wakes)  looks \(self.looks)"
        }
        let ok = await eyes.start()
        BrainLog.event("gate_start", ["mode": mode, "eyes": ok, "cameras": eyes.cameras])
        while true {                                            // a heartbeat with what the run has cost so far
            try? await Task.sleep(for: .seconds(30))
            BrainLog.event("gate_stat", ["checks": gate.checks, "wakes": gate.wakes, "looks": looks,
                                         "battery": UIDevice.current.batteryLevel])
        }
    }

    private func look(_ why: String) async {
        guard let mac else { return }
        if looking { again = true; return }                     // one look at a time; a wake during a look means: look once more
        looking = true
        repeat {
            again = false
            guard let jpeg = eyes.picture("back") else { break }
            let start = Date()
            do {
                let answer = try await mac.reply(
                    to: "What things are on the desk in front of you? Name each one with its colour, in one short sentence.",
                    instructions: "You are the eyes of a small robot. Say only what is in the picture.",
                    remember: false, pictures: [("back", jpeg)], onFeeling: { _ in }, onSentence: { _ in })
                looks += 1
                BrainLog.event("gate_look", ["why": why, "ms": Int(Date().timeIntervalSince(start) * 1000),
                                             "first_ms": answer.firstMs, "bytes": jpeg.count, "say": answer.say])
            } catch {
                BrainLog.event("error", ["where": "gate_look", "message": "\(error)"])
                try? await Task.sleep(for: .seconds(1))
            }
        } while again || mode == "always"
        looking = false
    }
}

struct GateView: View {
    @StateObject private var run = GateRun()
    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            Text(run.line).foregroundStyle(.green).font(.system(.body, design: .monospaced))
        }
        .task { await run.start() }
    }
}
