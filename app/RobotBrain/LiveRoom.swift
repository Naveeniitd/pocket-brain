// Live room (BRAIN_LIVE=<seconds>, 0 = until the app is closed): the phone finds its place in a room scanned before and
// streams it to the Mac, where the simulator's copy of the room shows it live (sim/live_room.py; start with tools/live/run_live.sh).
//   - ARKit world tracking starts from the map the scan saved (Documents/live/room.arworldmap, BRAIN_LIVE_MAP=<file in
//     Documents> or "none"). Once ARKit recognises the room it switches from "relocalizing" to "normal"; from then on its
//     positions are in the scan's own frame, the frame the room copy was built in.
//   - About 10 times a second it posts to the Mac (BRAIN_LIVE_MAC=http://<mac>:8766, BRAIN_LIVE_TOKEN): its pose, the tracking
//     state, what it heard, and once a second up to 64 LiDAR points in room coordinates (the Mac measures how far they lie
//     from the scanned room: the check that the phone really is where it thinks it is).
//   - Ears: one microphone tap feeds Apple's built-in sound classifier (SoundAnalysis, 1 s windows, half overlapping) and
//     on-device speech recognition; a sentence ends after BRAIN_LIVE_PAUSE (0.9 s) without new words.
//   - The Mac's answer can carry sentences to say; the phone says them with the pet's voice (Apple voice).
//   - BRAIN_LIVE_EARS=foa (E26): the ears are the 4-channel spatial microphones instead (LiveFoa.swift): FOA audio streams to
//     the Mac with each post for the direction of the voice; a mono mix feeds speech and the classifier. Sentences carry the
//     times of their first and last words, sounds the time of their window, so the Mac knows which audio to look at.
//     Twice a second the back camera looks for a person (Vision human rectangles) and LiDAR gives their room position.
//     BRAIN_LIVE_FOA_AUTO=1 lets the capture session set up the audio session itself (default: the app's playAndRecord).
// Events: live_start, live_foa, live_foa_format, live_tracking (every change, ms since start), live_relocalized, live_heard, live_sound, live_say,
// live_tick (once every 5 s), live_summary.
import ARKit
import AVFoundation
import RealityKit
import QuartzCore
import SoundAnalysis
import Speech
import SwiftUI
import Vision

final class LiveRoom: NSObject, ARSessionDelegate, SNResultsObserving {
    static let shared = LiveRoom()
    private let arQueue = DispatchQueue(label: "live.ar")
    private let soundQueue = DispatchQueue(label: "live.sound")
    private let lock = NSLock()
    private let began = Date()
    private let hostBegan = CACurrentMediaTime()                 // the same moment on the audio clock
    private let earsMode = BrainLog.setting("BRAIN_LIVE_EARS") ?? "mic"
    private lazy var seePeople = earsMode == "foa" || BrainLog.setting("BRAIN_LIVE_PERSON") == "1"
    private var foa: LiveFoa?
    private var foaChunks: [[String: Any]] = []                  // (lock) FOA audio waiting for the next post
    private var foaQueued = 0, foaDropped = 0
    private var monoFrames: AVAudioFramePosition = 0             // audio thread only
    private var monoStartMs = 0.0
    private var lastPersonAt = 0.0, people = 0

    // shared state (lock)
    private var pose: simd_float4x4?
    private var tracking = "starting"
    private var sawRelocalizing = false, relocalized = false
    private var events: [[String: Any]] = []
    private var depth: [Float] = []
    private var frames = 0

    // ARKit queue only
    private var lastState = "", lastDepthAt = 0.0
    private var stateMs: [String: Int] = [:]

    private var mapName = "", mapLoaded = false, mapBytes = 0
    private var mac: URL?
    private var token = ""
    private var seconds = 0.0
    private var stopped = false

    // link (sender task only)
    private var seq = 0, sent = 0, failed = 0
    private var rtts: [Double] = []
    private var lastRtt: Double?

    // ears
    private let engine = AVAudioEngine()
    private var analyzer: SNAudioStreamAnalyzer?
    private var recognizer: SFSpeechRecognizer?
    private var request: SFSpeechAudioBufferRecognitionRequest?     // swapped on main, read on the audio thread (lock)
    private var task: SFSpeechRecognitionTask?
    private var words = "", wordsAt = Date()
    private var wordsFirstAt: Date?
    private var utterance = 0
    private var utteranceEnd: [Int: Date] = [:]
    private var speakingUntil = Date.distantPast
    private var lastSound: [String: Date] = [:]
    private var heardCount = 0, soundCount = 0, sayCount = 0
    private var replyMs: [Int] = []
    private let pause = Double(BrainLog.setting("BRAIN_LIVE_PAUSE") ?? "") ?? 0.9
    private let soundAt = Float(BrainLog.setting("BRAIN_LIVE_SOUND_AT") ?? "") ?? 0.7
    private lazy var voice = PetVoice()

    private static let statusLock = NSLock()
    private static var lines = ["Starting"]
    static func status() -> [String] { statusLock.lock(); defer { statusLock.unlock() }; return lines }
    private static func set(_ i: Int, _ text: String) {
        statusLock.lock()
        while lines.count <= i { lines.append("") }
        lines[i] = text
        statusLock.unlock()
    }

    func start(on session: ARSession, seconds: Double) {
        self.seconds = seconds
        mac = BrainLog.setting("BRAIN_LIVE_MAC").flatMap(URL.init(string:))
        token = BrainLog.setting("BRAIN_LIVE_TOKEN") ?? ""
        mapName = BrainLog.setting("BRAIN_LIVE_MAP") ?? "live/room.arworldmap"
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        if mapName != "none", let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            let url = docs.appendingPathComponent(mapName)
            do {
                let data = try Data(contentsOf: url)
                mapBytes = data.count
                if let map = try NSKeyedUnarchiver.unarchivedObject(ofClass: ARWorldMap.self, from: data) {
                    config.initialWorldMap = map
                    mapLoaded = true
                    BrainLog.event("live_map", ["file": mapName, "bytes": data.count, "anchors": map.anchors.count,
                                                "points": map.rawFeaturePoints.points.count,
                                                "extent_m": [map.extent.x, map.extent.y, map.extent.z].map { Double(Int($0 * 100)) / 100 }])
                }
            } catch {
                BrainLog.event("error", ["where": "live_map", "file": mapName, "message": "\(error)"])
            }
        }
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) { config.frameSemantics = [.sceneDepth] }
        session.delegate = self
        session.delegateQueue = arQueue
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        BrainLog.event("live_start", ["seconds": seconds, "map": mapName, "map_loaded": mapLoaded, "map_bytes": mapBytes,
                                      "mac": mac?.absoluteString ?? "", "lidar": config.frameSemantics.contains(.sceneDepth),
                                      "pause_s": pause, "sound_at": soundAt])
        LiveRoom.set(0, mapLoaded ? "Finding my place in the room..." : "No room map: tracking from here")
        Task { await startEars() }
        Task.detached { [weak self] in await self?.sendLoop() }
        if seconds > 0 {
            DispatchQueue.main.asyncAfter(deadline: .now() + seconds) { [weak self] in self?.finish() }
        }
    }

    // MARK: ARKit

    private func describe(_ s: ARCamera.TrackingState) -> String {
        switch s {
        case .normal: return "normal"
        case .notAvailable: return "not_available"
        case .limited(.initializing): return "limited:initializing"
        case .limited(.relocalizing): return "limited:relocalizing"
        case .limited(.excessiveMotion): return "limited:excessive_motion"
        case .limited(.insufficientFeatures): return "limited:insufficient_features"
        case .limited: return "limited:other"
        }
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let state = describe(frame.camera.trackingState)
        let ms = Int(Date().timeIntervalSince(began) * 1000)
        if state != lastState {
            if state == "limited:relocalizing" { lock.lock(); sawRelocalizing = true; lock.unlock() }
            var row: [String: Any] = ["state": state, "from": lastState, "ms": ms]
            if state == "normal", mapLoaded {
                lock.lock(); let was = sawRelocalizing; if was { relocalized = true }; lock.unlock()
                row["relocalized"] = was
                if was, stateMs["relocalized"] == nil {
                    stateMs["relocalized"] = ms
                    BrainLog.event("live_relocalized", ["ms": ms])
                    LiveRoom.set(0, "Found my place in the room")
                }
            }
            BrainLog.event("live_tracking", row)
            lastState = state
            if !(state == "normal" && mapLoaded && stateMs["relocalized"] != nil) {
                LiveRoom.set(0, state == "normal" ? (mapLoaded ? "Tracking (room not recognised yet)" : "Tracking")
                                : state == "limited:relocalizing" ? "Finding my place: walk slowly, look around" : state)
            }
        }
        var pts: [Float] = []
        let t = frame.timestamp
        if state == "normal", t - lastDepthAt > 1.0, let d = frame.sceneDepth {
            lastDepthAt = t
            pts = sample(d, frame.camera)
        }
        if seePeople, state == "normal", t - lastPersonAt > 0.5, let d = frame.sceneDepth {
            lastPersonAt = t
            if let seen = person(frame, d) {
                people += 1
                push(seen)
                LiveRoom.set(6, String(format: "I see you, %.1f m away", seen["depth_m"] as? Double ?? 0))
            }
        }
        lock.lock()
        pose = frame.camera.transform
        tracking = state
        frames += 1
        if !pts.isEmpty { depth = pts }
        lock.unlock()
    }

    /// Up to 64 LiDAR points the sensor is sure of, in room coordinates (x y z, metres), spread over the picture.
    private func sample(_ d: ARDepthData, _ camera: ARCamera) -> [Float] {
        let map = d.depthMap
        guard let conf = d.confidenceMap else { return [] }
        CVPixelBufferLockBaseAddress(map, .readOnly); CVPixelBufferLockBaseAddress(conf, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly); CVPixelBufferUnlockBaseAddress(conf, .readOnly) }
        let w = CVPixelBufferGetWidth(map), h = CVPixelBufferGetHeight(map)
        guard let db = CVPixelBufferGetBaseAddress(map), let cb = CVPixelBufferGetBaseAddress(conf) else { return [] }
        let dRow = CVPixelBufferGetBytesPerRow(map), cRow = CVPixelBufferGetBytesPerRow(conf)
        let K = camera.intrinsics
        let sx = Float(w) / Float(camera.imageResolution.width), sy = Float(h) / Float(camera.imageResolution.height)
        let fx = K[0][0] * sx, fy = K[1][1] * sy, cx = K[2][0] * sx, cy = K[2][1] * sy
        let T = camera.transform
        var out: [Float] = []
        for v in stride(from: 12, to: h, by: max(1, h / 8)) {
            for u in stride(from: 16, to: w, by: max(1, w / 8)) {
                let c = cb.advanced(by: v * cRow + u).assumingMemoryBound(to: UInt8.self).pointee
                let z = db.advanced(by: v * dRow + u * 4).assumingMemoryBound(to: Float32.self).pointee
                guard c >= UInt8(ARConfidenceLevel.high.rawValue), z > 0.2, z < 4 else { continue }
                let p = T * SIMD4<Float>((Float(u) - cx) / fx * z, -(Float(v) - cy) / fy * z, -z, 1)
                out += [p.x, p.y, p.z].map { ($0 * 1000).rounded() / 1000 }
            }
        }
        return out
    }

    /// The most confident person the back camera sees, placed in the room by LiDAR: the depth of the torso (30th percentile of
    /// the sure depths in the middle of the box, so the wall behind does not count) at the torso's centre.
    private func person(_ frame: ARFrame, _ d: ARDepthData) -> [String: Any]? {
        let T = frame.camera.transform
        let R = simd_float3x3(simd_make_float3(T.columns.0), simd_make_float3(T.columns.1), simd_make_float3(T.columns.2))
        let up = R.transpose * SIMD3<Float>(0, 1, 0)               // world up in camera axes: which way the picture stands
        let o: CGImagePropertyOrientation = abs(up.x) > abs(up.y) ? (up.x < 0 ? .right : .left) : (up.y > 0 ? .up : .down)
        let request = VNDetectHumanRectanglesRequest()
        request.upperBodyOnly = false
        try? VNImageRequestHandler(cvPixelBuffer: frame.capturedImage, orientation: o).perform([request])
        guard let best = request.results?.max(by: { $0.confidence < $1.confidence }), best.confidence >= 0.5 else { return nil }
        let bb = best.boundingBox                                   // upright picture, 0...1, origin bottom left
        // upright point (x right, y down) -> the camera's own picture (x right, y down), as stored
        func sensor(_ x: Double, _ y: Double) -> (Double, Double) {
            switch o {
            case .right: return (y, 1 - x)
            case .left: return (1 - y, x)
            case .down: return (1 - x, 1 - y)
            default: return (x, y)
            }
        }
        let top = 1 - Double(bb.maxY), h = Double(bb.height), x0 = Double(bb.minX), w = Double(bb.width)
        let a = sensor(x0 + 0.3 * w, top + 0.25 * h), b = sensor(x0 + 0.7 * w, top + 0.6 * h)
        let c = sensor(x0 + 0.5 * w, top + 0.4 * h)
        let map = d.depthMap
        guard let conf = d.confidenceMap else { return nil }
        CVPixelBufferLockBaseAddress(map, .readOnly); CVPixelBufferLockBaseAddress(conf, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly); CVPixelBufferUnlockBaseAddress(conf, .readOnly) }
        let W = CVPixelBufferGetWidth(map), H = CVPixelBufferGetHeight(map)
        guard let db = CVPixelBufferGetBaseAddress(map), let cb = CVPixelBufferGetBaseAddress(conf) else { return nil }
        let dRow = CVPixelBufferGetBytesPerRow(map), cRow = CVPixelBufferGetBytesPerRow(conf)
        let u0 = max(0, Int(min(a.0, b.0) * Double(W))), u1 = min(W - 1, Int(max(a.0, b.0) * Double(W)))
        let v0 = max(0, Int(min(a.1, b.1) * Double(H))), v1 = min(H - 1, Int(max(a.1, b.1) * Double(H)))
        guard u1 > u0, v1 > v0 else { return nil }
        var zs: [Float] = []
        for v in v0...v1 {
            for u in u0...u1 {
                let k = cb.advanced(by: v * cRow + u).assumingMemoryBound(to: UInt8.self).pointee
                let z = db.advanced(by: v * dRow + u * 4).assumingMemoryBound(to: Float32.self).pointee
                if k >= UInt8(ARConfidenceLevel.medium.rawValue), z > 0.3, z < 6 { zs.append(z) }
            }
        }
        guard zs.count >= 10 else { return nil }
        zs.sort()
        let z = zs[zs.count * 3 / 10]
        let K = frame.camera.intrinsics
        let sx = Float(W) / Float(frame.camera.imageResolution.width), sy = Float(H) / Float(frame.camera.imageResolution.height)
        let u = Float(c.0) * Float(W), v = Float(c.1) * Float(H)
        let p = T * SIMD4<Float>((u - K[2][0] * sx) / (K[0][0] * sx) * z, -(v - K[2][1] * sy) / (K[1][1] * sy) * z, -z, 1)
        let r3 = { (x: Double) in (x * 1000).rounded() / 1000 }
        return ["kind": "person", "p": [p.x, p.y, p.z].map { r3(Double($0)) }, "conf": r3(Double(best.confidence)),
                "depth_m": r3(Double(z)), "orientation": Int(o.rawValue), "box": [x0, top, w, h].map(r3),
                "t_ms": Int(Date().timeIntervalSince(began) * 1000)]
    }

    func sessionShouldAttemptRelocalization(_ session: ARSession) -> Bool { true }

    func session(_ session: ARSession, didFailWithError error: Error) {
        BrainLog.event("error", ["where": "live_ar", "message": "\(error)"])
    }

    // MARK: link to the Mac

    private var eventNumber = 0
    /// Queue an event for the Mac; each gets a number so that a resend after a failed post is taken once only.
    private func push(_ e: [String: Any]) {
        lock.lock(); eventNumber += 1; var e = e; e["n"] = eventNumber; events.append(e); lock.unlock()
    }

    private func sendLoop() async {
        guard let mac else {
            BrainLog.event("error", ["where": "live_link", "message": "no BRAIN_LIVE_MAC"])
            LiveRoom.set(3, "No Mac address given")
            return
        }
        let url = mac.appendingPathComponent("live")
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 2
        let http = URLSession(configuration: config)
        var lastTick = Date()
        while !stopped {
            let start = Date()
            lock.lock()
            let p = pose, state = tracking, reloc = relocalized
            let ev = events, pts = depth, audio = foaChunks
            events = []; depth = []; foaChunks = []
            lock.unlock()
            var body: [String: Any] = ["seq": seq, "tracking": state, "relocalized": reloc, "events": ev]
            if !audio.isEmpty { body["foa"] = audio }
            if let p { body["pose"] = [p.columns.0, p.columns.1, p.columns.2, p.columns.3].flatMap { [$0.x, $0.y, $0.z, $0.w] } }
            if !pts.isEmpty { body["depth"] = pts }
            if let lastRtt { body["rtt_ms"] = lastRtt }
            if seq == 0 { body["info"] = ["map": mapName, "map_loaded": mapLoaded, "map_bytes": mapBytes, "phone": "iPhone"] }
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue(token, forHTTPHeaderField: "X-Pet-Token")
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try? JSONSerialization.data(withJSONObject: body)
            do {
                let (data, response) = try await http.data(for: req)
                let ms = Date().timeIntervalSince(start) * 1000
                lastRtt = (ms * 10).rounded() / 10
                rtts.append(ms)
                sent += 1
                if (response as? HTTPURLResponse)?.statusCode == 200,
                   let back = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let says = back["say"] as? [[String: Any]] {
                    // queued, not awaited: posting must go on while the phone speaks (E25 run 2: a 2-3 s answer stopped the
                    // posts, the Mac took the link as lost and stopped following)
                    for s in says { if let text = s["text"] as? String { await enqueue(text, to: s["to"] as? Int) } }
                }
                LiveRoom.set(3, String(format: "Mac link %.0f ms", ms))
            } catch {
                failed += 1
                lock.lock()
                if !ev.isEmpty { events = ev + events }                // keep what was heard for the next try
                if !audio.isEmpty { foaChunks = audio + foaChunks; trimFoa() }
                lock.unlock()
                LiveRoom.set(3, "Mac not reachable (\(failed))")
            }
            seq += 1
            if Date().timeIntervalSince(lastTick) > 5 {
                lastTick = Date()
                tick()
            }
            let left = 0.1 - Date().timeIntervalSince(start)
            if left > 0 { try? await Task.sleep(for: .seconds(left)) }
        }
    }

    /// Keep at most ~5 s of FOA audio waiting (the Mac unreachable): drop the oldest. Call with the lock held.
    private func trimFoa() {
        while foaChunks.count > 250 { foaChunks.removeFirst(); foaDropped += 1 }
    }

    private func queueFoa(_ data: Data, _ t0: Double, _ rate: Int) {
        lock.lock()
        foaChunks.append(["t0_ms": (t0 * 10).rounded() / 10, "rate": rate, "pcm": data.base64EncodedString()])
        foaQueued += 1
        trimFoa()
        lock.unlock()
    }

    /// Mono audio from the FOA capture: to speech recognition and the sound classifier (audio thread).
    private func hearMono(_ buffer: AVAudioPCMBuffer, _ startMs: Double) {
        lock.lock(); let r = request; lock.unlock()
        r?.append(buffer)
        if analyzer == nil {
            let a = SNAudioStreamAnalyzer(format: buffer.format)
            do {
                let classify = try SNClassifySoundRequest(classifierIdentifier: .version1)
                classify.windowDuration = CMTime(seconds: 1.0, preferredTimescale: 48_000)
                classify.overlapFactor = 0.5
                try a.add(classify, withObserver: self)
            } catch {
                BrainLog.event("error", ["where": "live_sound", "message": "\(error)"])
            }
            analyzer = a
            monoStartMs = startMs
        }
        guard let analyzer else { return }
        let at = monoFrames
        monoFrames += AVAudioFramePosition(buffer.frameLength)
        soundQueue.async { analyzer.analyze(buffer, atAudioFramePosition: at) }
    }

    private func tick() {
        lock.lock(); let f = frames, state = tracking, reloc = relocalized; lock.unlock()
        let recent = rtts.suffix(50).sorted()
        BrainLog.event("live_tick", ["s": Int(Date().timeIntervalSince(began)), "frames": f, "tracking": state, "relocalized": reloc,
                                     "sent": sent, "failed": failed,
                                     "rtt_ms_median": recent.isEmpty ? -1 : Int(recent[recent.count / 2]),
                                     "heard": heardCount, "sounds": soundCount, "said": sayCount,
                                     "foa_buffers": foa?.foaBuffers ?? 0, "foa_gaps": foa?.gaps ?? 0, "foa_dropped": foaDropped,
                                     "people_seen": people])
    }

    private var sayQueue: [(String, Int?)] = []      // main actor only
    private var talking = false

    @MainActor
    private func enqueue(_ text: String, to: Int?) {
        sayQueue.append((text, to))
        guard !talking else { return }
        talking = true
        Task { @MainActor in
            while !sayQueue.isEmpty {
                let (t, id) = sayQueue.removeFirst()
                await speak(t, to: id)
            }
            talking = false
        }
    }

    @MainActor
    private func speak(_ text: String, to: Int?) async {
        sayCount += 1
        var row: [String: Any] = ["text": text]
        if let to, let end = utteranceEnd[to] {
            let ms = Int(Date().timeIntervalSince(end) * 1000)
            row["to"] = to
            row["after_words_ms"] = ms                     // last word heard -> answer arrived on the phone
            replyMs.append(ms)
        }
        LiveRoom.set(2, "Robot: \(text)")
        speakingUntil = .distantFuture
        BrainLog.event("live_say", row)
        let t0 = Int(Date().timeIntervalSince(began) * 1000)
        await voice.speak(text)
        push(["kind": "spoke", "t0_ms": t0, "t1_ms": Int(Date().timeIntervalSince(began) * 1000)])   // the Mac skips this audio
        speakingUntil = Date().addingTimeInterval(0.6)
        restartRecognition()                                // drop whatever it heard of its own voice
    }

    // MARK: ears

    @MainActor
    private func startEars() async {
        guard await PetEars.permission() else {
            BrainLog.event("error", ["where": "live_ears", "message": "microphone or speech permission refused"])
            return
        }
        // Started at launch the session can be refused ("insufficient priority") until the app is in the foreground: try again.
        let s = AVAudioSession.sharedInstance()
        var tries = 0
        while true {
            tries += 1
            do {
                try s.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker])
                try s.setActive(true)
                break
            } catch {
                if tries >= 20 {
                    BrainLog.event("error", ["where": "live_ears", "tries": tries, "message": "\(error)"])
                    return
                }
                try? await Task.sleep(for: .milliseconds(500))
            }
        }
        recognizer = SFSpeechRecognizer(locale: Locale(identifier: BrainLog.setting("BRAIN_PET_LOCALE") ?? "en-IN"))
        if earsMode == "foa" {
            if await startFoa(tries: tries) { return }
            LiveRoom.set(5, "Spatial ears failed: plain microphone")
        }
        do {
            let input = engine.inputNode
            let format = input.outputFormat(forBus: 0)
            let analyzer = SNAudioStreamAnalyzer(format: format)
            let classify = try SNClassifySoundRequest(classifierIdentifier: .version1)
            classify.windowDuration = CMTime(seconds: 1.0, preferredTimescale: 48_000)
            classify.overlapFactor = 0.5
            try analyzer.add(classify, withObserver: self)
            self.analyzer = analyzer
            input.installTap(onBus: 0, bufferSize: 4096, format: format) { [weak self] buffer, when in
                guard let self else { return }
                self.lock.lock(); let r = self.request; self.lock.unlock()
                r?.append(buffer)
                self.soundQueue.async { analyzer.analyze(buffer, atAudioFramePosition: when.sampleTime) }
            }
            engine.prepare()
            try engine.start()
            monoStartMs = Date().timeIntervalSince(began) * 1000
            BrainLog.event("live_ears", ["tries": tries, "rate": format.sampleRate, "channels": format.channelCount,
                                         "classes": classify.knownClassifications.count, "window_s": classify.windowDuration.seconds,
                                         "on_device_speech": recognizer?.supportsOnDeviceRecognition ?? false])
            restartRecognition()
            Timer.scheduledTimer(withTimeInterval: 0.15, repeats: true) { [weak self] _ in self?.checkSentence() }
        } catch {
            BrainLog.event("error", ["where": "live_ears", "message": "\(error)"])
        }
    }

    @MainActor
    private func startFoa(tries: Int) async -> Bool {
        let f = LiveFoa(hostBegan: hostBegan)
        f.onFoa = { [weak self] data, t0, rate in self?.queueFoa(data, t0, rate) }
        f.onMono = { [weak self] buffer, startMs in self?.hearMono(buffer, startMs) }
        f.firstBuffers = { row in BrainLog.event("live_foa_format", row) }
        let auto = BrainLog.setting("BRAIN_LIVE_FOA_AUTO") == "1"
        let ok = await withCheckedContinuation { (done: CheckedContinuation<Bool, Never>) in
            DispatchQueue.global(qos: .userInitiated).async { done.resume(returning: f.start(autoSession: auto)) }   // blocks
        }
        var row = f.report
        row["ok"] = ok
        row["auto_session"] = auto
        row["tries"] = tries
        row["on_device_speech"] = recognizer?.supportsOnDeviceRecognition ?? false
        BrainLog.event("live_foa", row)
        guard ok else { return false }
        foa = f
        LiveRoom.set(5, "Ears: 4-channel spatial microphones")
        restartRecognition()
        Timer.scheduledTimer(withTimeInterval: 0.15, repeats: true) { [weak self] _ in self?.checkSentence() }
        return true
    }

    @MainActor
    private func restartRecognition() {
        task?.cancel()
        lock.lock(); request?.endAudio(); lock.unlock()
        words = ""
        wordsFirstAt = nil
        guard let recognizer, recognizer.isAvailable else { return }
        let r = SFSpeechAudioBufferRecognitionRequest()
        r.shouldReportPartialResults = true
        r.requiresOnDeviceRecognition = recognizer.supportsOnDeviceRecognition
        lock.lock(); request = r; lock.unlock()
        task = recognizer.recognitionTask(with: r) { [weak self, weak r] result, error in
            DispatchQueue.main.async {
                guard let self else { return }
                self.lock.lock(); let current = self.request === r; self.lock.unlock()
                guard current else { return }
                if let result {
                    let text = result.bestTranscription.formattedString
                    if text != self.words, !text.isEmpty {
                        if self.words.isEmpty { self.wordsFirstAt = Date() }
                        self.words = text
                        self.wordsAt = Date()
                        LiveRoom.set(1, "Hearing: \(text)")
                    }
                    if result.isFinal { self.endSentence() }
                } else if error != nil {
                    self.restartRecognition()
                }
            }
        }
    }

    @MainActor
    private func checkSentence() {
        if !words.isEmpty, Date().timeIntervalSince(wordsAt) > pause { endSentence() }
    }

    @MainActor
    private func endSentence() {
        let text = words
        let end = wordsAt
        if !text.isEmpty, Date() > speakingUntil {
            heardCount += 1
            utteranceEnd[utterance] = end
            let ms = { (d: Date) in Int(d.timeIntervalSince(self.began) * 1000) }
            let first = ms(wordsFirstAt ?? end), last = ms(end)
            push(["kind": "heard", "text": text, "id": utterance, "t_first_ms": first, "t_last_ms": last])
            BrainLog.event("live_heard", ["text": text, "id": utterance, "t_first_ms": first, "t_last_ms": last])
            LiveRoom.set(1, "You: \(text)")
            utterance += 1
        }
        restartRecognition()
    }

    func request(_ request: SNRequest, didProduce result: SNResult) {
        guard let r = result as? SNClassificationResult,
              let top = r.classifications.max(by: { $0.confidence < $1.confidence }) else { return }
        let label = top.identifier
        guard top.confidence >= Double(soundAt), label != "speech", label != "silence" else { return }
        let windowMs = Int(monoStartMs + r.timeRange.start.seconds * 1000)          // start of the classifier's 1 s window
        DispatchQueue.main.async { [self] in
            let now = Date()
            guard now > speakingUntil, now.timeIntervalSince(lastSound[label] ?? .distantPast) > 1.5 else { return }
            lastSound[label] = now
            soundCount += 1
            let conf = Double(Int(top.confidence * 100)) / 100
            push(["kind": "sound", "label": label, "conf": conf, "t_ms": windowMs, "dur_ms": Int(r.timeRange.duration.seconds * 1000)])
            BrainLog.event("live_sound", ["label": label, "conf": conf, "t_ms": windowMs])
            LiveRoom.set(4, "Heard a sound: \(label.replacingOccurrences(of: "_", with: " ")) (\(Int(conf * 100)) %)")
        }
    }

    func request(_ request: SNRequest, didFailWithError error: Error) {
        BrainLog.event("error", ["where": "live_sound", "message": "\(error)"])
    }

    // MARK: end

    private func finish() {
        stopped = true
        tick()
        let sorted = rtts.sorted()
        let replies = replyMs.sorted()
        BrainLog.event("live_summary", [
            "seconds": Int(Date().timeIntervalSince(began)), "map_loaded": mapLoaded, "relocalized_ms": stateMs["relocalized"] ?? -1,
            "sent": sent, "failed": failed,
            "rtt_ms_median": sorted.isEmpty ? -1 : Int(sorted[sorted.count / 2]),
            "rtt_ms_p95": sorted.isEmpty ? -1 : Int(sorted[min(sorted.count - 1, sorted.count * 95 / 100)]),
            "heard": heardCount, "sounds": soundCount, "said": sayCount,
            "reply_after_words_ms_median": replies.isEmpty ? -1 : replies[replies.count / 2],
            "ears": foa == nil ? "mic" : "foa", "foa_buffers": foa?.foaBuffers ?? 0, "foa_gaps": foa?.gaps ?? 0,
            "foa_chunks": foaQueued, "foa_dropped": foaDropped, "foa_peak": Double(foa?.peak ?? 0), "people_seen": people,
        ])
        foa?.stop()
        BrainLog.flush()
        exit(0)
    }
}

struct LiveRoomView: UIViewRepresentable {
    let seconds: Double
    func makeUIView(context: Context) -> ARView {
        let view = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
        LiveRoom.shared.start(on: view.session, seconds: seconds)
        return view
    }
    func updateUIView(_ view: ARView, context: Context) {}
}

/// The camera view with what the phone knows: its place, what it heard, what the robot said, the Mac link.
struct LiveRoomScreen: View {
    let seconds: Double
    var body: some View {
        ZStack(alignment: .top) {
            LiveRoomView(seconds: seconds).ignoresSafeArea()
            TimelineView(.periodic(from: .now, by: 0.3)) { _ in
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(Array(LiveRoom.status().enumerated()), id: \.offset) { i, line in
                        if !line.isEmpty {
                            Text(line).font(.system(size: i == 0 ? 26 : 20, weight: i == 0 ? .bold : .semibold))
                                .foregroundStyle(i == 2 ? Color.cyan : .white)
                        }
                    }
                    Text(BrainLog.setting("BRAIN_LIVE_EARS") == "foa"
                         ? "Try: \"Mark\" at each spot, \"Stay here\", then \"Spot one, where am I?\"  or clap"
                         : "Try: \"Where am I?\"  \"Come here\"  \"Follow me\"  \"Stop\"  or clap")
                        .font(.system(size: 16)).foregroundStyle(.white.opacity(0.8))
                }
                .padding(14).background(Color.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 14))
                .padding(.top, 60).padding(.horizontal, 12)
            }
        }
    }
}
