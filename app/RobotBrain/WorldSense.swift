// World sensing probe (BRAIN_WORLD=<seconds>): the phone is carried by hand through the room and reports what ARKit
// knows about the surroundings. One ARKit session does all of it at once:
//   - where the phone is (position tracking from the back camera + motion sensors),
//   - LiDAR depth, a 3D mesh of the room with a class per triangle (wall, floor, table, seat, ...),
//   - flat surfaces (planes) with their class and size,
//   - the front camera's face tracking (BRAIN_WORLD_FACE=0 switches it off).
// Events: `world_start`, `world_tick` once a second, `world_keyframe` whenever the view has changed enough,
// `world_summary` at the end (path walked, distance between the first and the last position, counts, saved files).
// Files in Documents/logs/world-<time>/ (tools/pull-logs.sh copies them; tools/world/summary.py reads them):
//   kNN-colour.jpg, kNN-depth.bin, kNN-confidence.bin, kNN-meta.json   one set per keyframe (same layout as LidarCapture)
//   mesh-vertices.bin (Float32 x y z, world frame), mesh-classes.bin (one byte per vertex), path.bin (Float32 t x y z)
//   world.arworldmap  ARKit's own saved map (for finding the same place again in a later session)
//   mesh-faces.bin (UInt32 a b c per triangle, indices into mesh-vertices.bin), mesh-face-classes.bin (one byte per triangle)
// Scan setting (BRAIN_WORLD_SCAN=1), for building a copy of the room for the simulator (mesh) and a Gaussian splat (photos):
// up to 900 full-size photos, one each 8 cm or 6 degrees, none while the phone moves fast (blur); exposure and white
// balance locked after the still phase so every photo has the same brightness; no face tracking. Names kNNN-*.
// Scan v2 (BRAIN_WORLD_SCAN=2): the same, but each photo is a separate high-resolution still (ARSession.captureHighResolutionFrame,
// iOS 16+) taken in the video format ARKit recommends for stills; every video format the phone offers is logged (`world_formats`);
// the screen says "Slower" when the phone moves too fast and counts photos per height above the floor (low, middle, high).
import ARKit
import AudioToolbox
import RealityKit
import SwiftUI

final class WorldSense: NSObject, ARSessionDelegate {
    static let shared = WorldSense()
    static let stillSeconds = 5.0                       // keep still on the mark at the start
    static let returnSeconds = 15.0                     // "put me back" this long before the end
    private let queue = DispatchQueue(label: "world.sense")
    private let context = CIContext()
    private weak var session: ARSession?
    private var seconds = 60.0
    private var faceOn = false

    private var firstTime: TimeInterval?
    private var frames = 0, framesAtTick = 0, lastTick = 0.0
    private var first: simd_float4x4?, last: simd_float4x4?
    private var lastPose: simd_float4x4?, lastPoseTime = 0.0
    private var pathM: Float = 0, topSpeed: Float = 0, topTurn: Float = 0
    private var path = Data()
    private var notNormal: [String: Int] = [:]        // frames per tracking state other than normal
    private var normalFrames = 0, mostFaces = 0, framesWithFace = 0
    private var keyPose: simd_float4x4?
    private var keyframes = 0
    private var planes: [UUID: ARPlaneAnchor] = [:]
    private var meshes: [UUID: ARMeshAnchor] = [:]
    private var ended = false
    private var scan = false
    private let writer = DispatchQueue(label: "world.write")    // photo encoding, off the ARKit queue
    private var pending = 0                                     // photos waiting in the writer (ARKit queue only)
    private var cameraLocked = false
    private var speedNow: Float = 0, turnNow: Float = 0         // between the last two frames, m/s and degrees/s
    private var skippedMoving = 0
    private var v2 = false                                      // scan v2: high-resolution stills, guidance on screen
    private var stillInFlight = false, stillFailed = 0, skippedBusy = 0
    private var skippedNonFinite = 0                            // photos whose pose or camera numbers were NaN/infinite: not saved
    private var floorY: Float?                                  // lowest floor surface seen, world y
    private var bands = [0, 0, 0]                               // photos taken low (< 0.5 m), middle, high (> 1.2 m) above the floor
    private var captureMs: [Int] = []
    private var bench = false, lastKeyTime = 0.0
    private static let statusLock = NSLock()
    private static var statusText = ""
    /// Scan v2 guidance for the screen ("" otherwise); written on the ARKit queue, read on the main thread.
    static func status() -> String { statusLock.lock(); defer { statusLock.unlock() }; return statusText }
    private static func setStatus(_ text: String) { statusLock.lock(); statusText = text; statusLock.unlock() }
    // Open scan (BRAIN_WORLD=stop): no time limit; the carrier presses Stop, then puts the phone back on the mark.
    private var open = false
    private var stopPressed = false, stopAt: Double?
    private var lowStorage = false
    private static var endLeft: Double?                         // seconds until the end once Stop was pressed (screen)
    static func secondsLeft() -> Double? { statusLock.lock(); defer { statusLock.unlock() }; return endLeft }
    // Coverage map (scan): filled at each photo, a snapshot for the screen twice a second (ScanCoverage.swift).
    private let coverage = ScanCoverage()
    private var lastCoverage = -1.0
    private static var coverageSnap: ScanCoverage.Snapshot?
    static func coverageNow() -> ScanCoverage.Snapshot? { statusLock.lock(); defer { statusLock.unlock() }; return coverageSnap }
    /// Main thread: the carrier pressed Stop. The return-to-the-mark phase starts on the next frame.
    func requestStop() { queue.async { self.stopPressed = true } }
    /// Free space on the phone, bytes (nil if unknown).
    private func freeBytes() -> Int64? {
        guard let folder, let v = try? folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]) else { return nil }
        return v.volumeAvailableCapacityForImportantUsage
    }

    private lazy var folder: URL? = {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return nil }
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        let url = docs.appendingPathComponent("logs/world-\(stamp)")
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    func start(on session: ARSession, seconds: Double) {
        open = seconds <= 0
        self.seconds = open ? .greatestFiniteMagnitude : seconds
        self.session = session
        let level = BrainLog.setting("BRAIN_WORLD_SCAN") ?? "0"
        scan = level == "1" || level == "2"
        v2 = level == "2"
        bench = v2 && BrainLog.setting("BRAIN_WORLD_SCAN_BENCH") == "1"
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = [.horizontal, .vertical]
        var depth = false, mesh = "none"
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            config.frameSemantics = [.sceneDepth, .smoothedSceneDepth]
            depth = true
        }
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.meshWithClassification) {
            config.sceneReconstruction = .meshWithClassification
            mesh = "with_classes"
        } else if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
            config.sceneReconstruction = .mesh
            mesh = "plain"
        }
        if !scan, BrainLog.setting("BRAIN_WORLD_FACE") != "0", ARWorldTrackingConfiguration.supportsUserFaceTracking {
            config.userFaceTrackingEnabled = true
            faceOn = true
        }
        if v2 {
            func describe(_ f: ARConfiguration.VideoFormat?) -> [String: Any] {
                guard let f else { return [:] }
                return ["picture": "\(Int(f.imageResolution.width))x\(Int(f.imageResolution.height))", "fps": f.framesPerSecond,
                        "camera": f.captureDeviceType.rawValue, "position": f.captureDevicePosition.rawValue,
                        "hdr": f.isVideoHDRSupported, "for_stills": f.isRecommendedForHighResolutionFrameCapturing]
            }
            let still = ARWorldTrackingConfiguration.recommendedVideoFormatForHighResolutionFrameCapturing
            BrainLog.event("world_formats", ["formats": ARWorldTrackingConfiguration.supportedVideoFormats.map { describe($0) },
                                             "recommended_for_stills": describe(still),
                                             "recommended_4k": describe(ARWorldTrackingConfiguration.recommendedVideoFormatFor4KResolution)])
            if let still { config.videoFormat = still }
            if let folder { BrainLog.event("camera_census", CameraCensus.write(to: folder)) }
        }
        session.delegate = self
        session.delegateQueue = queue
        session.run(config)
        let f = config.videoFormat
        BrainLog.event("world_start", ["seconds": open ? 0 : seconds, "open": open, "lidar_depth": depth, "mesh": mesh, "front_face": faceOn,
                                       "picture": "\(Int(f.imageResolution.width))x\(Int(f.imageResolution.height))",
                                       "frames_per_second": f.framesPerSecond, "scan": scan, "folder": folder?.lastPathComponent ?? ""])
    }

    // MARK: anchors (planes, mesh pieces)

    func session(_ session: ARSession, didAdd anchors: [ARAnchor]) { keep(anchors) }
    func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) { keep(anchors) }
    func session(_ session: ARSession, didRemove anchors: [ARAnchor]) {
        // A scan keeps the last mesh of each piece: ARKit drops every mesh piece when it loses sight (seen when the phone was
        // put down on the mark at the end of a scan: 195,706 triangles to 0 in the last second).
        for a in anchors { planes[a.identifier] = nil; if !scan { meshes[a.identifier] = nil } }
    }
    private func keep(_ anchors: [ARAnchor]) {
        for a in anchors {
            if let p = a as? ARPlaneAnchor {
                planes[p.identifier] = p
                if p.classification == .floor {
                    let y = (p.transform * SIMD4<Float>(p.center.x, p.center.y, p.center.z, 1)).y
                    floorY = min(floorY ?? y, y)
                }
            }
            if let m = a as? ARMeshAnchor { meshes[m.identifier] = m }
        }
    }

    private static func name(_ c: ARPlaneAnchor.Classification) -> String {
        switch c {
        case .wall: return "wall"
        case .floor: return "floor"
        case .ceiling: return "ceiling"
        case .table: return "table"
        case .seat: return "seat"
        case .window: return "window"
        case .door: return "door"
        default: return "none"
        }
    }
    private static let meshNames = ["none", "wall", "floor", "ceiling", "table", "seat", "window", "door"]

    /// Flat surfaces by class: how many, and their summed area in square metres.
    private func planeCounts() -> [String: Any] {
        var count: [String: Int] = [:], area: [String: Float] = [:]
        for p in planes.values {
            let n = Self.name(p.classification)
            count[n, default: 0] += 1
            area[n, default: 0] += p.planeExtent.width * p.planeExtent.height
        }
        return ["count": count, "area_m2": area.mapValues { Self.r2($0) }]
    }

    // MARK: frames

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard !ended else { return }
        let t0 = firstTime ?? frame.timestamp
        firstTime = t0
        let t = frame.timestamp - t0
        frames += 1
        let pose = frame.camera.transform
        let state = Self.tracking(frame.camera.trackingState)
        let normal = state == "normal"
        if normal { normalFrames += 1 } else { notNormal[state, default: 0] += 1 }
        let faces = frame.anchors.filter { ($0 as? ARFaceAnchor)?.isTracked == true }.count
        mostFaces = max(mostFaces, faces)
        if faces > 0 { framesWithFace += 1 }

        if normal {
            // The start position is taken at the end of the 5 s "keep still on the mark" phase (see WorldSenseScreen).
            if first == nil || t <= WorldSense.stillSeconds { first = pose }
            last = pose
            if let before = lastPose, t > lastPoseTime {
                let step = simd_distance(pose.columns.3, before.columns.3)
                let dt = Float(t - lastPoseTime)
                if step < 0.5 {                       // a bigger step in one frame is a jump of the map, not walking
                    speedNow = step / dt; turnNow = Self.angle(before, pose) / dt
                    pathM += step
                    topSpeed = max(topSpeed, step / dt)
                    topTurn = max(topTurn, Self.angle(before, pose) / dt)
                }
            }
            lastPose = pose; lastPoseTime = t
            var row: [Float32] = [Float32(t), pose.columns.3.x, pose.columns.3.y, pose.columns.3.z]
            path.append(Data(bytes: &row, count: 16))
            if scan, !cameraLocked, t > WorldSense.stillSeconds { lockCamera() }
            // A keyframe: the first good view, then whenever the phone moved 0.25 m or turned 25 degrees since the last one
            // (scan: 8 cm or 6 degrees, and only while it moves slowly enough for a sharp photo).
            // An open scan (several rooms) may take many more photos; it stops taking them when the phone is nearly full.
            let limit = lowStorage ? keyframes : scan ? (open ? 8000 : 900) : 80, move: Float = scan ? 0.08 : 0.25, turn: Float = scan ? 6 : 25
            // BRAIN_WORLD_SCAN_BENCH=1 (desk test, phone not moving): a photo every second as if it had moved.
            let benchDue = bench && t - lastKeyTime >= 1
            if keyframes < limit, benchDue || (keyPose.map({ simd_distance($0.columns.3, pose.columns.3) > move || Self.angle($0, pose) > turn }) ?? true) {
                if scan, speedNow > 0.6 || turnNow > 45 || pending > 4 {
                    skippedMoving += 1
                } else if v2 {
                    if stillInFlight { skippedBusy += 1 } else { requestStill(t); keyPose = pose; lastKeyTime = t; coverage.add(frame) }
                } else {
                    saveKeyframe(frame, t)
                    keyPose = pose
                    if scan { coverage.add(frame) }
                }
            }
            if scan, t - lastCoverage >= 0.5 {
                let snap = coverage.snapshot(pose)
                Self.statusLock.lock(); Self.coverageSnap = snap; Self.statusLock.unlock()
                lastCoverage = t
            }
        }

        if v2 {
            let slow = speedNow > 0.35 || turnNow > 30
            let height = floorY.map { String(format: "%.1f m up", pose.columns.3.y - $0) } ?? "floor not seen yet"
            Self.setStatus("\(slow ? "SLOWER  " : "")\(keyframes) photos, \(height)\nlow \(bands[0])  middle \(bands[1])  high \(bands[2])"
                           + (lowStorage ? "\nPHONE FULL: no more photos, press Stop" : ""))
        }
        if open, stopPressed, stopAt == nil {
            stopAt = t + WorldSense.returnSeconds
            seconds = stopAt!
            BrainLog.event("world_stop_pressed", ["t_s": (t * 10).rounded() / 10, "keyframes": keyframes, "path_m": Self.r2(pathM)])
        }
        if let stopAt {
            Self.statusLock.lock(); Self.endLeft = max(0, stopAt - t); Self.statusLock.unlock()
        }
        if t - lastTick >= 1 {
            let p = pose.columns.3
            var tick: [String: Any] = [
                "t_s": (t * 10).rounded() / 10, "frames_per_second": Int((Double(frames - framesAtTick) / (t - lastTick)).rounded()),
                "position_mm": [Int(p.x * 1000), Int(p.y * 1000), Int(p.z * 1000)],
                "heading_deg": Int(atan2(-pose.columns.2.x, -pose.columns.2.z) * 180 / .pi),
                "tracking": state, "map_status": Self.mapStatus(frame.worldMappingStatus), "path_m": Self.r2(pathM),
                "feature_points": frame.rawFeaturePoints?.points.count ?? 0,
                "light": Int(frame.lightEstimate?.ambientIntensity ?? -1),
                "planes": planes.count, "mesh_pieces": meshes.count,
                "mesh_triangles": meshes.values.reduce(0) { $0 + $1.geometry.faces.count },
                "faces": faces, "keyframes": keyframes]
            if let depth = frame.sceneDepth { tick["centre_depth_mm"] = Self.centre(depth.depthMap) }
            if scan, let snap = Self.coverageNow() {
                tick["coverage_cells"] = snap.seen; tick["covered_share"] = (snap.covered * 1000).rounded() / 1000
            }
            if scan, let free = freeBytes() {
                tick["free_mb"] = Int(free / 1_000_000)
                if free < 1_500_000_000, !lowStorage {             // keep 1.5 GB for the mesh, the map and the system
                    lowStorage = true
                    BrainLog.event("world_low_storage", ["free_mb": Int(free / 1_000_000), "keyframes": keyframes])
                }
            }
            BrainLog.event("world_tick", tick)
            lastTick = t; framesAtTick = frames
        }
        if t >= seconds { ended = true; finish(session, t) }
    }

    private static func tracking(_ s: ARCamera.TrackingState) -> String {
        switch s {
        case .normal: return "normal"
        case .notAvailable: return "not_available"
        case .limited(.initializing): return "starting"
        case .limited(.excessiveMotion): return "moving_too_fast"
        case .limited(.insufficientFeatures): return "too_little_to_see"
        case .limited(.relocalizing): return "finding_its_place_again"
        case .limited: return "limited"
        }
    }

    private static func mapStatus(_ s: ARFrame.WorldMappingStatus) -> String {
        switch s {
        case .notAvailable: return "not_available"
        case .limited: return "limited"
        case .extending: return "extending"
        case .mapped: return "mapped"
        @unknown default: return "unknown"
        }
    }

    private static func r2(_ v: Float) -> Double { (Double(v) * 100).rounded() / 100 }

    /// Angle in degrees between the viewing directions of two camera positions.
    private static func angle(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
        let d = simd_dot(simd_normalize(simd_make_float3(a.columns.2)), simd_normalize(simd_make_float3(b.columns.2)))
        return acos(max(-1, min(1, d))) * 180 / .pi
    }

    private static func centre(_ depth: CVPixelBuffer) -> Int {
        CVPixelBufferLockBaseAddress(depth, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depth, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(depth) else { return -1 }
        let w = CVPixelBufferGetWidth(depth), h = CVPixelBufferGetHeight(depth)
        let row = base.advanced(by: (h / 2) * CVPixelBufferGetBytesPerRow(depth)).assumingMemoryBound(to: Float32.self)
        let v = row[w / 2]
        return v.isFinite ? Int(v * 1000) : -1
    }

    private func bytes(_ buffer: CVPixelBuffer, bytesPerPixel: Int) -> Data {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        var data = Data(capacity: width * height * bytesPerPixel)
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return data }
        for row in 0..<height {
            data.append(base.advanced(by: row * rowBytes).assumingMemoryBound(to: UInt8.self), count: width * bytesPerPixel)
        }
        return data
    }

    /// Scan setting: keep exposure and white balance where they are now, so the photos agree in brightness and colour.
    private func lockCamera() {
        cameraLocked = true
        guard let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else {
            BrainLog.event("world_camera_lock", ["ok": false, "why": "no device"]); return
        }
        do {
            try device.lockForConfiguration()
            if device.isExposureModeSupported(.locked) { device.exposureMode = .locked }
            if device.isWhiteBalanceModeSupported(.locked) { device.whiteBalanceMode = .locked }
            device.unlockForConfiguration()
            BrainLog.event("world_camera_lock", ["ok": true, "exposure_s": device.exposureDuration.seconds, "iso": device.iso])
        } catch {
            BrainLog.event("world_camera_lock", ["ok": false, "why": error.localizedDescription])
        }
    }

    /// Scan v2: ask ARKit for a high-resolution still now; it arrives a little later with its own pose and camera numbers.
    private func requestStill(_ t: Double) {
        guard let session else { return }
        stillInFlight = true
        let asked = CACurrentMediaTime()
        session.captureHighResolutionFrame { [weak self] frame, error in
            guard let self else { return }
            self.queue.async {
                self.stillInFlight = false
                guard !self.ended else { return }
                if let frame {
                    self.captureMs.append(Int((CACurrentMediaTime() - asked) * 1000))
                    if let floor = self.floorY {
                        let up = frame.camera.transform.columns.3.y - floor
                        self.bands[up < 0.5 ? 0 : up > 1.2 ? 2 : 1] += 1
                    }
                    self.saveKeyframe(frame, frame.timestamp - (self.firstTime ?? frame.timestamp))
                } else {
                    self.stillFailed += 1
                    if self.stillFailed <= 3 { BrainLog.event("world_still_failed", ["why": error?.localizedDescription ?? "", "t_s": t]) }
                }
            }
        }
    }

    private func saveKeyframe(_ frame: ARFrame, _ t: Double) {
        guard let folder else { return }
        // A pose or camera numbers with NaN/infinity are useless for the room copy, and JSON cannot hold them (BrainLog.jsonSafe).
        let k = frame.camera.intrinsics, m = frame.camera.transform
        let poseOK = (0..<4).allSatisfy { c in (0..<4).allSatisfy { m[c][$0].isFinite } }
        let lensOK = (0..<3).allSatisfy { c in (0..<3).allSatisfy { k[c][$0].isFinite } }
        guard poseOK, lensOK else {
            skippedNonFinite += 1
            if skippedNonFinite <= 5 {
                BrainLog.event("world_nonfinite", ["pose_ok": poseOK, "lens_ok": lensOK, "t_s": t.isFinite ? (t * 10).rounded() / 10 : -1,
                                                   "tracking": Self.tracking(frame.camera.trackingState), "count": skippedNonFinite])
            }
            return
        }
        let name = String(format: scan ? "k%03d" : "k%02d", keyframes)
        var meta: [String: Any] = [:]
        if let depth = frame.sceneDepth {
            try? bytes(depth.depthMap, bytesPerPixel: 4).write(to: folder.appendingPathComponent("\(name)-depth.bin"))
            if let c = depth.confidenceMap {
                try? bytes(c, bytesPerPixel: 1).write(to: folder.appendingPathComponent("\(name)-confidence.bin"))
            }
            meta["depth_width"] = CVPixelBufferGetWidth(depth.depthMap)
            meta["depth_height"] = CVPixelBufferGetHeight(depth.depthMap)
        }
        // The colour picture is saved at one third size (640 wide; scan: full size); the camera numbers below are for the full picture.
        let scale = scan ? 1.0 : 1.0 / 3
        let image = CIImage(cvPixelBuffer: frame.capturedImage).transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let file = folder.appendingPathComponent("\(name)-colour.jpg"), context = self.context
        pending += 1
        writer.async { [weak self] in
            let quality = [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.92]
            if let jpeg = context.jpegRepresentation(of: image, colorSpace: CGColorSpaceCreateDeviceRGB(), options: quality) {
                try? jpeg.write(to: file)
            }
            self?.queue.async { self?.pending -= 1 }
        }
        meta["t_s"] = t
        meta["image_width"] = Int(frame.camera.imageResolution.width)
        meta["image_height"] = Int(frame.camera.imageResolution.height)
        meta["saved_scale"] = scale
        meta["pixels"] = [CVPixelBufferGetWidth(frame.capturedImage), CVPixelBufferGetHeight(frame.capturedImage)]
        meta["high_res_still"] = v2
        if v2, let ms = captureMs.last { meta["capture_ms"] = ms }
        meta["fx"] = k[0][0]; meta["fy"] = k[1][1]; meta["cx"] = k[2][0]; meta["cy"] = k[2][1]
        meta["camera_transform"] = (0..<4).map { c in (0..<4).map { r in m[c][r] } }
        let safeMeta = BrainLog.jsonSafe(meta)
        if JSONSerialization.isValidJSONObject(safeMeta), let json = try? JSONSerialization.data(withJSONObject: safeMeta, options: [.prettyPrinted]) {
            try? json.write(to: folder.appendingPathComponent("\(name)-meta.json"))
        }
        BrainLog.event("world_keyframe", ["index": keyframes, "t_s": (t * 10).rounded() / 10])
        keyframes += 1
    }

    // MARK: the end: mesh, saved map, summary

    /// Writes all mesh corners in the world frame with one class byte each; returns triangles per class.
    private func saveMesh() -> (triangles: [String: Int], vertices: Int) {
        var points = Data(), classes = Data(), faces = Data(), faceClasses = Data(), perClass: [String: Int] = [:], total = 0
        for anchor in meshes.values {
            let g = anchor.geometry
            let vBase = g.vertices.buffer.contents().advanced(by: g.vertices.offset)
            var vertexClass = [UInt8](repeating: 0, count: g.vertices.count)
            let fBase = g.faces.buffer.contents()
            let cBase = g.classification.map { $0.buffer.contents().advanced(by: $0.offset) }
            for f in 0..<g.faces.count {
                let c = cBase.map { $0.advanced(by: f * (g.classification?.stride ?? 1)).assumingMemoryBound(to: UInt8.self).pointee } ?? 0
                perClass[Self.meshNames[Int(c) < Self.meshNames.count ? Int(c) : 0], default: 0] += 1
                if g.faces.indexCountPerPrimitive == 3, g.faces.bytesPerIndex == 4 {
                    for i in 0..<3 {
                        var index = UInt32(total) + fBase.advanced(by: (f * 3 + i) * 4).assumingMemoryBound(to: UInt32.self).pointee
                        faces.append(Data(bytes: &index, count: 4))
                    }
                    faceClasses.append(c)
                }
                for i in 0..<g.faces.indexCountPerPrimitive where g.faces.bytesPerIndex == 4 {
                    let index = fBase.advanced(by: (f * g.faces.indexCountPerPrimitive + i) * 4).assumingMemoryBound(to: UInt32.self).pointee
                    if Int(index) < vertexClass.count, c != 0 || vertexClass[Int(index)] == 0 { vertexClass[Int(index)] = c }
                }
            }
            for v in 0..<g.vertices.count {
                let local = vBase.advanced(by: v * g.vertices.stride).assumingMemoryBound(to: SIMD3<Float>.self).pointee
                let world = anchor.transform * SIMD4<Float>(local.x, local.y, local.z, 1)
                var row: [Float32] = [world.x, world.y, world.z]
                points.append(Data(bytes: &row, count: 12))
            }
            classes.append(contentsOf: vertexClass)
            total += g.vertices.count
        }
        if let folder {
            try? points.write(to: folder.appendingPathComponent("mesh-vertices.bin"))
            try? classes.write(to: folder.appendingPathComponent("mesh-classes.bin"))
            try? faces.write(to: folder.appendingPathComponent("mesh-faces.bin"))
            try? faceClasses.write(to: folder.appendingPathComponent("mesh-face-classes.bin"))
        }
        return (perClass, total)
    }

    private func finish(_ session: ARSession, _ t: Double) {
        if let folder { try? path.write(to: folder.appendingPathComponent("path.bin")) }
        writer.sync {}                                      // every photo written before the end
        let mesh = saveMesh()
        var summary: [String: Any] = [
            "seconds": (t * 10).rounded() / 10, "frames": frames, "frames_per_second": (Double(frames) / t * 10).rounded() / 10,
            "tracking_normal_share": (Double(normalFrames) / Double(max(frames, 1)) * 1000).rounded() / 1000,
            "tracking_other_frames": notNormal, "path_m": Self.r2(pathM),
            "top_speed_m_s": Self.r2(topSpeed), "top_turn_deg_s": Int(topTurn),
            "planes": planeCounts(), "mesh_pieces": meshes.count, "mesh_vertices": mesh.vertices, "mesh_triangles": mesh.triangles,
            "keyframes": keyframes, "scan": scan, "scan_v2": v2, "skipped_moving": skippedMoving, "skipped_busy": skippedBusy,
            "stills_failed": stillFailed, "skipped_nonfinite": skippedNonFinite, "height_bands_low_mid_high": bands, "floor_seen": floorY != nil,
            "capture_ms_median": captureMs.sorted().dropFirst(captureMs.count / 2).first ?? -1, "capture_ms_max": captureMs.max() ?? -1, "front_face": faceOn, "most_faces": mostFaces,
            "face_share": (Double(framesWithFace) / Double(max(frames, 1)) * 1000).rounded() / 1000,
            "folder": folder?.lastPathComponent ?? ""]
        if let first, let last {
            // If the phone was put back where it started, this is the drift of the position tracking.
            summary["end_to_start_mm"] = Int(simd_distance(first.columns.3, last.columns.3) * 1000)
            summary["end_to_start_turn_deg"] = Self.r2(Self.angle(first, last))
        }
        if scan, let last {
            let snap = coverage.snapshot(last)
            summary["coverage_cells"] = snap.seen; summary["covered_share"] = (snap.covered * 1000).rounded() / 1000
        }
        let began = Date()
        session.getCurrentWorldMap { [folder] map, error in
            if let map, let data = try? NSKeyedArchiver.archivedData(withRootObject: map, requiringSecureCoding: true) {
                if let folder { try? data.write(to: folder.appendingPathComponent("world.arworldmap")) }
                summary["saved_map_kb"] = data.count / 1024
                summary["saved_map_points"] = map.rawFeaturePoints.points.count
                summary["saved_map_ms"] = Int(Date().timeIntervalSince(began) * 1000)
            } else {
                summary["saved_map_error"] = error?.localizedDescription ?? "no map"
            }
            BrainLog.event("world_summary", summary)
            // summary.json last: when it is there, every other file of the scan is complete (tools/world/carry.sh waits for it).
            let safeSummary = BrainLog.jsonSafe(summary)
            if let folder, JSONSerialization.isValidJSONObject(safeSummary),
               let data = try? JSONSerialization.data(withJSONObject: safeSummary, options: [.sortedKeys]) {
                try? data.write(to: folder.appendingPathComponent("summary.json"))
            }
            BrainLog.event("bench_done", ["world_seconds": Int(t)])
            BrainLog.flush()
            exit(0)
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        BrainLog.event("error", ["where": "world", "message": error.localizedDescription])
        BrainLog.flush()
    }
}

/// Live view while the phone is carried: the camera picture with the room mesh drawn over it, so the carrier sees what is mapped.
struct WorldSenseView: UIViewRepresentable {
    let seconds: Double
    func makeUIView(context: Context) -> ARView {
        let view = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
        view.debugOptions.insert(.showSceneUnderstanding)
        WorldSense.shared.start(on: view.session, seconds: seconds)
        return view
    }
    func updateUIView(_ view: ARView, context: Context) {}
}

/// The view plus a line that tells the carrier what to do: keep still, walk, put it back.
/// seconds <= 0 (BRAIN_WORLD=stop): no time limit; a Stop button (asks once more) starts the "put me back on the mark" phase.
struct WorldSenseScreen: View {
    let seconds: Double
    @State private var began = Date()
    @State private var buzzed = false
    @State private var asking = false
    @State private var stopped = false
    private var open: Bool { seconds <= 0 }
    var body: some View {
        ZStack(alignment: .top) {
            WorldSenseView(seconds: seconds).ignoresSafeArea()
            TimelineView(.periodic(from: .now, by: 0.5)) { now in
                let t = now.date.timeIntervalSince(began)
                let openLeft = WorldSense.secondsLeft()
                let left = open ? Int((openLeft ?? Double(WorldSense.returnSeconds + 99)).rounded(.up)) : Int(seconds - t)
                let back = open ? openLeft != nil : t > seconds - WorldSense.returnSeconds
                let walk = open ? String(format: "Walk slowly  %d:%02d", Int(t) / 60, Int(t) % 60) : "Walk slowly  \(left) s"
                let status = WorldSense.status()
                VStack(spacing: 10) {
                Text(t < WorldSense.stillSeconds ? "Keep me still on the mark"
                     : back && left <= 3 ? "Keep still" : back ? "Put me back on the mark  \(left) s" : walk)
                    .font(.system(size: 30, weight: .bold)).foregroundStyle(.white)
                    .padding(14).background(back ? Color.red.opacity(0.8) : Color.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 14))
                    .padding(.top, 70)
                    .onChange(of: back) { _, now in
                        if now, !buzzed { buzzed = true; AudioServicesPlaySystemSound(kSystemSoundID_Vibrate) }
                    }
                if !status.isEmpty {
                    Text(status).font(.system(size: 24, weight: .semibold)).foregroundStyle(status.hasPrefix("SLOWER") ? .yellow : .white)
                        .multilineTextAlignment(.center).padding(10)
                        .background(Color.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 12))
                }
                if !back, t >= WorldSense.stillSeconds, let snap = WorldSense.coverageNow() {
                    ScanCoverageMap(snap: snap)
                }
                }
            }
            if open, !stopped {
                VStack {
                    Spacer()
                    Button { asking = true } label: {
                        Text("Stop scan").font(.system(size: 28, weight: .bold)).foregroundStyle(.white)
                            .frame(maxWidth: .infinity).padding(.vertical, 20)
                            .background(Color.red.opacity(0.85), in: RoundedRectangle(cornerRadius: 18))
                    }
                    .padding(.horizontal, 30).padding(.bottom, 50)
                }
                .confirmationDialog("Is every room covered?", isPresented: $asking, titleVisibility: .visible) {
                    Button("Stop and save", role: .destructive) { stopped = true; WorldSense.shared.requestStop() }
                    Button("Keep scanning", role: .cancel) {}
                } message: {
                    Text("After this, put the phone back on the mark where you started and keep it still.")
                }
            }
        }
    }
}
