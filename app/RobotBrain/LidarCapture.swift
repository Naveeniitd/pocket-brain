// LiDAR capture mode (BRAIN_LIDAR=N): records N depth pictures from the
// phone's LiDAR with ARKit, for measuring how good the real depth is.
// For each one it saves, in Documents/logs/lidar-<time>/:
//   NN-depth.bin       256x192 distances in metres (Float32), as measured
//   NN-smooth.bin      the same, smoothed over time by ARKit
//   NN-confidence.bin  256x192 bytes: 0 low, 1 medium, 2 high
//   NN-colour.jpg      the camera picture taken at the same moment
//   NN-meta.json       camera numbers needed to turn pixels into positions
// tools/pull-logs.sh copies them to the Mac; tools/lidar/analyse.py reads them.
import ARKit
import SwiftUI

final class LidarCapture: NSObject, ARSessionDelegate {
    static let shared = LidarCapture()
    private var wanted = 5
    private var seen = 0
    private var saved = 0
    private let context = CIContext()
    private lazy var folder: URL? = {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
        else { return nil }
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        let url = docs.appendingPathComponent("logs/lidar-\(stamp)")
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    func start(on session: ARSession, frames: Int) {
        wanted = frames
        guard ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) else {
            BrainLog.event("error", ["where": "lidar", "message": "this device has no LiDAR depth"])
            BrainLog.flush()
            exit(1)
        }
        let config = ARWorldTrackingConfiguration()
        config.frameSemantics = [.sceneDepth, .smoothedSceneDepth]
        session.delegate = self
        session.run(config)
        BrainLog.event("lidar_start", ["frames": frames])
    }

    /// Copies a pixel buffer's rows into one block of bytes (rows can be padded).
    private func bytes(_ buffer: CVPixelBuffer, bytesPerPixel: Int) -> Data {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        var data = Data(capacity: width * height * bytesPerPixel)
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return data }
        for row in 0..<height {
            data.append(
                base.advanced(by: row * rowBytes).assumingMemoryBound(to: UInt8.self),
                count: width * bytesPerPixel)
        }
        return data
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        seen += 1
        // Skip the first 2 seconds (the depth settles), then save every 30th frame.
        guard seen > 120, seen % 30 == 0, saved < wanted, let folder,
            let depth = frame.sceneDepth, let confidence = depth.confidenceMap
        else { return }
        let name = String(format: "%02d", saved)
        let depthData = bytes(depth.depthMap, bytesPerPixel: 4)
        try? depthData.write(to: folder.appendingPathComponent("\(name)-depth.bin"))
        try? bytes(confidence, bytesPerPixel: 1).write(
            to: folder.appendingPathComponent("\(name)-confidence.bin"))
        if let smooth = frame.smoothedSceneDepth {
            try? bytes(smooth.depthMap, bytesPerPixel: 4).write(
                to: folder.appendingPathComponent("\(name)-smooth.bin"))
        }
        let image = CIImage(cvPixelBuffer: frame.capturedImage)
        if let jpeg = context.jpegRepresentation(
            of: image, colorSpace: CGColorSpaceCreateDeviceRGB(), options: [:])
        {
            try? jpeg.write(to: folder.appendingPathComponent("\(name)-colour.jpg"))
        }
        let k = frame.camera.intrinsics
        let t = frame.camera.transform
        let width = CVPixelBufferGetWidth(depth.depthMap)
        let height = CVPixelBufferGetHeight(depth.depthMap)
        let centre = depthData.withUnsafeBytes {
            $0.load(fromByteOffset: ((height / 2) * width + width / 2) * 4, as: Float32.self)
        }
        let meta: [String: Any] = [
            "depth_width": width, "depth_height": height,
            "image_width": Int(frame.camera.imageResolution.width),
            "image_height": Int(frame.camera.imageResolution.height),
            // Focal lengths and image centre, in pixels of the colour picture.
            "fx": k[0][0], "fy": k[1][1], "cx": k[2][0], "cy": k[2][1],
            "camera_transform": (0..<4).map { c in (0..<4).map { r in t[c][r] } },
            "tracking": "\(frame.camera.trackingState)",
            "centre_depth_m": centre,
        ]
        if let json = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted]) {
            try? json.write(to: folder.appendingPathComponent("\(name)-meta.json"))
        }
        BrainLog.event(
            "lidar_frame",
            ["index": saved, "folder": folder.lastPathComponent,
             "centre_depth_mm": Int(centre * 1000), "tracking": "\(frame.camera.trackingState)"])
        saved += 1
        if saved >= wanted {
            BrainLog.event("bench_done", ["lidar_frames": saved])
            BrainLog.flush()
            exit(0)
        }
    }
}

/// Live camera view for the capture mode, so the phone can be aimed.
struct LidarCaptureView: UIViewRepresentable {
    let frames: Int
    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView()
        LidarCapture.shared.start(on: view.session, frames: frames)
        return view
    }
    func updateUIView(_ view: ARSCNView, context: Context) {}
}
