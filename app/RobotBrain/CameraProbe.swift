// Camera probe mode (BRAIN_CAMERA_PROBE=1): asks this phone what its cameras
// can really do, front and back, prints the answers as BRAIN events, then quits.
//   1. every camera: picture sizes, view angle, nearest focus, depth sizes
//   2. which cameras may run together (multi-cam sets)
//   3. live multi-cam tries, 4 s each: do pictures and depth really arrive,
//      and at what load ("hardware cost" must stay under 1)
//   4. ARKit: back position tracking + LiDAR with front face tracking at once,
//      and front face tracking alone (gives the front depth picture)
// Nothing is saved; no robot parts are needed.
import ARKit
import AVFoundation
import SwiftUI

final class CameraProbe: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate,
    AVCaptureDepthDataOutputDelegate, ARSessionDelegate
{
    static let shared = CameraProbe()
    private let lock = NSLock()
    private let queue = DispatchQueue(label: "robotbrain.probe")
    private var counts: [ObjectIdentifier: Int] = [:]
    private var sizes: [ObjectIdentifier: String] = [:]
    private var ar: [String: Any] = [:]

    private static let types: [(String, AVCaptureDevice.DeviceType)] = [
        ("wide", .builtInWideAngleCamera), ("ultrawide", .builtInUltraWideCamera),
        ("tele", .builtInTelephotoCamera), ("truedepth", .builtInTrueDepthCamera),
        ("lidar", .builtInLiDARDepthCamera), ("dual", .builtInDualCamera),
        ("dualwide", .builtInDualWideCamera), ("triple", .builtInTripleCamera),
    ]

    private static func name(_ device: AVCaptureDevice) -> String {
        let side = device.position == .front ? "front" : "back"
        let type = types.first { $0.1 == device.deviceType }?.0 ?? device.deviceType.rawValue
        return "\(side) \(type)"
    }

    private static func size(_ format: AVCaptureDevice.Format) -> CMVideoDimensions {
        CMVideoFormatDescriptionGetDimensions(format.formatDescription)
    }

    private static func text(_ d: CMVideoDimensions) -> String { "\(d.width)x\(d.height)" }

    func run() async {
        BrainLog.event("probe_start", [:])
        listDevices()
        listARKit()
        typealias W = Want
        await multicam("back wide + front", [W(.back, .builtInWideAngleCamera, false), W(.front, .builtInTrueDepthCamera, false)])
        await multicam("back wide + front with front depth", [W(.back, .builtInWideAngleCamera, false), W(.front, .builtInTrueDepthCamera, true)])
        await multicam("back lidar with depth + front", [W(.back, .builtInLiDARDepthCamera, true), W(.front, .builtInTrueDepthCamera, false)])
        await multicam("back lidar with depth + front with front depth", [W(.back, .builtInLiDARDepthCamera, true), W(.front, .builtInTrueDepthCamera, true)])
        await multicam("back wide + back ultrawide", [W(.back, .builtInWideAngleCamera, false), W(.back, .builtInUltraWideCamera, false)])
        await multicam("back wide + back ultrawide + front", [W(.back, .builtInWideAngleCamera, false), W(.back, .builtInUltraWideCamera, false), W(.front, .builtInTrueDepthCamera, false)])

        if ARWorldTrackingConfiguration.supportsUserFaceTracking {
            let config = ARWorldTrackingConfiguration()
            config.userFaceTrackingEnabled = true
            if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) { config.frameSemantics = [.sceneDepth] }
            await arkit("back tracking + lidar + front face tracking", config)
        }
        let face = ARFaceTrackingConfiguration()
        if ARFaceTrackingConfiguration.supportsWorldTracking { face.isWorldTrackingEnabled = true }
        face.maximumNumberOfTrackedFaces = ARFaceTrackingConfiguration.supportedNumberOfTrackedFaces
        await arkit("front face tracking (+ back position)", face)
        let world = ARWorldTrackingConfiguration()
        world.frameSemantics = [.sceneDepth]
        await arkit("back tracking + lidar only", world)

        BrainLog.event("bench_done", ["probe": true])
        BrainLog.flush()
        exit(0)
    }

    // MARK: 1 and 2: what exists

    private func listDevices() {
        let found = AVCaptureDevice.DiscoverySession(
            deviceTypes: Self.types.map { $0.1 }, mediaType: .video, position: .unspecified)
        for device in found.devices {
            var biggest = CMVideoDimensions(width: 0, height: 0)
            var fovMin: Float = 999, fovMax: Float = 0, fps = 0.0
            var multi = 0, multiBiggest = CMVideoDimensions(width: 0, height: 0)
            var depth = Set<String>(), multiDepth = Set<String>()
            for format in device.formats {
                let d = Self.size(format)
                if Int(d.width) * Int(d.height) > Int(biggest.width) * Int(biggest.height) { biggest = d }
                fovMin = min(fovMin, format.videoFieldOfView)
                fovMax = max(fovMax, format.videoFieldOfView)
                fps = max(fps, format.videoSupportedFrameRateRanges.map { $0.maxFrameRate }.max() ?? 0)
                if format.isMultiCamSupported {
                    multi += 1
                    if d.width > multiBiggest.width { multiBiggest = d }
                }
                for df in format.supportedDepthDataFormats {
                    let s = Self.text(CMVideoFormatDescriptionGetDimensions(df.formatDescription))
                    depth.insert(s)
                    if format.isMultiCamSupported { multiDepth.insert(s) }
                }
            }
            BrainLog.event("probe_device", [
                "camera": Self.name(device), "formats": device.formats.count,
                "biggest_picture": Self.text(biggest), "max_fps": fps,
                "view_angle_wide_side_deg": [fovMin, fovMax],
                "nearest_focus_mm": device.minimumFocusDistance,
                "depth_sizes": depth.sorted(), "multicam_formats": multi,
                "multicam_biggest": Self.text(multiBiggest), "multicam_depth_sizes": multiDepth.sorted(),
            ])
        }
        BrainLog.event("probe_multicam_sets", [
            "supported": AVCaptureMultiCamSession.isMultiCamSupported,
            "sets": found.supportedMultiCamDeviceSets.map { set in set.map { Self.name($0) }.sorted() },
        ])
    }

    private func listARKit() {
        func formats(_ list: [ARConfiguration.VideoFormat]) -> [String] {
            list.map { f in
                let type = Self.types.first { $0.1 == f.captureDeviceType }?.0 ?? f.captureDeviceType.rawValue
                return "\(Int(f.imageResolution.width))x\(Int(f.imageResolution.height))@\(f.framesPerSecond) \(type)"
            }
        }
        var info: [String: Any] = [
            "world_supports_front_face": ARWorldTrackingConfiguration.supportsUserFaceTracking,
            "face_supports_back_position": ARFaceTrackingConfiguration.supportsWorldTracking,
            "faces_at_once": ARFaceTrackingConfiguration.supportedNumberOfTrackedFaces,
            "lidar_depth": ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth),
            "world_formats": formats(ARWorldTrackingConfiguration.supportedVideoFormats),
            "face_formats": formats(ARFaceTrackingConfiguration.supportedVideoFormats),
        ]
        if let f = ARWorldTrackingConfiguration.recommendedVideoFormatForHighResolutionFrameCapturing {
            info["high_resolution_still"] = formats([f])[0]
        }
        if let f = ARWorldTrackingConfiguration.recommendedVideoFormatFor4KResolution {
            info["world_4k"] = formats([f])[0]
        }
        BrainLog.event("probe_arkit", info)
    }

    // MARK: 3: live multi-cam tries

    struct Want {
        let position: AVCaptureDevice.Position
        let type: AVCaptureDevice.DeviceType
        let depth: Bool
        init(_ position: AVCaptureDevice.Position, _ type: AVCaptureDevice.DeviceType, _ depth: Bool) {
            self.position = position; self.type = type; self.depth = depth
        }
    }

    private func multicam(_ label: String, _ wants: [Want]) async {
        lock.lock(); counts = [:]; sizes = [:]; lock.unlock()
        let session = AVCaptureMultiCamSession()
        var outputs: [(String, AVCaptureOutput)] = []
        var chosen: [String] = []
        var failed: String?
        session.beginConfiguration()
        for want in wants {
            guard let device = AVCaptureDevice.default(want.type, for: .video, position: want.position) else {
                failed = "no such camera"; break
            }
            let tag = Self.name(device)
            do {
                let input = try AVCaptureDeviceInput(device: device)
                guard session.canAddInput(input) else { failed = "cannot add \(tag)"; break }
                session.addInputWithNoConnections(input)
                // smallest multi-cam format at least 640 wide (with depth if wanted)
                let usable = device.formats.filter {
                    $0.isMultiCamSupported && Self.size($0).width >= 640
                        && (!want.depth || !$0.supportedDepthDataFormats.isEmpty)
                }
                guard let format = usable.min(by: { Self.size($0).width < Self.size($1).width }) else {
                    failed = "\(tag): no multi-cam format" + (want.depth ? " that has depth" : ""); break
                }
                try device.lockForConfiguration()
                device.activeFormat = format
                if want.depth, let df = format.supportedDepthDataFormats.max(by: {
                    CMVideoFormatDescriptionGetDimensions($0.formatDescription).width
                        < CMVideoFormatDescriptionGetDimensions($1.formatDescription).width
                }) {
                    device.activeDepthDataFormat = df
                }
                device.unlockForConfiguration()
                chosen.append("\(tag) \(Self.text(Self.size(format)))")
                guard let port = input.ports(for: .video, sourceDeviceType: device.deviceType,
                                             sourceDevicePosition: device.position).first else {
                    failed = "\(tag): no picture port"; break
                }
                let video = AVCaptureVideoDataOutput()
                video.setSampleBufferDelegate(self, queue: queue)
                guard session.canAddOutput(video) else { failed = "\(tag): cannot add picture output"; break }
                session.addOutputWithNoConnections(video)
                let link = AVCaptureConnection(inputPorts: [port], output: video)
                guard session.canAddConnection(link) else { failed = "\(tag): cannot connect picture"; break }
                session.addConnection(link)
                outputs.append(("\(tag) picture", video))
                if want.depth {
                    guard let depthPort = input.ports(for: .depthData, sourceDeviceType: device.deviceType,
                                                      sourceDevicePosition: device.position).first else {
                        failed = "\(tag): no depth port"; break
                    }
                    let depth = AVCaptureDepthDataOutput()
                    depth.isFilteringEnabled = false
                    depth.setDelegate(self, callbackQueue: queue)
                    guard session.canAddOutput(depth) else { failed = "\(tag): cannot add depth output"; break }
                    session.addOutputWithNoConnections(depth)
                    let depthLink = AVCaptureConnection(inputPorts: [depthPort], output: depth)
                    guard session.canAddConnection(depthLink) else { failed = "\(tag): cannot connect depth"; break }
                    session.addConnection(depthLink)
                    outputs.append(("\(tag) depth", depth))
                }
            } catch {
                failed = "\(tag): \(error.localizedDescription)"; break
            }
        }
        session.commitConfiguration()
        var result: [String: Any] = ["test": label, "formats": chosen, "hardware_cost": session.hardwareCost]
        if let failed {
            result["failed"] = failed
        } else {
            session.startRunning()
            try? await Task.sleep(for: .seconds(4))
            result["running"] = session.isRunning
            result["system_pressure_cost"] = session.systemPressureCost
            lock.lock()
            var arrived: [String: Any] = [:]
            for (tag, output) in outputs {
                let id = ObjectIdentifier(output)
                arrived[tag] = "\(counts[id] ?? 0) in 4 s, \(sizes[id] ?? "-")"
            }
            lock.unlock()
            result["arrived"] = arrived
            session.stopRunning()
        }
        BrainLog.event("probe_multicam", result)
        try? await Task.sleep(for: .seconds(1))
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        lock.lock(); defer { lock.unlock() }
        let id = ObjectIdentifier(output)
        counts[id, default: 0] += 1
        if sizes[id] == nil, let image = CMSampleBufferGetImageBuffer(sampleBuffer) {
            sizes[id] = "\(CVPixelBufferGetWidth(image))x\(CVPixelBufferGetHeight(image))"
        }
    }

    func depthDataOutput(_ output: AVCaptureDepthDataOutput, didOutput depthData: AVDepthData,
                         timestamp: CMTime, connection: AVCaptureConnection) {
        lock.lock(); defer { lock.unlock() }
        let id = ObjectIdentifier(output)
        counts[id, default: 0] += 1
        if sizes[id] == nil {
            let map = depthData.depthDataMap
            let kind = [kCVPixelFormatType_DepthFloat16, kCVPixelFormatType_DepthFloat32].contains(depthData.depthDataType)
                ? "distance" : "disparity"
            sizes[id] = "\(CVPixelBufferGetWidth(map))x\(CVPixelBufferGetHeight(map)) \(kind), accuracy "
                + (depthData.depthDataAccuracy == .absolute ? "absolute" : "relative")
        }
    }

    // MARK: 4: ARKit

    private func arkit(_ label: String, _ config: ARConfiguration) async {
        lock.lock(); ar = ["frames": 0, "with_lidar_depth": 0, "with_front_depth": 0, "most_faces": 0]; lock.unlock()
        let session = ARSession()
        session.delegate = self
        session.delegateQueue = queue
        session.run(config)
        try? await Task.sleep(for: .seconds(5))
        session.pause()
        lock.lock()
        var result = ar
        lock.unlock()
        result["test"] = label
        BrainLog.event("probe_arkit_run", result)
        try? await Task.sleep(for: .seconds(1))
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        lock.lock(); defer { lock.unlock() }
        ar["frames"] = (ar["frames"] as? Int ?? 0) + 1
        if let depth = frame.sceneDepth {
            ar["with_lidar_depth"] = (ar["with_lidar_depth"] as? Int ?? 0) + 1
            ar["lidar_depth_size"] = "\(CVPixelBufferGetWidth(depth.depthMap))x\(CVPixelBufferGetHeight(depth.depthMap))"
        }
        if let depth = frame.capturedDepthData {
            ar["with_front_depth"] = (ar["with_front_depth"] as? Int ?? 0) + 1
            ar["front_depth_size"] = "\(CVPixelBufferGetWidth(depth.depthDataMap))x\(CVPixelBufferGetHeight(depth.depthDataMap))"
            ar["front_depth_accuracy"] = depth.depthDataAccuracy == .absolute ? "absolute" : "relative"
        }
        let faces = frame.anchors.filter { $0 is ARFaceAnchor }.count
        ar["most_faces"] = max(ar["most_faces"] as? Int ?? 0, faces)
        let w = Float(frame.camera.imageResolution.width), h = Float(frame.camera.imageResolution.height)
        let k = frame.camera.intrinsics
        ar["picture"] = "\(Int(w))x\(Int(h))"
        ar["view_angle_deg"] = [2 * atan(w / (2 * k[0][0])) * 180 / .pi, 2 * atan(h / (2 * k[1][1])) * 180 / .pi]
        ar["tracking"] = "\(frame.camera.trackingState)"
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        lock.lock(); defer { lock.unlock() }
        ar["error"] = error.localizedDescription
    }
}
