// The pet looks at you: the front camera finds your face about 10 times a second
// (Apple's Vision framework, on the phone) and the eyes on the screen turn towards it.
//
// BRAIN_PET_LOOK=0 switches it off. BRAIN_PET_LOOK_FLIP=1 swaps left and right.

import AVFoundation
import CoreImage
import Vision

final class PetEyes: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private var session: AVCaptureSession = AVCaptureSession()
    private let queue = DispatchQueue(label: "robotbrain.peteyes")
    private var lastLook = Date.distantPast
    private let flip = BrainLog.setting("BRAIN_PET_LOOK_FLIP") != nil
    /// Called on the main thread: where the face is, -1...1 across (left to right as
    /// seen by a person looking at the screen) and -1...1 down, and how tall it is
    /// (part of the picture height; bigger = closer). nil = no face in this picture.
    var onFace: ((x: Double, y: Double, size: Double)?, _ ms: Int) -> Void = { _, _ in }

    // Both cameras at once (2026-12-06): the front one finds the face as before; the newest picture of
    // each is kept so the brain on the Mac can be shown what the pet sees. BRAIN_PET_BACK=0 = front only.
    private var backOutput: AVCaptureVideoDataOutput?
    private var newest: [String: CVPixelBuffer] = [:]
    private let lock = NSLock()
    private let drawer = CIContext()
    private(set) var cameras = "none"
    /// The gate looks at every back-camera frame (set before `start`). See PetGate.swift.
    var gate: PetGate?
    /// Tells how far each camera's picture must be turned to stand upright, however the phone is held.
    private var upright: [String: AVCaptureDevice.RotationCoordinator] = [:]

    /// Starts the cameras. False if there is none or it is not allowed.
    func start() async -> Bool {
        guard await AVCaptureDevice.requestAccess(for: .video) else { return false }
        if BrainLog.setting("BRAIN_PET_BACK") != "0", AVCaptureMultiCamSession.isMultiCamSupported, startBoth() {
            cameras = "front+back"
            return true
        }
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front),
              let input = try? AVCaptureDeviceInput(device: camera) else { return false }
        session = AVCaptureSession()
        session.beginConfiguration()
        session.automaticallyConfiguresApplicationAudioSession = false   // leave the pet's sound alone
        session.sessionPreset = .vga640x480                              // small pictures: enough for a face, little heat
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddInput(input), session.canAddOutput(output) else {
            session.commitConfiguration()
            return false
        }
        session.addInput(input)
        session.addOutput(output)
        session.commitConfiguration()
        queue.async { self.session.startRunning() }
        cameras = "front"
        return true
    }

    /// Front + back wide camera in one session (measured load 0.54 of 1 on 2026-12-05).
    private func startBoth() -> Bool {
        let both = AVCaptureMultiCamSession()
        both.beginConfiguration()
        var committed = false
        defer { if !committed { both.commitConfiguration() } }
        for position in [AVCaptureDevice.Position.front, .back] {
            guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position),
                  let input = try? AVCaptureDeviceInput(device: device), both.canAddInput(input) else { return false }
            both.addInputWithNoConnections(input)
            // smallest two-camera picture size that is at least 640 wide: enough for a face and for the Mac's model
            func width(_ f: AVCaptureDevice.Format) -> Int32 { CMVideoFormatDescriptionGetDimensions(f.formatDescription).width }
            guard let format = device.formats.filter({ $0.isMultiCamSupported && width($0) >= 640 }).min(by: { width($0) < width($1) }),
                  (try? device.lockForConfiguration()) != nil else { return false }
            device.activeFormat = format
            device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 15)       // 15 pictures a second is plenty
            device.unlockForConfiguration()
            guard let port = input.ports(for: .video, sourceDeviceType: device.deviceType, sourceDevicePosition: position).first else { return false }
            let output = AVCaptureVideoDataOutput()
            output.alwaysDiscardsLateVideoFrames = true
            output.setSampleBufferDelegate(self, queue: queue)
            guard both.canAddOutput(output) else { return false }
            both.addOutputWithNoConnections(output)
            let link = AVCaptureConnection(inputPorts: [port], output: output)
            guard both.canAddConnection(link) else { return false }
            both.addConnection(link)
            if position == .back { backOutput = output }
            upright[position == .back ? "back" : "front"] = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: nil)
        }
        both.commitConfiguration()           // must be closed before the cameras start (starting inside it crashes)
        committed = true
        session = both
        queue.async { both.startRunning() }
        return true
    }

    /// The newest picture of one camera ("back" or "front") as an upright JPEG, long side `side` pixels.
    func picture(_ name: String, side: CGFloat = 448) -> Data? {
        lock.lock()
        let pixels = newest[name]
        lock.unlock()
        guard let pixels else { return nil }
        // the sensor's picture lies on its side; the turn needed depends on how the phone is held (0, 90, 180, 270 degrees)
        let turn = Int((upright[name]?.videoRotationAngleForHorizonLevelCapture ?? 90).rounded())
        let way: CGImagePropertyOrientation = turn == 0 ? .up : turn == 180 ? .down : turn == 270 ? .left : .right
        var image = CIImage(cvPixelBuffer: pixels).oriented(way)
        let scale = side / max(image.extent.width, image.extent.height)
        image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        return drawer.jpegRepresentation(of: image, colorSpace: CGColorSpaceCreateDeviceRGB(),
                                         options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.7])
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pixels = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let back = output === backOutput
        lock.lock()
        newest[back ? "back" : "front"] = pixels
        lock.unlock()
        if back { gate?.feed(pixels) }
        guard !back, Date().timeIntervalSince(lastLook) >= 0.1 else { return }
        lastLook = Date()
        let start = Date()
        let request = VNDetectFaceRectanglesRequest()
        // The camera's picture lies on its side; ".leftMirrored" turns it upright as a mirror image.
        try? VNImageRequestHandler(cvPixelBuffer: pixels, orientation: .leftMirrored).perform([request])
        let ms = Int(Date().timeIntervalSince(start) * 1000)
        let biggest = request.results?.max { $0.boundingBox.height < $1.boundingBox.height }
        var face: (x: Double, y: Double, size: Double)?
        if let box = biggest?.boundingBox {
            let x = (box.midX - 0.5) * 2 * (flip ? -1 : 1)
            face = (x, (0.5 - box.midY) * 2, box.height)        // Vision counts up from the bottom
        }
        DispatchQueue.main.async { self.onFace(face, ms) }
    }
}
