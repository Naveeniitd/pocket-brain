// Four-channel spatial hearing for the live room (BRAIN_LIVE_EARS=foa; experiment E26).
// The built-in microphones of an iPhone 16 Pro give first-order ambisonics (FOA: omni W plus the front-back X, left-right Y and
// up-down Z dipoles; ACN order W Y Z X, SN3D) through AVCaptureSession: AVCaptureDeviceInput.multichannelAudioMode =
// .firstOrderAmbisonics (iOS 18) with two AVCaptureAudioDataOutputs whose spatialAudioChannelLayoutTag (iOS 26) asks one for FOA
// (HOA_ACN_SN3D | 4) and one for stereo (the only allowed pair, AVCaptureAudioDataOutput.h).
//   - FOA goes to the Mac as 16-bit samples at 16 kHz (48 kHz decimated 3:1 behind a windowed-sinc low-pass), where
//     sim/voice_dir.py finds the direction of each sentence and clap.
//   - Stereo, mixed to mono, feeds speech recognition and the sound classifier in place of the AVAudioEngine tap, so that one
//     owner of the microphones serves everything.
// Times are milliseconds since the live room began, from the buffers' presentation times (host clock).
import Accelerate
import AVFoundation
import QuartzCore

final class LiveFoa: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate, @unchecked Sendable {
    let session = AVCaptureSession()
    private let foaOut = AVCaptureAudioDataOutput()
    private let stereoOut = AVCaptureAudioDataOutput()
    private let queue = DispatchQueue(label: "live.foa")
    private let hostBegan: CFTimeInterval
    /// Mono audio for speech and the classifier, with the time of its first sample.
    var onMono: ((AVAudioPCMBuffer, Double) -> Void)?
    /// FOA as interleaved 16-bit W Y Z X at `rate`, with the time of its first sample.
    var onFoa: ((Data, Double, Int) -> Void)?
    private(set) var report: [String: Any] = [:]
    var firstBuffers: (([String: Any]) -> Void)?

    // queue only
    private var factor = 1
    private var taps: [Float] = []
    private var carry: [[Float]] = []
    private var outCount = 0
    private var streamT0Ms = 0.0
    private var nextPts = -1.0
    private var sawFoa = false, sawMono = false
    private(set) var foaBuffers = 0, monoBuffers = 0, gaps = 0
    private(set) var peak: Float = 0

    init(hostBegan: CFTimeInterval) { self.hostBegan = hostBegan }

    /// Configures and starts the capture session (blocking: call off the main thread). False with report["error"] if not.
    func start(autoSession: Bool) -> Bool {
        guard let mic = AVCaptureDevice.default(for: .audio) else { report["error"] = "no microphone"; return false }
        report["mic"] = mic.localizedName
        do {
            let input = try AVCaptureDeviceInput(device: mic)
            session.beginConfiguration()
            session.automaticallyConfiguresApplicationAudioSession = autoSession
            guard session.canAddInput(input) else {
                session.commitConfiguration(); report["error"] = "cannot add the microphone"; return false
            }
            session.addInput(input)
            let supported = input.isMultichannelAudioModeSupported(.firstOrderAmbisonics)
            report["foa_supported"] = supported
            guard supported else { session.commitConfiguration(); report["error"] = "FOA not supported"; return false }
            input.multichannelAudioMode = .firstOrderAmbisonics
            report["wind_removal_supported"] = input.isWindNoiseRemovalSupported
            if input.isWindNoiseRemovalSupported {
                report["wind_removal_default"] = input.isWindNoiseRemovalEnabled
                input.isWindNoiseRemovalEnabled = false             // keep the raw sound field
            }
            if #available(iOS 26.4, *) {
                report["audio_zoom_supported"] = input.isAudioZoomSupported
                if input.isAudioZoomSupported { input.isAudioZoomEnabled = false }
            }
            guard session.canAddOutput(foaOut) else { session.commitConfiguration(); report["error"] = "cannot add FOA output"; return false }
            session.addOutput(foaOut)
            guard session.canAddOutput(stereoOut) else { session.commitConfiguration(); report["error"] = "cannot add stereo output"; return false }
            session.addOutput(stereoOut)
            guard #available(iOS 26.0, *) else {
                session.commitConfiguration(); report["error"] = "FOA sample buffers need iOS 26"; return false
            }
            foaOut.spatialAudioChannelLayoutTag = kAudioChannelLayoutTag_HOA_ACN_SN3D | 4
            stereoOut.spatialAudioChannelLayoutTag = kAudioChannelLayoutTag_Stereo
            foaOut.setSampleBufferDelegate(self, queue: queue)
            stereoOut.setSampleBufferDelegate(self, queue: queue)
            session.commitConfiguration()
        } catch {
            report["error"] = "\(error)"
            return false
        }
        session.startRunning()
        report["running"] = session.isRunning
        return session.isRunning
    }

    func stop() { session.stopRunning() }

    func captureOutput(_ output: AVCaptureOutput, didOutput sb: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let (chans, rate) = LiveFoa.channels(sb) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sb).seconds
        let startMs = (pts - hostBegan) * 1000
        if output === stereoOut {
            monoBuffers += 1
            if !sawMono { sawMono = true; firstBuffers?(describe(sb, "stereo", pts)) }
            guard let fmt = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1),
                  let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(chans[0].count)) else { return }
            buf.frameLength = AVAudioFrameCount(chans[0].count)
            let dst = buf.floatChannelData![0]
            if chans.count >= 2 {
                var half: Float = 0.5
                vDSP_vadd(chans[0], 1, chans[1], 1, dst, 1, vDSP_Length(chans[0].count))
                vDSP_vsmul(dst, 1, &half, dst, 1, vDSP_Length(chans[0].count))
            } else {
                chans[0].withUnsafeBufferPointer { dst.update(from: $0.baseAddress!, count: chans[0].count) }
            }
            onMono?(buf, startMs)
            return
        }
        foaBuffers += 1
        if !sawFoa {
            sawFoa = true
            factor = (Int(rate) % 16000 == 0 && rate >= 16000) ? Int(rate) / 16000 : 1
            taps = factor > 1 ? LiveFoa.lowPass(cutoff: 7000 / rate, count: 49) : [1]
            carry = Array(repeating: [], count: chans.count)
            firstBuffers?(describe(sb, "foa", pts).merging(["decimate": factor]) { a, _ in a })
        }
        let n = chans[0].count
        if nextPts < 0 || abs(pts - nextPts) > 0.02 {                // first buffer or a gap: start the stream again
            if nextPts >= 0 { gaps += 1 }
            carry = Array(repeating: [], count: chans.count)
            outCount = 0
            streamT0Ms = startMs + Double(taps.count - 1) / 2 / rate * 1000
        }
        nextPts = pts + Double(n) / rate
        var outs: [[Float]] = []
        for c in 0..<chans.count {
            let x = carry[c] + chans[c]
            let P = taps.count
            guard x.count >= P else { carry[c] = x; outs.append([]); continue }
            let m = (x.count - P) / factor + 1
            var y = [Float](repeating: 0, count: m)
            vDSP_desamp(x, vDSP_Stride(factor), taps, &y, vDSP_Length(m), vDSP_Length(P))
            carry[c] = Array(x[(m * factor)...])
            outs.append(y)
        }
        let m = outs.map(\.count).min() ?? 0
        guard m > 0, outs.count >= 4 else { return }
        var pcm = [Int16](repeating: 0, count: m * 4)
        for i in 0..<m {
            for c in 0..<4 {
                let v = outs[c][i]
                peak = max(peak, abs(v))
                pcm[i * 4 + c] = Int16(max(-32767, min(32767, v * 32767)))
            }
        }
        let t0 = streamT0Ms + Double(outCount) / (rate / Double(factor)) * 1000
        outCount += m
        onFoa?(pcm.withUnsafeBufferPointer { Data(buffer: $0) }, t0, Int(rate) / factor)
    }

    private func describe(_ sb: CMSampleBuffer, _ name: String, _ pts: Double) -> [String: Any] {
        var row: [String: Any] = ["output": name, "pts_minus_now_ms": Int((pts - CACurrentMediaTime()) * 1000),
                                  "frames": CMSampleBufferGetNumSamples(sb)]
        if let fd = CMSampleBufferGetFormatDescription(sb), let a = CMAudioFormatDescriptionGetStreamBasicDescription(fd)?.pointee {
            row["rate"] = a.mSampleRate
            row["channels"] = a.mChannelsPerFrame
            row["bits"] = a.mBitsPerChannel
            row["float"] = a.mFormatFlags & kAudioFormatFlagIsFloat != 0
            row["interleaved"] = a.mFormatFlags & kAudioFormatFlagIsNonInterleaved == 0
            var size = 0
            if let layout = CMAudioFormatDescriptionGetChannelLayout(fd, sizeOut: &size) {
                row["layout_tag"] = layout.pointee.mChannelLayoutTag
                row["layout_is_hoa_acn_sn3d"] = layout.pointee.mChannelLayoutTag & 0xFFFF_0000 == kAudioChannelLayoutTag_HOA_ACN_SN3D
            }
        }
        return row
    }

    /// The sample buffer's audio, one Float array per channel (-1...1), and its sample rate.
    static func channels(_ sb: CMSampleBuffer) -> ([[Float]], Double)? {
        guard let fd = CMSampleBufferGetFormatDescription(sb),
              let a = CMAudioFormatDescriptionGetStreamBasicDescription(fd)?.pointee,
              a.mFormatID == kAudioFormatLinearPCM else { return nil }
        let frames = CMSampleBufferGetNumSamples(sb)
        guard frames > 0 else { return nil }
        let flags = kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment
        var needed = 0
        CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(sb, bufferListSizeNeededOut: &needed, bufferListOut: nil,
            bufferListSize: 0, blockBufferAllocator: nil, blockBufferMemoryAllocator: nil, flags: flags, blockBufferOut: nil)
        guard needed > 0 else { return nil }
        let raw = UnsafeMutableRawPointer.allocate(byteCount: needed, alignment: 16)
        defer { raw.deallocate() }
        let abl = raw.bindMemory(to: AudioBufferList.self, capacity: 1)
        var block: CMBlockBuffer?
        guard CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(sb, bufferListSizeNeededOut: nil, bufferListOut: abl,
            bufferListSize: needed, blockBufferAllocator: nil, blockBufferMemoryAllocator: nil, flags: flags,
            blockBufferOut: &block) == noErr else { return nil }
        let list = UnsafeMutableAudioBufferListPointer(abl)
        let nch = Int(a.mChannelsPerFrame)
        let isFloat = a.mFormatFlags & kAudioFormatFlagIsFloat != 0
        let split = a.mFormatFlags & kAudioFormatFlagIsNonInterleaved != 0
        let bits = Int(a.mBitsPerChannel)
        var out: [[Float]] = []
        for c in 0..<nch {
            let buf = split ? list[min(c, list.count - 1)] : list[0]
            let step = split ? 1 : nch, off = split ? 0 : c
            var ch = [Float](repeating: 0, count: frames)
            if let base = buf.mData {
                if isFloat && bits == 32 {
                    let p = base.assumingMemoryBound(to: Float.self)
                    for i in 0..<frames { ch[i] = p[i * step + off] }
                } else if bits == 16 {
                    let p = base.assumingMemoryBound(to: Int16.self)
                    for i in 0..<frames { ch[i] = Float(p[i * step + off]) / 32768 }
                } else if bits == 32 {
                    let p = base.assumingMemoryBound(to: Int32.self)
                    for i in 0..<frames { ch[i] = Float(p[i * step + off]) / 2_147_483_648 }
                }
            }
            out.append(ch)
        }
        return (out, a.mSampleRate)
    }

    /// Windowed-sinc low-pass (Hamming), cutoff in cycles per sample, gains summing to 1.
    static func lowPass(cutoff: Double, count: Int) -> [Float] {
        let m = Double(count - 1) / 2
        var h = (0..<count).map { i -> Double in
            let x = Double(i) - m
            let s = x == 0 ? 2 * cutoff : sin(2 * .pi * cutoff * x) / (.pi * x)
            return s * (0.54 - 0.46 * cos(2 * .pi * Double(i) / Double(count - 1)))
        }
        let sum = h.reduce(0, +)
        h = h.map { $0 / sum }
        return h.map(Float.init)
    }
}
