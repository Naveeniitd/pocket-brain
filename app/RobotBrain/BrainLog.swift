//
// BrainLog: structured event log for the robot brain.
//
// Every event is one line of JSON. It goes to two places:
//  1. stdout, prefixed with "BRAIN ", which the Mac reads over the cable when
//     the app is launched with `devicectl ... launch --console` (tools/run.sh).
//  2. a .jsonl file in the app's Documents folder, for runs without the cable
//     (tools/pull-logs.sh copies these to the Mac).
//
// Each event carries the phone's thermal state and free memory, because both
// change model speed.
//

import CoreImage
import Foundation
import os
import UIKit

enum BrainLog {

    private static let queue = DispatchQueue(label: "robotbrain.log")
    private static let started = Date()
    private static var sequence = 0
    private static var observers: [NSObjectProtocol] = []

    private static let timestamp: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return f
    }()

    /// One file per app launch: Documents/logs/brainlog-20261204-201500.jsonl
    private static let fileHandle: FileHandle? = {
        let name = DateFormatter()
        name.dateFormat = "yyyyMMdd-HHmmss"
        guard
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
        else { return nil }
        let folder = docs.appendingPathComponent("logs")
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appendingPathComponent("brainlog-\(name.string(from: started)).jsonl")
        FileManager.default.createFile(atPath: url.path, contents: nil)
        return try? FileHandle(forWritingTo: url)
    }()

    static var thermal: String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    /// Memory this app may still allocate before iOS kills it, in MB.
    static var freeMemoryMB: Int {
        Int(os_proc_available_memory() / (1024 * 1024))
    }

    /// Call once at launch. Logs device facts and starts watching for heat,
    /// memory warnings and power-mode changes.
    static func start() {
        // stdout is block-buffered when it is not a terminal; make it line-buffered
        // so each event reaches the Mac immediately.
        setvbuf(stdout, nil, _IOLBF, 0)

        var system = utsname()
        uname(&system)
        let machine = withUnsafeBytes(of: &system.machine) { raw in
            String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
        let info = Bundle.main.infoDictionary
        event(
            "app_start",
            [
                "device": machine,
                "os": ProcessInfo.processInfo.operatingSystemVersionString,
                "app_version": info?["CFBundleShortVersionString"] as? String ?? "?",
                "build": info?["CFBundleVersion"] as? String ?? "?",
                "ram_mb": Int(ProcessInfo.processInfo.physicalMemory / (1024 * 1024)),
                "low_power": ProcessInfo.processInfo.isLowPowerModeEnabled,
            ])

        let center = NotificationCenter.default
        observers.append(
            center.addObserver(
                forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: nil
            ) { _ in event("thermal_change", [:]) })
        observers.append(
            center.addObserver(
                forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: nil
            ) { _ in event("memory_warning", [:]) })
        observers.append(
            center.addObserver(
                forName: .NSProcessInfoPowerStateDidChange, object: nil, queue: nil
            ) { _ in
                event("power_mode", ["low_power": ProcessInfo.processInfo.isLowPowerModeEnabled])
            })
    }

    /// Experiment settings passed from the Mac at launch:
    /// `tools/run.sh --env BRAIN_VISION_UNITS=ane`. Nil when not set.
    static func setting(_ name: String) -> String? {
        ProcessInfo.processInfo.environment[name]
    }

    // MARK: saved frames ("what did the robot see?")

    private static let imageContext = CIContext()
    private static let framesFolder: URL? = {
        let name = DateFormatter()
        name.dateFormat = "yyyyMMdd-HHmmss"
        guard
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
        else { return nil }
        let url = docs.appendingPathComponent("logs/frames-\(name.string(from: started))")
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    /// With BRAIN_SAVE_FRAMES set, save a small JPEG of the image the model
    /// was given and return its file name (to put in the log event).
    /// tools/pull-logs.sh copies the frames to the Mac.
    static func saveFrame(_ image: CIImage?, index: Int) -> String {
        guard setting("BRAIN_SAVE_FRAMES") != nil, let image, let framesFolder else { return "" }
        // BRAIN_SAVE_WIDTH: width of the saved picture in pixels (320 unless set; the Mac-brain pointing test uses 504)
        let width = CGFloat(Double(setting("BRAIN_SAVE_WIDTH") ?? "") ?? 320)
        let scale = width / max(image.extent.width, 1)
        let small = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let name = String(format: "f-%04d.jpg", index)
        guard
            let data = imageContext.jpegRepresentation(
                of: small, colorSpace: CGColorSpaceCreateDeviceRGB())
        else { return "" }
        try? data.write(to: framesFolder.appendingPathComponent(name))
        return "\(framesFolder.lastPathComponent)/\(name)"
    }

    /// Wait until everything logged so far has been written out.
    static func flush() {
        queue.sync {}
        fflush(stdout)
    }

    /// Log one event. `fields` values must be JSON types (String, numbers, Bool).
    static func event(_ name: String, _ fields: [String: Any]) {
        let now = Date()
        let thermalNow = thermal
        let memoryNow = freeMemoryMB
        queue.async {
            sequence += 1
            var record = fields
            record["event"] = name
            record["seq"] = sequence
            record["t"] = timestamp.string(from: now)
            record["uptime_s"] = (now.timeIntervalSince(started) * 1000).rounded() / 1000
            record["thermal"] = thermalNow
            record["mem_free_mb"] = memoryNow

            let safe = jsonSafe(record)
            guard
                JSONSerialization.isValidJSONObject(safe),
                let data = try? JSONSerialization.data(
                    withJSONObject: safe, options: [.sortedKeys]),
                let line = String(data: data, encoding: .utf8)
            else { return }

            print("BRAIN \(line)")
            if let fileHandle {
                fileHandle.write(Data((line + "\n").utf8))
            }
        }
    }

    /// JSONSerialization RAISES an Objective-C exception on NaN or infinity: the app aborts and `try?` cannot catch it
    /// (e.g. a keyframe's meta.json in a long open scan). Every JSON write goes through this: such numbers become null.
    static func jsonSafe(_ value: Any) -> Any {
        switch value {
        case let d as Double: return d.isFinite ? d : NSNull()
        case let f as Float: return f.isFinite ? f : NSNull()
        case let g as CGFloat: return g.isFinite ? g : NSNull()
        case let a as [Any]: return a.map(jsonSafe)
        case let m as [String: Any]: return m.mapValues(jsonSafe)
        default: return value
        }
    }
}
