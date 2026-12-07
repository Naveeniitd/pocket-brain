// The phone's Bluetooth LE link to the motor board, and a test mode for it.
//
// BRAIN_BOARD=<seconds>: find the board, connect, send a drive command 20 times a second (4 s forward, 4 s backward) and a ping 5 times a second,
// stay silent for 1 s in the middle, log what comes back, then quit. Events: board_link, board_ping, board_status, board_summary.
// A write without response is not guaranteed by Core Bluetooth and has no callback, so every frame is safe to lose:
// commands are repeated, and the board stops the wheels by itself when they stop coming.

import CoreBluetooth
import SwiftUI

final class BoardLink: NSObject, ObservableObject, CBCentralManagerDelegate, CBPeripheralDelegate {
    @Published var state = "starting"
    var onFrame: ((UInt8, [UInt8]) -> Void)?
    var onReady: (() -> Void)?
    private(set) var sent = 0, notSent = 0, connects = 0
    private var central: CBCentralManager!
    private var board: CBPeripheral?
    private var command: CBCharacteristic?
    private var parser = BoardFrame.Parser()
    private let began = Date()
    private let serviceID = CBUUID(string: BoardFrame.service)
    private let commandID = CBUUID(string: BoardFrame.command)
    private let statusID = CBUUID(string: BoardFrame.statusCharacteristic)

    override init() {
        super.init()
        central = CBCentralManager(delegate: self, queue: .main)
    }

    var framesGood: Int { parser.good }
    var framesBad: Int { parser.bad }
    var ready: Bool { command != nil && board?.state == .connected }

    /// Sends one frame if the link can take it now; otherwise the frame is dropped and counted (the next one replaces it).
    @discardableResult
    func send(_ frame: Data) -> Bool {
        guard let board, let command, board.state == .connected, board.canSendWriteWithoutResponse else { notSent += 1; return false }
        board.writeValue(frame, for: command, type: .withoutResponse)
        sent += 1
        return true
    }

    private func note(_ text: String, _ more: [String: Any] = [:]) {
        state = text
        var fields: [String: Any] = ["state": text, "t_ms": Int(Date().timeIntervalSince(began) * 1000)]
        more.forEach { fields[$0.key] = $0.value }
        BrainLog.event("board_link", fields)
    }

    private func scan() {
        command = nil
        central.scanForPeripherals(withServices: [serviceID])
        note("scanning")
    }

    func centralManagerDidUpdateState(_ central: CBCentralManager) {
        switch central.state {
        case .poweredOn: scan()
        case .unauthorized: note("bluetooth not allowed for this app")
        case .poweredOff: note("bluetooth is off")
        default: note("bluetooth state \(central.state.rawValue)")
        }
    }

    func centralManager(_ central: CBCentralManager, didDiscover peripheral: CBPeripheral, advertisementData: [String: Any], rssi RSSI: NSNumber) {
        board = peripheral                                   // keep it, or the connection is dropped
        central.stopScan()
        peripheral.delegate = self
        central.connect(peripheral)                          // never times out by itself (Apple); a new scan follows a failure
        note("found", ["rssi": RSSI.intValue])
    }

    func centralManager(_ central: CBCentralManager, didConnect peripheral: CBPeripheral) {
        connects += 1
        note("connected")
        peripheral.discoverServices([serviceID])
    }

    func centralManager(_ central: CBCentralManager, didFailToConnect peripheral: CBPeripheral, error: Error?) {
        note("connect failed", ["error": "\(String(describing: error))"])
        scan()
    }

    func centralManager(_ central: CBCentralManager, didDisconnectPeripheral peripheral: CBPeripheral, error: Error?) {
        note("disconnected", ["error": "\(String(describing: error))"])
        scan()
    }

    func peripheral(_ peripheral: CBPeripheral, didDiscoverServices error: Error?) {
        for service in peripheral.services ?? [] where service.uuid == serviceID {
            peripheral.discoverCharacteristics([commandID, statusID], for: service)
        }
    }

    func peripheral(_ peripheral: CBPeripheral, didDiscoverCharacteristicsFor service: CBService, error: Error?) {
        for c in service.characteristics ?? [] {
            if c.uuid == statusID { peripheral.setNotifyValue(true, for: c) }
            if c.uuid == commandID { command = c }
        }
        if command != nil {
            note("ready", ["max_write": peripheral.maximumWriteValueLength(for: .withoutResponse)])
            onReady?()
        }
    }

    func peripheral(_ peripheral: CBPeripheral, didUpdateValueFor characteristic: CBCharacteristic, error: Error?) {
        for byte in characteristic.value ?? Data() {
            if let frame = parser.take(byte) { onFrame?(frame.type, frame.payload) }
        }
    }
}

/// The test: a held drive command, pings, one staged silence.
struct BoardLinkScreen: View {
    let seconds: Double
    @StateObject private var link = BoardLink()
    @State private var line = ""

    var body: some View {
        VStack(spacing: 16) {
            Text("Board link test").font(.title2)
            Text(link.state)
            Text(line).font(.system(.body, design: .monospaced))
        }
        .task { await run() }
    }

    @MainActor
    func run() async {
        let began = Date()
        func now() -> Double { Date().timeIntervalSince(began) }
        var pingSent: [Int: Double] = [:], trips: [Double] = []
        var statuses = 0, linkLostSeen = 0, edgeSeen = 0, drives = 0, readyAt: Double? = nil, lastStatusLog = 0.0
        link.onReady = { if readyAt == nil { readyAt = now() } }
        link.onFrame = { type, payload in
            if type == BoardFrame.pong, payload.count == 2 {
                let seq = Int(payload[0]) | Int(payload[1]) << 8
                if let t = pingSent.removeValue(forKey: seq) {
                    let ms = (now() - t) * 1000
                    trips.append(ms)
                    BrainLog.event("board_ping", ["seq": seq, "ms": Int(ms.rounded())])
                }
            } else if type == BoardFrame.status, let s = BoardFrame.Status(payload) {
                statuses += 1
                if s.reasons & 16 != 0 { linkLostSeen += 1 }
                if s.reasons & 15 != 0 { edgeSeen += 1 }
                if now() - lastStatusLog >= 1 {
                    lastStatusLog = now()
                    BrainLog.event("board_status", ["reasons": Int(s.reasons), "left": s.left, "right": s.right, "sensors": s.sensors,
                                                    "board_good": s.framesGood, "board_bad": s.framesBad])
                    line = "wheels \(s.left) \(s.right) mm/s  reasons \(s.reasons)"
                }
            }
        }
        BrainLog.event("board_start", ["seconds": seconds])
        var tick = 0, seq = 0
        while now() < seconds + (readyAt ?? now()) && now() < seconds + 30 {      // the run starts when the link is ready
            if let r = readyAt {
                let t = now() - r
                let silent = t >= seconds / 2 && t < seconds / 2 + 1               // the staged silence
                if !silent {
                    let speed = Int(t / 4) % 2 == 0 ? 150 : -150                   // 4 s forward, 4 s backward: runs into both desk edges
                    var out = BoardFrame.drive(left: speed, right: speed)
                    let pinging = tick % 4 == 0
                    if pinging {                                                   // frames delimit themselves, so several go in ONE write:
                        seq = (seq + 1) & 0xFFFF                                   // a second write in the same instant is refused by Core Bluetooth
                        out += BoardFrame.ping(seq)
                    }
                    if link.send(out) {
                        drives += 1
                        if pinging { pingSent[seq] = now() }
                    }
                }
                tick += 1
            }
            try? await Task.sleep(for: .milliseconds(50))
        }
        link.send(BoardFrame.make(BoardFrame.stop))
        try? await Task.sleep(for: .milliseconds(300))
        let sorted = trips.sorted()
        func at(_ q: Double) -> Int { sorted.isEmpty ? -1 : Int(sorted[min(sorted.count - 1, Int(Double(sorted.count) * q))].rounded()) }
        BrainLog.event("board_summary", ["ready_after_s": readyAt ?? -1, "drive_frames_sent": drives, "frames_sent": link.sent,
                                         "frames_not_sent": link.notSent, "connects": link.connects, "status_frames": statuses,
                                         "status_with_link_lost": linkLostSeen, "status_with_edge": edgeSeen,
                                         "frames_from_board_good": link.framesGood, "frames_from_board_bad": link.framesBad,
                                         "pings_answered": trips.count, "pings_unanswered": pingSent.count,
                                         "trip_ms_median": at(0.5), "trip_ms_p95": at(0.95), "trip_ms_max": at(1.0)])
        BrainLog.event("bench_done", ["board": true])
        BrainLog.flush()
        exit(0)
    }
}
