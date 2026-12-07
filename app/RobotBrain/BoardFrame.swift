// The byte frames between the phone and the motor board. The same format as firmware/board/link.h:
// A5, type, length, payload (0-32 bytes), check byte (CRC-8, polynomial 0x07, over type, length and payload).
// Checked against the board's C code by tools/board/check_frames.sh.

import Foundation

enum BoardFrame {
    static let start: UInt8 = 0xA5
    static let maxPayload = 32
    static let drive: UInt8 = 0x01, servos: UInt8 = 0x02, stop: UInt8 = 0x03, alive: UInt8 = 0x04, ping: UInt8 = 0x05
    static let status: UInt8 = 0x81, pong: UInt8 = 0x82
    // Bluetooth LE identifiers (firmware/board/link.h)
    static let service = "CD7E7BF8-ED38-457B-A032-EE2551225EB5"
    static let command = "C43E1F3A-D47B-44B4-80E0-6A5C464FD6D6"
    static let statusCharacteristic = "A1FB5314-9211-4E28-820A-12ED8E50EBF5"

    static func crc(_ crc: UInt8, _ byte: UInt8) -> UInt8 {
        var c = crc ^ byte
        for _ in 0..<8 { c = (c & 0x80) != 0 ? (c << 1) ^ 0x07 : c << 1 }
        return c
    }

    static func make(_ type: UInt8, _ payload: [UInt8] = []) -> Data {
        precondition(payload.count <= maxPayload)
        var c = crc(crc(0, type), UInt8(payload.count))
        for b in payload { c = crc(c, b) }
        return Data([start, type, UInt8(payload.count)] + payload + [c])
    }

    static func word(_ value: Int) -> [UInt8] {
        let v = UInt16(truncatingIfNeeded: value)
        return [UInt8(v & 0xFF), UInt8(v >> 8)]
    }

    /// Wheel speeds in mm/s at the rim, forward positive.
    static func drive(left: Int, right: Int) -> Data { make(drive, word(left) + word(right)) }

    /// Servo goals: (index in the board's servo table, position in steps).
    static func servos(speed: Int, goals: [(Int, Int)]) -> Data {
        make(servos, word(speed) + goals.flatMap { [UInt8($0.0)] + word($0.1) })
    }

    static func ping(_ sequence: Int) -> Data { make(ping, word(sequence)) }

    /// What the board reports every 100 ms.
    struct Status {
        let reasons: UInt8          // bits: 1, 2 front edge left/right; 4, 8 rear edge left/right; 16 link lost
        let servosMissing: Int
        let left: Int, right: Int   // what went to the wheels, mm/s
        let sensors: [Int]          // the four look-down distances, mm
        let framesGood: Int, framesBad: Int

        init?(_ payload: [UInt8]) {
            guard payload.count == 18 else { return nil }
            func w(_ i: Int) -> Int { Int(payload[i]) | Int(payload[i + 1]) << 8 }
            func s(_ i: Int) -> Int { Int(Int16(truncatingIfNeeded: w(i))) }
            reasons = payload[0]; servosMissing = Int(payload[1])
            left = s(2); right = s(4)
            sensors = (0..<4).map { w(6 + 2 * $0) }
            framesGood = w(14); framesBad = w(16)
        }
    }

    /// Takes bytes as they arrive and hands out whole frames with a correct check byte. Damaged frames are counted and dropped.
    struct Parser {
        private var state = 0, type: UInt8 = 0, length = 0, sum: UInt8 = 0
        private var payload: [UInt8] = []
        private(set) var good = 0, bad = 0

        mutating func take(_ byte: UInt8) -> (type: UInt8, payload: [UInt8])? {
            switch state {
            case 0:
                if byte == BoardFrame.start { state = 1 }
            case 1:
                type = byte; sum = BoardFrame.crc(0, byte); state = 2
            case 2:
                if Int(byte) > BoardFrame.maxPayload { bad += 1; state = 0; break }
                length = Int(byte); payload = []; sum = BoardFrame.crc(sum, byte); state = length > 0 ? 3 : 4
            case 3:
                payload.append(byte); sum = BoardFrame.crc(sum, byte)
                if payload.count == length { state = 4 }
            default:
                state = 0
                if byte != sum { bad += 1; break }
                good += 1
                return (type, payload)
            }
            return nil
        }
    }
}
