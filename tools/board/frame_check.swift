// Reads test lines made from the board's C code and checks the phone's frame code (BoardFrame.swift) against them.
// Line "make <type> <payload hex or -> <frame hex>": BoardFrame.make must give exactly that frame.
// Line "parse <bytes hex> <accepted count> <dropped count> <payload hex of every accepted frame, joined>": the parser must agree.
import Foundation

func bytes(_ hex: String) -> [UInt8] {
    hex == "-" ? [] : stride(from: 0, to: hex.count, by: 2).map { i in
        UInt8(hex[hex.index(hex.startIndex, offsetBy: i)..<hex.index(hex.startIndex, offsetBy: i + 2)], radix: 16)! }
}

@main
struct Check {
    static func main() {
        var made = 0, madeWrong = 0, parsed = 0, parsedWrong = 0
        while let line = readLine() {
            let p = line.split(separator: " ").map(String.init)
            if p[0] == "make" {
                made += 1
                if [UInt8](BoardFrame.make(UInt8(p[1])!, bytes(p[2]))) != bytes(p[3]) { madeWrong += 1 }
            } else if p[0] == "parse" {
                parsed += 1
                var parser = BoardFrame.Parser(), got: [UInt8] = []
                for b in bytes(p[1]) { if let f = parser.take(b) { got += [f.type] + f.payload } }
                if parser.good != Int(p[2])! || parser.bad != Int(p[3])! || got != bytes(p[4]) { parsedWrong += 1 }
            }
        }
        let s = BoardFrame.Status([2, 0, 0x9C, 0xFF, 100, 0, 20, 0, 60, 0, 20, 0, 0xFF, 0xFF, 7, 0, 1, 0])!
        let statusOK = s.reasons == 2 && s.left == -100 && s.right == 100 && s.sensors == [20, 60, 20, 65535] && s.framesGood == 7 && s.framesBad == 1
        print("frames made: \(made - madeWrong) of \(made) equal to the board's C code; byte streams parsed: \(parsed - parsedWrong) of \(parsed) the same as the C parser; status decoding \(statusOK ? "right" : "WRONG")")
        exit(madeWrong == 0 && parsedWrong == 0 && statusOK && made > 0 && parsed > 0 ? 0 : 1)
    }
}
