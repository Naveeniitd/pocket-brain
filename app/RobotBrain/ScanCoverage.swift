// Coverage map for a room scan (world mode, scan setting): a top view of the room in 25 cm cells, each coloured by from how
// many directions its surfaces have been photographed. Splat quality needs every surface seen from several sides (E20/E21:
// the held-out views the walk never covered were the blurry ones), so the carrier walks until the map is green.
// At each photo the LiDAR depth of that moment is sampled (every 8th pixel, medium or high confidence, 0.2-4 m), each point is
// put into its floor cell, and the direction of the view ray in the floor plane (8 sectors of 45 degrees) is remembered.
import ARKit
import SwiftUI

final class ScanCoverage {
    static let cell: Float = 0.25                     // metres per cell
    static let window = 16                            // cells shown on each side of the phone (4 m)
    private var cells: [SIMD2<Int32>: UInt8] = [:]    // floor cell -> one bit per view direction (8 sectors)

    /// ARKit queue: add the surfaces visible in this frame's LiDAR depth.
    func add(_ frame: ARFrame) {
        guard let depth = frame.sceneDepth else { return }
        let map = depth.depthMap, conf = depth.confidenceMap
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        if let conf { CVPixelBufferLockBaseAddress(conf, .readOnly) }
        defer { if let conf { CVPixelBufferUnlockBaseAddress(conf, .readOnly) } }
        guard let base = CVPixelBufferGetBaseAddress(map) else { return }
        let w = CVPixelBufferGetWidth(map), h = CVPixelBufferGetHeight(map), row = CVPixelBufferGetBytesPerRow(map)
        let confBase = conf.flatMap { CVPixelBufferGetBaseAddress($0) }
        let confRow = conf.map { CVPixelBufferGetBytesPerRow($0) } ?? 0
        let K = frame.camera.intrinsics, res = frame.camera.imageResolution
        let sx = Float(w) / Float(res.width), sy = Float(h) / Float(res.height)
        let fx = K[0][0] * sx, fy = K[1][1] * sy, cx = K[2][0] * sx, cy = K[2][1] * sy
        let T = frame.camera.transform, eye = T.columns.3
        for v in stride(from: 4, to: h, by: 8) {
            let line = base.advanced(by: v * row).assumingMemoryBound(to: Float32.self)
            for u in stride(from: 4, to: w, by: 8) {
                let d = line[u]
                guard d.isFinite, d > 0.2, d < 4 else { continue }
                if let confBase, confBase.advanced(by: v * confRow).assumingMemoryBound(to: UInt8.self)[u] < 1 { continue }
                // ARKit camera: x right, y up, looks along -z (depth pixels count down from the top)
                let p = T * SIMD4<Float>((Float(u) - cx) / fx * d, -(Float(v) - cy) / fy * d, -d, 1)
                let key = SIMD2<Int32>(Int32((p.x / Self.cell).rounded(.down)), Int32((p.z / Self.cell).rounded(.down)))
                let a: Float = atan2(p.z - eye.z, p.x - eye.x)           // view ray direction in the floor plane
                let turns: Float = (a + Float.pi) / (2 * Float.pi)
                let sector = Int(turns * 8) & 7
                cells[key, default: 0] |= UInt8(1 << sector)
            }
        }
    }

    /// ARKit queue: the cells around the phone for the screen, and the share of seen cells with >= 3 directions.
    func snapshot(_ pose: simd_float4x4) -> Snapshot {
        let c = pose.columns.3
        let me = SIMD2<Int32>(Int32((c.x / Self.cell).rounded(.down)), Int32((c.z / Self.cell).rounded(.down)))
        var shown: [Snapshot.Cell] = []
        var good = 0
        for (k, bits) in cells {
            let n = bits.nonzeroBitCount
            if n >= 3 { good += 1 }
            let dx = Int(k.x - me.x), dz = Int(k.y - me.y)
            if abs(dx) <= Self.window, abs(dz) <= Self.window { shown.append(.init(dx: dx, dz: dz, directions: n)) }
        }
        let f = -pose.columns.2                                          // where the camera looks
        return Snapshot(cells: shown, forwardAngle: atan2(f.z, f.x), covered: cells.isEmpty ? 0 : Double(good) / Double(cells.count),
                        seen: cells.count)
    }

    struct Snapshot {
        struct Cell { let dx: Int, dz: Int, directions: Int }
        var cells: [Cell] = []
        var forwardAngle: Float = 0                                      // radians, in the top view (x right, z down)
        var covered: Double = 0
        var seen = 0
    }
}

/// The map on the screen: phone in the middle, where it looks = up; red = seen from 1 direction, yellow 2, green 3 or more
/// (= covered). A wall can only be seen from its front half (4-5 sectors at most, tools/world/test_scan_coverage.py), so 3 is the line.
struct ScanCoverageMap: View {
    let snap: ScanCoverage.Snapshot
    var body: some View {
        VStack(spacing: 4) {
            Canvas { ctx, size in
                let n = CGFloat(2 * ScanCoverage.window + 1), s = min(size.width, size.height) / n
                ctx.translateBy(x: size.width / 2, y: size.height / 2)
                var turned = ctx
                turned.rotate(by: .radians(Double(-Float.pi / 2 - snap.forwardAngle)))
                for c in snap.cells {
                    let colour: Color = c.directions >= 3 ? .green : c.directions == 2 ? .yellow : .red
                    let r = CGRect(x: (CGFloat(c.dx) - 0.5) * s, y: (CGFloat(c.dz) - 0.5) * s, width: s, height: s)
                    turned.fill(Path(r), with: .color(colour.opacity(0.75)))
                }
                var me = Path()
                me.move(to: CGPoint(x: 0, y: -s * 1.6)); me.addLine(to: CGPoint(x: s, y: s)); me.addLine(to: CGPoint(x: -s, y: s))
                me.closeSubpath()
                ctx.fill(me, with: .color(.white))
            }
            .frame(width: 200, height: 200)
            .background(Color.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
            Text("covered \(Int(snap.covered * 100)) %  (red: walk around it)")
                .font(.system(size: 15, weight: .semibold)).foregroundStyle(.white)
                .padding(.horizontal, 8).padding(.vertical, 3).background(Color.black.opacity(0.55), in: Capsule())
        }
    }
}
