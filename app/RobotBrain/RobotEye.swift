// The robot's eye, the way the product will use it: one picture of what is in front of the robot, the name of a
// thing, and two brains that each answer with a point in that picture.
//   phone brain: the small vision model on the phone (FastVLMModel.ask)
//   Mac brain:   the picture goes over Wi-Fi to tools/pet/brain_server.py (/point), which asks the Mac's model
// The screen shows the picture with both points drawn in (red = phone, blue = Mac) and the times.
//
// Where the picture comes from:
//   BRAIN_EYE_SET=<name>   test pictures put on the phone by tools/push-eye.sh, in Documents/eye/<name>/ with a
//                          set.json: [{"id": "00", "picture": "00.jpg", "query": "the pen"}, ...]. Each picture is
//                          exactly what the robot's camera would see (from the simulator), so the brains get the
//                          robot's own view, not a film of a laptop screen. Quits when the set is done.
//   BRAIN_EYE=live         the phone's own back camera, upright. BRAIN_EYE_QUERY names the thing ("the pen"),
//                          BRAIN_EYE_ROUNDS how many looks (20).
// Other settings: BRAIN_EYE_BRAINS=phone,mac (which brains answer), BRAIN_EYE_MAC_SIDE=896 (long side of the picture
// sent to the Mac, in pixels), BRAIN_MODEL (the phone's vision model), BRAIN_PET_MAC + BRAIN_PET_MAC_TOKEN (the Mac).
// One "eye" event per answer: id, query, brain, output, ms, x, y (0-1 in the picture, -1 when no point was given).

import CoreImage
import SwiftUI

@MainActor
final class EyeRun: ObservableObject {
    struct Mark: Identifiable {
        let id = UUID()
        let brain: String
        let x: Double, y: Double
    }

    @Published var picture: UIImage?
    @Published var marks: [Mark] = []
    @Published var query = ""
    @Published var lines: [String] = ["starting"]

    private let model = FastVLMModel()
    private let mac = PetMacBrain()
    private let eyes = PetEyes()
    private let brains = (BrainLog.setting("BRAIN_EYE_BRAINS") ?? "phone,mac").split(separator: ",").map(String.init)
    private let macSide = CGFloat(Double(BrainLog.setting("BRAIN_EYE_MAC_SIDE") ?? "") ?? 896)
    private let drawer = CIContext()

    func start() async {
        UIApplication.shared.isIdleTimerDisabled = true
        if brains.contains("phone") {
            lines = ["loading the phone's vision model"]
            await model.load()
        }
        let reach = brains.contains("mac") ? await mac?.ping() : nil
        if let name = BrainLog.setting("BRAIN_EYE_SET") {
            let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
                .appendingPathComponent("eye").appendingPathComponent(name)
            let items = (try? JSONSerialization.jsonObject(
                with: Data(contentsOf: folder.appendingPathComponent("set.json"))) as? [[String: String]]) ?? []
            BrainLog.event("eye_start", ["mode": "set", "set": name, "items": items.count, "brains": brains.joined(separator: ","),
                                         "mac_ping_ms": reach ?? -1, "mac_side": Int(macSide)])
            for item in items {
                guard let file = item["picture"], let query = item["query"],
                      let jpeg = try? Data(contentsOf: folder.appendingPathComponent(file)) else { continue }
                await look(item["id"] ?? file, query, jpeg)
            }
            BrainLog.event("eye_done", ["items": items.count])
            BrainLog.flush()
            try? await Task.sleep(for: .seconds(1))
            exit(0)
        }
        // live: the phone's own back camera
        let query = BrainLog.setting("BRAIN_EYE_QUERY") ?? "the pen"
        let rounds = Int(BrainLog.setting("BRAIN_EYE_ROUNDS") ?? "") ?? 20
        let seeing = await eyes.start()
        BrainLog.event("eye_start", ["mode": "live", "query": query, "rounds": rounds, "brains": brains.joined(separator: ","),
                                     "mac_ping_ms": reach ?? -1, "mac_side": Int(macSide), "cameras": eyes.cameras, "camera_ok": seeing])
        try? await Task.sleep(for: .seconds(2))
        for n in 0..<rounds {
            guard let jpeg = eyes.picture("back", side: 1280) else {
                lines = ["no picture from the back camera"]
                try? await Task.sleep(for: .seconds(1))
                continue
            }
            await look(String(format: "live-%02d", n), query, jpeg)
        }
        BrainLog.event("eye_done", ["items": rounds])
        BrainLog.flush()
    }

    /// One picture, one named thing: every brain points once.
    private func look(_ id: String, _ query: String, _ jpeg: Data) async {
        guard let image = CIImage(data: jpeg) else {
            BrainLog.event("error", ["where": "eye", "id": id, "message": "picture cannot be read"])
            return
        }
        self.query = query
        picture = UIImage(data: jpeg)
        marks = []
        var report: [String] = []
        let size = image.extent.size
        if brains.contains("phone") {
            let prompt = "Point to \(query). Answer with JSON only: [{\"point_2d\": [x, y], \"label\": \"name\"}], "
                + "with x and y from 0 to 1000. If it is not in the image, answer []."
            do {
                let a = try await model.ask(prompt, image: image)
                let pair = EyeRun.firstPair(a.output)                    // this model writes [x, y]
                note(id, query, "phone", a.output, ms: a.totalMs, x: pair?.0, y: pair?.1,
                     more: ["ttft_ms": a.ttftMs, "prompt_tokens": a.promptTokens, "width": Int(size.width), "height": Int(size.height)])
                report.append("phone \(a.totalMs) ms" + (pair == nil ? ", no point" : ""))
            } catch {
                BrainLog.event("error", ["where": "eye_phone", "id": id, "message": "\(error)"])
                report.append("phone failed")
            }
        }
        if brains.contains("mac") {
            if let mac {
                let scale = min(1, macSide / max(size.width, size.height))
                let small = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                let quality = [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.85]
                if let sent = drawer.jpegRepresentation(of: small, colorSpace: CGColorSpaceCreateDeviceRGB(), options: quality) {
                    do {
                        let a = try await mac.point(at: query, jpeg: sent)
                        let pair = EyeRun.firstPair(a.text)              // this model writes [y, x]
                        note(id, query, "mac", a.text, ms: a.ms, x: pair?.1, y: pair?.0,
                             more: ["mac_ms": a.macMs, "sent_bytes": sent.count, "width": Int(small.extent.width), "height": Int(small.extent.height)])
                        report.append("Mac \(a.ms) ms" + (pair == nil ? ", no point" : ""))
                    } catch {
                        BrainLog.event("error", ["where": "eye_mac", "id": id, "message": "\(error)"])
                        report.append("Mac failed")
                    }
                }
            } else {
                report.append("no Mac set up")
            }
        }
        lines = [id + ": " + report.joined(separator: "   ")]
    }

    private func note(_ id: String, _ query: String, _ brain: String, _ output: String, ms: Int, x: Double?, y: Double?, more: [String: Any]) {
        var fields: [String: Any] = ["id": id, "query": query, "brain": brain, "output": output, "ms": ms,
                                     "x": (x ?? -1000) / 1000, "y": (y ?? -1000) / 1000, "found": x != nil]
        fields.merge(more) { a, _ in a }
        BrainLog.event("eye", fields)
        if let x, let y { marks.append(Mark(brain: brain, x: x / 1000, y: y / 1000)) }
    }

    /// The first "[number, number]" in an answer.
    static func firstPair(_ text: String) -> (Double, Double)? {
        guard let m = try? #/\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]/#.firstMatch(in: text),
              let a = Double(m.output.1), let b = Double(m.output.2) else { return nil }
        return (a, b)
    }
}

struct EyeView: View {
    @StateObject private var run = EyeRun()

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            VStack(spacing: 10) {
                Text(run.query.isEmpty ? "Robot eye" : "Where is \(run.query)?")
                    .font(.system(.title3, design: .rounded).weight(.semibold)).foregroundStyle(.white)
                if let picture = run.picture {
                    Image(uiImage: picture).resizable().scaledToFit()
                        .overlay {
                            GeometryReader { g in
                                ForEach(run.marks) { mark in
                                    Circle().stroke(mark.brain == "phone" ? Color.red : Color.cyan, lineWidth: 4)
                                        .frame(width: 36, height: 36)
                                        .position(x: mark.x * g.size.width, y: mark.y * g.size.height)
                                }
                            }
                        }
                }
                ForEach(run.lines, id: \.self) { line in
                    Text(line).font(.system(.footnote, design: .monospaced)).foregroundStyle(.green)
                }
                Text("red = phone model    blue = Mac model").font(.footnote).foregroundStyle(.gray)
            }
            .padding()
        }
        .task { await run.start() }
    }
}
