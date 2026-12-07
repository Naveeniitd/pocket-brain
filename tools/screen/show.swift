// show: put test scenes on this Mac's screen, full screen, on a schedule.
// The iPhone camera faces the Mac screen, so this is the robot's "world" for
// automated tests, with exact ground truth for what was shown and when.
//
//   build/show schedule.json
//
// schedule.json is a list of scenes:
//   { "label": "pen", "seconds": 8, "background": "#808080",
//     "image": "/path/to/photo.jpg",                       (optional)
//     "objects": [ { "x": 0.4, "y": 0.5, "w": 0.2, "h": 0.3, "color": "#C02020",
//                    "text": "3" } ] }                     (optional)
// x, y, w, h are fractions of the screen; (x, y) is the top-left corner.
// Prints "SHOW <UTC time> <index> <label>" when each scene appears. Esc quits.

import AppKit

struct SceneObject: Decodable {
    let x, y, w, h: Double
    let color: String
    let text: String?
}

struct Scene: Decodable {
    let label: String
    let seconds: Double
    let background: String?
    let image: String?
    let objects: [SceneObject]?
}

func color(_ hex: String) -> NSColor {
    var value: UInt64 = 0
    Scanner(string: hex.replacingOccurrences(of: "#", with: "")).scanHexInt64(&value)
    return NSColor(
        srgbRed: CGFloat((value >> 16) & 0xFF) / 255, green: CGFloat((value >> 8) & 0xFF) / 255,
        blue: CGFloat(value & 0xFF) / 255, alpha: 1)
}

final class SceneView: NSView {
    var scene: Scene?

    override func draw(_ dirtyRect: NSRect) {
        guard let scene else { return }
        color(scene.background ?? "#000000").setFill()
        bounds.fill()

        if let path = scene.image, let image = NSImage(contentsOfFile: path) {
            let scale = min(bounds.width / image.size.width, bounds.height / image.size.height)
            let size = NSSize(width: image.size.width * scale, height: image.size.height * scale)
            image.draw(
                in: NSRect(
                    x: (bounds.width - size.width) / 2, y: (bounds.height - size.height) / 2,
                    width: size.width, height: size.height))
        }

        for object in scene.objects ?? [] {
            let rect = NSRect(
                x: object.x * bounds.width, y: (1 - object.y - object.h) * bounds.height,
                width: object.w * bounds.width, height: object.h * bounds.height)
            color(object.color).setFill()
            rect.fill()
            if let text = object.text {
                let font = NSFont.boldSystemFont(ofSize: rect.height * 0.7)
                let attributes: [NSAttributedString.Key: Any] = [
                    .font: font, .foregroundColor: NSColor.white,
                ]
                let size = text.size(withAttributes: attributes)
                text.draw(
                    at: NSPoint(x: rect.midX - size.width / 2, y: rect.midY - size.height / 2),
                    withAttributes: attributes)
            }
        }
    }
}

guard CommandLine.arguments.count == 2,
    let data = FileManager.default.contents(atPath: CommandLine.arguments[1]),
    let scenes = try? JSONDecoder().decode([Scene].self, from: data)
else {
    FileHandle.standardError.write(Data("usage: show schedule.json\n".utf8))
    exit(2)
}

let formatter = ISO8601DateFormatter()
formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let screen = NSScreen.main!
let window = NSWindow(
    contentRect: screen.frame, styleMask: .borderless, backing: .buffered, defer: false)
window.level = .screenSaver
window.backgroundColor = .black
let view = SceneView(frame: screen.frame)
window.contentView = view
window.makeKeyAndOrderFront(nil)
app.activate(ignoringOtherApps: true)
NSCursor.hide()

NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
    if event.keyCode == 53 { exit(1) }  // Esc
    return event
}

var index = 0
func showNext() {
    if index >= scenes.count { exit(0) }
    let scene = scenes[index]
    view.scene = scene
    view.needsDisplay = true
    print("SHOW \(formatter.string(from: Date())) \(index) \(scene.label)")
    fflush(stdout)
    index += 1
    DispatchQueue.main.asyncAfter(deadline: .now() + scene.seconds) { showNext() }
}
showNext()
app.run()
