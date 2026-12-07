// The pet's face: two glowing eyes and a mouth, drawn fresh every frame.
//
// How it works (for readers new to SwiftUI): `Canvas` is a drawing surface,
// `TimelineView(.animation)` asks for a redraw on every screen refresh
// (120 per second on this phone). Each feeling is a list of numbers (eye size,
// lid, smile...). The numbers on screen chase the numbers of the wanted feeling
// with a spring, so every change overshoots a little and settles: that is what
// makes the face look alive instead of switching like a slideshow.

import SwiftUI

/// What the face can show. The language model chooses among the first ten;
/// `thinking` and `listening` are set by the app itself.
enum Feeling: String, CaseIterable {
    case neutral, happy, excited, love, sad, angry, surprised, curious, sleepy, shy
    case thinking, listening
}

/// Numbers that describe one face. Sizes are in parts of the screen width.
struct FacePose {
    var eyeW = 0.25, eyeH = 0.30, corner = 0.35
    var lid = 0.0          // 0...1: how much of the eye the top lid covers
    var slant = 0.0        // +1 angry (inner corners down), -1 sad (outer corners down)
    var cheek = 0.0        // 0...1: lower lid pushed up into a smile arch
    var smile = 0.2        // -1...1
    var open = 0.0         // mouth opening 0...1
    var mouthW = 0.16
    var hue = 0.52         // colour of the glow (0.52 = cyan)
    var uneven = 0.0       // -1...1: one eye bigger than the other (curious)
    var blush = 0.0
    var heart = 0.0        // 0...1: eyes become hearts
    var gazeX = 0.0, gazeY = 0.0

    static func of(_ f: Feeling) -> FacePose {
        var p = FacePose()
        switch f {
        case .neutral: break
        case .happy: p.eyeH = 0.27; p.cheek = 0.55; p.smile = 1; p.open = 0.12; p.mouthW = 0.22; p.hue = 0.47
        case .excited: p.eyeW = 0.28; p.eyeH = 0.33; p.corner = 0.45; p.cheek = 0.35; p.smile = 1; p.open = 0.6; p.mouthW = 0.24; p.hue = 0.42
        case .love: p.heart = 1; p.smile = 0.9; p.blush = 1; p.mouthW = 0.14; p.hue = 0.93
        case .sad: p.eyeH = 0.25; p.lid = 0.28; p.slant = -0.7; p.smile = -0.9; p.mouthW = 0.13; p.hue = 0.60; p.gazeY = 0.3
        case .angry: p.eyeH = 0.24; p.corner = 0.22; p.lid = 0.32; p.slant = 0.9; p.smile = -0.6; p.mouthW = 0.14; p.hue = 0.01
        case .surprised: p.eyeW = 0.23; p.eyeH = 0.38; p.corner = 0.5; p.smile = 0; p.open = 0.85; p.mouthW = 0.09; p.hue = 0.14
        case .curious: p.uneven = 0.8; p.slant = 0.15; p.smile = 0.3; p.mouthW = 0.10; p.hue = 0.50; p.gazeX = 0.35
        case .sleepy: p.eyeH = 0.24; p.lid = 0.68; p.smile = 0.1; p.mouthW = 0.08; p.open = 0.25; p.hue = 0.66
        case .shy: p.eyeH = 0.26; p.cheek = 0.3; p.lid = 0.15; p.smile = 0.5; p.mouthW = 0.09; p.blush = 1; p.hue = 0.88; p.gazeX = -0.5; p.gazeY = 0.5
        case .thinking: p.lid = 0.18; p.uneven = -0.4; p.smile = -0.1; p.mouthW = 0.07; p.hue = 0.74; p.gazeX = 0.55; p.gazeY = -0.6
        case .listening: p.eyeW = 0.26; p.eyeH = 0.33; p.corner = 0.42; p.smile = 0.35; p.mouthW = 0.10; p.hue = 0.36
        }
        return p
    }

    var numbers: [Double] {
        get { [eyeW, eyeH, corner, lid, slant, cheek, smile, open, mouthW, hue, uneven, blush, heart, gazeX, gazeY] }
        set {
            eyeW = newValue[0]; eyeH = newValue[1]; corner = newValue[2]; lid = newValue[3]
            slant = newValue[4]; cheek = newValue[5]; smile = newValue[6]; open = newValue[7]
            mouthW = newValue[8]; hue = newValue[9]; uneven = newValue[10]; blush = newValue[11]
            heart = newValue[12]; gazeX = newValue[13]; gazeY = newValue[14]
        }
    }
}

/// What the rest of the app tells the face. Plain values, read every frame.
final class FaceInput {
    var feeling: Feeling = .neutral
    var speaking = false
    var lastWord = Date.distantPast   // when the voice started its latest word
    var micLevel = 0.0                // 0...1, loudness heard right now
    var look = (x: 0.0, y: 0.0)       // where the person's face is, -1...1 (from PetEyes)
    var lookSeen = Date.distantPast   // when a face was last seen
}

/// Moves the numbers on screen towards the wanted feeling, and adds the small
/// motions of a living thing: blinking, glancing about, breathing.
final class FaceAnimator {
    private var now = FacePose().numbers
    private var speed = [Double](repeating: 0, count: FacePose().numbers.count)
    private var last: Date?
    private var nextBlink = 2.0, blinkStart = -1.0, secondBlink = false
    private var nextGlance = 1.5, glance = (x: 0.0, y: 0.0)
    private(set) var blink = 0.0      // 0 open ... 1 shut
    private(set) var clock = 0.0      // seconds since the face appeared

    func step(to date: Date, input: FaceInput) -> FacePose {
        let dt = min(0.05, max(0, date.timeIntervalSince(last ?? date)))
        last = date
        clock += dt

        var want = FacePose.of(input.feeling)
        // Glance somewhere new now and then (not while a feeling fixes the gaze).
        if clock > nextGlance {
            let calm = input.feeling == .neutral || input.feeling == .happy || input.feeling == .curious
            glance = calm ? (Double.random(in: -0.6...0.6), Double.random(in: -0.4...0.4)) : (0, 0)
            nextGlance = clock + Double.random(in: 1.2...3.5)
        }
        if date.timeIntervalSince(input.lookSeen) < 1.0, input.feeling != .thinking, input.feeling != .shy {
            // Someone is there: look at them (thinking and shy keep looking away).
            want.gazeX = max(-1.4, min(1.4, input.look.x * 1.6))
            want.gazeY = max(-1.0, min(1.0, input.look.y * 1.2))
        } else {
            want.gazeX += glance.x
            want.gazeY += glance.y
        }
        if input.speaking {
            // Mouth opens on each word and closes between words.
            let since = date.timeIntervalSince(input.lastWord)
            let pulse = max(0, 1 - since / 0.22)
            want.open = max(want.open, 0.15 + 0.75 * pulse * (0.6 + 0.4 * sin(clock * 31)))
            want.mouthW = max(want.mouthW, 0.13)
        }
        if input.feeling == .listening {
            want.eyeH += 0.03 * input.micLevel
        }

        // Spring: stiff and slightly bouncy.
        let target = want.numbers
        for i in now.indices {
            let stiff = i == 7 ? 420.0 : 150.0, damp = i == 7 ? 30.0 : 15.0
            speed[i] += (stiff * (target[i] - now[i]) - damp * speed[i]) * dt
            now[i] += speed[i] * dt
        }

        // Blink: 60 ms down, 110 ms up; sometimes twice.
        if blinkStart < 0, clock > nextBlink { blinkStart = clock }
        if blinkStart >= 0 {
            let t = clock - blinkStart
            blink = t < 0.06 ? t / 0.06 : max(0, 1 - (t - 0.06) / 0.11)
            if t > 0.17 {
                blinkStart = -1
                blink = 0
                secondBlink = !secondBlink && Double.random(in: 0...1) < 0.2
                nextBlink = clock + (secondBlink ? 0.12 : Double.random(in: 2.0...5.5))
            }
        }
        var pose = FacePose()
        pose.numbers = now
        return pose
    }
}

/// The live face.
struct PetFaceView: View {
    let input: FaceInput
    @State private var animator = FaceAnimator()

    var body: some View {
        TimelineView(.animation) { timeline in
            Canvas { context, size in
                let pose = animator.step(to: timeline.date, input: input)
                FaceDrawing.draw(&context, size: size, pose: pose, feeling: input.feeling,
                                 blink: animator.blink, clock: animator.clock, mic: input.micLevel)
            }
        }
        .background(.black)
        .ignoresSafeArea()
    }
}

/// One still face, for pictures.
struct PetFaceStill: View {
    let feeling: Feeling
    var body: some View {
        Canvas { context, size in
            FaceDrawing.draw(&context, size: size, pose: .of(feeling), feeling: feeling,
                             blink: 0, clock: 0.9, mic: 0.6)
        }
        .background(.black)
    }
}

enum FaceDrawing {
    static func draw(_ context: inout GraphicsContext, size: CGSize, pose: FacePose,
                     feeling: Feeling, blink: Double, clock: Double, mic: Double) {
        let w = size.width, h = size.height
        let hue = (pose.hue.truncatingRemainder(dividingBy: 1) + 1).truncatingRemainder(dividingBy: 1)
        let glow = Color(hue: hue, saturation: 0.85, brightness: 1)
        let core = Color(hue: hue, saturation: 0.35, brightness: 1)
        let breath = sin(clock * 1.6)

        // Soft light behind the face, in the colour of the feeling.
        let centre = CGPoint(x: w / 2, y: h * 0.42)
        context.fill(
            Path(CGRect(origin: .zero, size: size)),
            with: .radialGradient(
                Gradient(colors: [glow.opacity(0.20 + 0.04 * breath), .clear]),
                center: centre, startRadius: 0, endRadius: w * 0.95))

        let eyeY = h * 0.40 + w * 0.012 * breath
        let gaze = CGSize(width: pose.gazeX * w * 0.05, height: pose.gazeY * w * 0.05)

        for side in [-1.0, 1.0] {      // -1 = left eye on screen, +1 = right
            let bigger = 1 + 0.16 * pose.uneven * side
            let ew = pose.eyeW * w * bigger
            let eh = max(w * 0.012, pose.eyeH * w * bigger * (1 - 0.94 * blink))
            let c = CGPoint(x: w / 2 + side * w * 0.215 + gaze.width, y: eyeY + gaze.height)
            let box = CGRect(x: c.x - ew / 2, y: c.y - eh / 2, width: ew, height: eh)
            let radius = min(ew, eh) * pose.corner
            let round = Path(roundedRect: box, cornerRadius: radius, style: .continuous)
            let beat = 1 + 0.06 * sin(clock * 7)
            let heart = heartPath(centre: c, size: ew * 1.25 * beat)
            let shape = pose.heart > 0.5 ? heart : round

            // Top lid: a slanted cut. Lower lid: a rising arch (smiling eyes).
            var cuts = Path()
            let lidDrop = pose.lid * eh
            let tilt = pose.slant * eh * 0.38 * side      // inner or outer corner lower
            cuts.move(to: CGPoint(x: box.minX - 4, y: box.minY - 4))
            cuts.addLine(to: CGPoint(x: box.maxX + 4, y: box.minY - 4))
            cuts.addLine(to: CGPoint(x: box.maxX + 4, y: box.minY + lidDrop - tilt + abs(tilt) * 0.6))
            cuts.addLine(to: CGPoint(x: box.minX - 4, y: box.minY + lidDrop + tilt + abs(tilt) * 0.6))
            cuts.closeSubpath()
            if pose.cheek > 0.01 {
                let rise = pose.cheek * eh * 0.75
                cuts.addEllipse(in: CGRect(x: box.minX - ew * 0.15, y: box.maxY - rise,
                                           width: ew * 1.3, height: eh * 1.2))
            }
            let cut = pose.heart > 0.5 ? Path() : cuts

            func eye(_ ctx: inout GraphicsContext, _ colour: GraphicsContext.Shading) {
                ctx.drawLayer { layer in
                    layer.fill(shape, with: colour)
                    layer.blendMode = .destinationOut
                    layer.fill(cut, with: .color(.black))
                }
            }
            var halo = context
            halo.addFilter(.blur(radius: w * 0.06))
            halo.opacity = 0.85
            eye(&halo, .color(glow))
            var sharp = context
            eye(&sharp, .linearGradient(
                Gradient(colors: [core, glow]),
                startPoint: CGPoint(x: c.x, y: box.minY), endPoint: CGPoint(x: c.x, y: box.maxY)))

            // A small shine, so the eye looks wet and round.
            if blink < 0.3, pose.lid < 0.5, pose.heart < 0.5 {
                let s = ew * 0.16
                let at = CGRect(x: box.minX + ew * 0.16 - gaze.width * 0.4,
                                y: box.minY + max(lidDrop, eh * 0.12) + eh * 0.05, width: s, height: s * 1.3)
                context.fill(Path(ellipseIn: at), with: .color(.white.opacity(0.75)))
            }
            if pose.blush > 0.02 {
                var soft = context
                soft.addFilter(.blur(radius: w * 0.025))
                let at = CGRect(x: c.x - ew * 0.38 + side * ew * 0.25, y: eyeY + pose.eyeH * w * 0.62,
                                width: ew * 0.76, height: ew * 0.34)
                soft.fill(Path(ellipseIn: at), with: .color(Color(hue: 0.95, saturation: 0.7, brightness: 1).opacity(0.55 * pose.blush)))
            }
        }

        // Mouth: a curve; when it opens, the space between two curves.
        let my = eyeY + w * 0.30 + gaze.height * 0.5
        let mw = pose.mouthW * w, bend = pose.smile * w * 0.045, gap = pose.open * w * 0.085
        let left = CGPoint(x: w / 2 - mw / 2 + gaze.width * 0.5, y: my - bend * 0.5)
        let right = CGPoint(x: w / 2 + mw / 2 + gaze.width * 0.5, y: my - bend * 0.5)
        let mid = (left.x + right.x) / 2
        var mouth = Path()
        mouth.move(to: left)
        mouth.addQuadCurve(to: right, control: CGPoint(x: mid, y: my + bend * 1.5 - gap * 0.3))
        mouth.addQuadCurve(to: left, control: CGPoint(x: mid, y: my + bend * 1.5 + gap * 1.7))
        mouth.closeSubpath()
        let line = StrokeStyle(lineWidth: w * 0.02, lineCap: .round, lineJoin: .round)
        var mouthGlow = context
        mouthGlow.addFilter(.blur(radius: w * 0.03))
        mouthGlow.stroke(mouth, with: .color(glow.opacity(0.8)), style: line)
        context.fill(mouth, with: .color(glow.opacity(0.55)))
        context.stroke(mouth, with: .color(core), style: line)

        extras(&context, w: w, h: h, eyeY: eyeY, feeling: feeling, glow: glow, clock: clock, mic: mic)
    }

    /// Small things that go with one feeling: hearts, tears, sparks, dots, letters.
    private static func extras(_ context: inout GraphicsContext, w: CGFloat, h: CGFloat, eyeY: CGFloat,
                               feeling: Feeling, glow: Color, clock: Double, mic: Double) {
        func loop(_ period: Double, _ shift: Double = 0) -> Double {
            ((clock + shift * period) / period).truncatingRemainder(dividingBy: 1)
        }
        switch feeling {
        case .love:
            for i in 0..<6 {
                let t = loop(2.6, Double(i) / 6)
                let x = w * (0.14 + 0.145 * Double(i)) + w * 0.03 * sin(clock * 2 + Double(i))
                let y = h * 0.72 - h * 0.5 * t
                context.fill(heartPath(centre: CGPoint(x: x, y: y), size: w * (0.035 + 0.02 * Double(i % 3))),
                             with: .color(glow.opacity(0.9 * (1 - t))))
            }
        case .sad:
            let t = loop(1.8)
            let x = w / 2 - w * 0.215 - w * 0.06
            let y = eyeY + w * 0.16 + w * 0.30 * t
            var drop = Path()
            drop.move(to: CGPoint(x: x, y: y - w * 0.035))
            drop.addQuadCurve(to: CGPoint(x: x, y: y + w * 0.03), control: CGPoint(x: x + w * 0.045, y: y + w * 0.03))
            drop.addQuadCurve(to: CGPoint(x: x, y: y - w * 0.035), control: CGPoint(x: x - w * 0.045, y: y + w * 0.03))
            context.fill(drop, with: .color(Color(hue: 0.55, saturation: 0.5, brightness: 1).opacity(1 - t)))
        case .excited:
            for i in 0..<10 {
                let t = loop(1.1, Double(i) / 10)
                let angle = Double(i) * 0.628 + 0.3
                if sin(angle) > 0.75 { continue }   // keep the mouth clear
                let r = w * (0.36 + 0.22 * t)
                let p = CGPoint(x: w / 2 + r * cos(angle), y: eyeY + r * sin(angle) * 0.85)
                context.fill(starPath(centre: p, size: w * 0.03 * (1 - t * 0.5)), with: .color(glow.opacity(1 - t)))
            }
        case .surprised:
            for i in 0..<8 {
                let angle = Double(i) * 0.785
                if i == 2 { continue }          // straight down would cross the mouth
                let r0 = w * 0.40 + w * 0.02 * sin(clock * 9), r1 = r0 + w * 0.06
                var ray = Path()
                ray.move(to: CGPoint(x: w / 2 + r0 * cos(angle), y: eyeY + r0 * sin(angle) * 0.8))
                ray.addLine(to: CGPoint(x: w / 2 + r1 * cos(angle), y: eyeY + r1 * sin(angle) * 0.8))
                context.stroke(ray, with: .color(glow.opacity(0.7)), style: StrokeStyle(lineWidth: w * 0.012, lineCap: .round))
            }
        case .angry:
            let shake = w * 0.004 * sin(clock * 40)
            for side in [-1.0, 1.0] {
                var brow = Path()
                brow.move(to: CGPoint(x: w / 2 + side * w * 0.34 + shake, y: eyeY - w * 0.25))
                brow.addLine(to: CGPoint(x: w / 2 + side * w * 0.09 + shake, y: eyeY - w * 0.15))
                context.stroke(brow, with: .color(glow), style: StrokeStyle(lineWidth: w * 0.022, lineCap: .round))
            }
        case .sleepy:
            for i in 0..<3 {
                let t = loop(3, Double(i) / 3)
                let p = CGPoint(x: w * 0.68 + w * 0.12 * t, y: eyeY - w * 0.18 - w * 0.25 * t)
                context.draw(Text("z").font(.system(size: w * (0.06 + 0.07 * t), weight: .heavy, design: .rounded))
                    .foregroundColor(glow.opacity(1 - t)), at: p)
            }
        case .thinking:
            for i in 0..<3 {
                let up = max(0, sin(clock * 5 - Double(i) * 0.9))
                let p = CGRect(x: w * 0.66 + w * 0.07 * Double(i), y: eyeY - w * 0.30 - w * 0.03 * up,
                               width: w * 0.035, height: w * 0.035)
                context.fill(Path(ellipseIn: p), with: .color(glow.opacity(0.5 + 0.5 * up)))
            }
        case .curious:
            context.draw(Text("?").font(.system(size: w * 0.13, weight: .heavy, design: .rounded))
                .foregroundColor(glow.opacity(0.7 + 0.3 * sin(clock * 4))),
                at: CGPoint(x: w * 0.80, y: eyeY - w * 0.27 + w * 0.01 * sin(clock * 3)))
        case .listening:
            // Bars that follow the loudness of the voice it hears.
            let n = 9
            for i in 0..<n {
                let k = Double(i) - Double(n - 1) / 2
                let tall = w * (0.02 + 0.16 * mic * (0.45 + 0.55 * abs(sin(clock * 9 + k * 1.3))) * (1 - abs(k) / 6))
                let bar = CGRect(x: w / 2 + k * w * 0.045 - w * 0.012, y: h * 0.80 - tall / 2, width: w * 0.024, height: tall)
                context.fill(Path(roundedRect: bar, cornerRadius: w * 0.012), with: .color(glow.opacity(0.9)))
            }
        default: break
        }
    }

    static func heartPath(centre: CGPoint, size: CGFloat) -> Path {
        var path = Path()
        for i in 0...48 {
            let t = Double(i) / 48 * 2 * .pi
            let x = 16 * pow(sin(t), 3)
            let y = 13 * cos(t) - 5 * cos(2 * t) - 2 * cos(3 * t) - cos(4 * t)
            let p = CGPoint(x: centre.x + x / 34 * size, y: centre.y - (y + 2.5) / 34 * size)
            if i == 0 { path.move(to: p) } else { path.addLine(to: p) }
        }
        path.closeSubpath()
        return path
    }

    static func starPath(centre: CGPoint, size: CGFloat) -> Path {
        var path = Path()
        for i in 0..<8 {
            let r = i % 2 == 0 ? size : size * 0.35
            let a = Double(i) * .pi / 4
            let p = CGPoint(x: centre.x + r * cos(a), y: centre.y + r * sin(a))
            if i == 0 { path.move(to: p) } else { path.addLine(to: p) }
        }
        path.closeSubpath()
        return path
    }
}
