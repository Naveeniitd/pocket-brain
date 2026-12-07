// Draws every face of the pet on the Mac (same drawing code as the phone app)
// and saves one picture. Run: tools/pet/faces.sh  -> docs/pet-faces.png
import AppKit
import SwiftUI

@MainActor func render(_ out: String) {
    let all = Feeling.allCases
    let sheet = VStack(spacing: 6) {
        ForEach(0..<3, id: \.self) { row in
            HStack(spacing: 6) {
                ForEach(0..<4, id: \.self) { column in
                    let feeling = all[row * 4 + column]
                    ZStack(alignment: .top) {
                        PetFaceStill(feeling: feeling)
                        Text(feeling.rawValue).font(.system(size: 22, weight: .bold))
                            .foregroundStyle(.white).padding(.top, 60)
                    }
                    .frame(width: 402, height: 874)
                    .clipShape(RoundedRectangle(cornerRadius: 40))
                }
            }
        }
    }
    .padding(6)
    .background(Color(white: 0.15))
    let renderer = ImageRenderer(content: sheet)
    renderer.scale = 1
    guard let image = renderer.nsImage, let tiff = image.tiffRepresentation,
          let png = NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]) else {
        print("could not draw"); exit(1)
    }
    try! png.write(to: URL(fileURLWithPath: out))
    print(out)
}
@main struct Run { static func main() { MainActor.assumeIsolated { render(CommandLine.arguments[1]) } } }
