import SwiftUI
import XCTest
@testable import Investa

/// The Vault themes on the native side. `web_app/tests/unit/themes.test.ts`
/// holds the hex values to the web's; these check that they are used.
final class PaletteTests: XCTestCase {
    private func hex(_ color: Color, _ palette: Palette, _ scheme: ColorScheme) -> UInt {
        var env = EnvironmentValues()
        env.palette = palette
        env.colorScheme = scheme
        let c = color.resolve(in: env)
        func byte(_ v: Float) -> UInt { UInt((v * 255).rounded()) }
        return byte(c.red) << 16 | byte(c.green) << 8 | byte(c.blue)
    }

    func testATokenFollowsPaletteAndAppearance() {
        XCTAssertEqual(hex(.brand, .ledger, .light), 0x2E46C8)
        XCTAssertEqual(hex(.brand, .ledger, .dark), 0x8FA3FF)
        XCTAssertEqual(hex(.brand, .vault, .light), 0x826328)
        XCTAssertEqual(hex(.brand, .vault, .dark), 0xD4B27A)
    }

    func testAnAliasFollowsThePaletteToo() {
        XCTAssertEqual(hex(Theme.brand, .vault, .dark), hex(.brand, .vault, .dark))
        XCTAssertEqual(hex(.cardBorder, .vault, .light), hex(.line, .vault, .light))
    }

    @MainActor
    func testADrawnViewUsesThePaletteInTheEnvironment() throws {
        let view = Rectangle().fill(Color.brand).frame(width: 4, height: 4)
            .environment(\.palette, .vault).environment(\.colorScheme, .light)
        let image = try XCTUnwrap(ImageRenderer(content: view).cgImage)
        var px = [UInt8](repeating: 0, count: 4)
        let space = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let ctx = try XCTUnwrap(CGContext(data: &px, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 4,
                                          space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: 1, height: 1))
        XCTAssertEqual(Int(px[0]), 0x82, accuracy: 2)
        XCTAssertEqual(Int(px[1]), 0x63, accuracy: 2)
        XCTAssertEqual(Int(px[2]), 0x28, accuracy: 2)
    }

    func testEveryAppearanceChoiceRoundTrips() {
        for option in AppearanceChoice.allCases {
            XCTAssertEqual(AppearanceChoice(appearanceSet: option != .system,
                                            forceDark: option.isDark, palette: option.palette), option)
        }
    }

    func testVaultSetsTitlesAndTheHeroFigureInNewYork() {
        XCTAssertEqual(AppFont.display(size: 26).resolved(scale: 1, palette: .vault),
                       .system(size: 26, weight: .regular, design: .serif))
        XCTAssertEqual(AppFont.heroFigure(size: 48).resolved(scale: 1, palette: .vault),
                       .system(size: 48, weight: .regular, design: .serif).monospacedDigit())
        XCTAssertEqual(AppFont.heroFigure(size: 48).resolved(scale: 1),
                       .system(size: 48, weight: .semibold).monospacedDigit())
    }
}
