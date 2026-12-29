import SwiftUI

// MARK: - Ledger palette
//
// The same tokens as `web_app/app/globals.css` (`:root` / `.dark`), so a card,
// a gain and the accent are the same object on all three clients. Warm paper,
// white cards, near-black ink, one cobalt accent. Colour means something —
// gain, loss, caution, "you can act on this" — and is never decoration.
//
// Every token also carries Vault's value (`web_app/app/vault.css`);
// `web_app/tests/unit/themes.test.ts` holds the two files to each other.

/// Which design the app is drawn in. Ledger is Investa's own; Vault is the
/// design of the owner's Networth app: deep green ink on warm paper, one brass
/// accent, New York for titles and the hero figure. Each has a light and a dark
/// side, decided separately by the colour scheme.
///
/// Travels in the environment, so choosing another one in Settings recolours
/// every open view without rebuilding any of them.
enum Palette: String {
    case ledger, vault

    /// The `UserDefaults` key Settings ▸ Appearance writes.
    static let storageKey = "investa.palette"
}

private struct PaletteKey: EnvironmentKey {
    static let defaultValue = Palette.ledger
}

extension EnvironmentValues {
    var palette: Palette {
        get { self[PaletteKey.self] }
        set { self[PaletteKey.self] = newValue }
    }
}

/// Publishes the stored palette to everything inside. Goes outside `.tint`, so
/// the tint is resolved in it as well.
private struct StoredPalette: ViewModifier {
    @AppStorage(Palette.storageKey) private var stored = Palette.ledger.rawValue
    func body(content: Content) -> some View {
        content.environment(\.palette, Palette(rawValue: stored) ?? .ledger)
    }
}

extension View {
    func storedPalette() -> some View { modifier(StoredPalette()) }
}

/// One colour role with a value per palette and appearance (sRGB hex),
/// resolved against the environment of the view that draws it.
struct ThemedColor: ShapeStyle, Hashable {
    let ledgerLight: UInt
    let ledgerDark: UInt
    let vaultLight: UInt
    let vaultDark: UInt

    func hex(palette: Palette, dark: Bool) -> UInt {
        switch palette {
        case .ledger: return dark ? ledgerDark : ledgerLight
        case .vault: return dark ? vaultDark : vaultLight
        }
    }

    func resolve(in environment: EnvironmentValues) -> Color.Resolved {
        let h = hex(palette: environment.palette, dark: environment.colorScheme == .dark)
        return Color.Resolved(colorSpace: .sRGB,
                              red: Float((h >> 16) & 0xff) / 255,
                              green: Float((h >> 8) & 0xff) / 255,
                              blue: Float(h & 0xff) / 255,
                              opacity: 1)
    }
}

extension Color {
    /// A role's four values: Ledger light and dark, then Vault light and dark.
    static func themed(_ light: UInt, _ dark: UInt, vault: (UInt, UInt)) -> Color {
        Color(ThemedColor(ledgerLight: light, ledgerDark: dark,
                          vaultLight: vault.0, vaultDark: vault.1))
    }

    // Ground and ink.
    /// The page ground — warm paper (#F5F4EF) / near-black (#0F1013).
    static let paper = Color.themed(0xF5F4EF, 0x0F1013, vault: (0xF4F1EA, 0x0D1210))
    /// A panel inside a card: the inset tier's fill, and segmented-control tracks.
    static let inset = Color.themed(0xF1F0EA, 0x1E2127, vault: (0xEFEBE2, 0x1B2420))
    /// Hairline rule between rows and around cards.
    static let line = Color.themed(0xE4E2DA, 0x2A2D34, vault: (0xE6E1D6, 0x25302B))
    /// The stronger rule used around form fields.
    static let lineStrong = Color.themed(0xD3D0C6, 0x34373F, vault: (0xC9C2B3, 0x34413B))
    /// Second text tone: context under a figure ("p.a.", "on cost").
    static let ink2 = Color.themed(0x4C4E56, 0xB3B5BC, vault: (0x4E5853, 0xA6B0AA))
    /// Third text tone: labels and captions. ≥4.5:1 on paper and on a card.
    static let ink3 = Color.themed(0x6A6C74, 0x8D9098, vault: (0x5F6863, 0x8B958F))

    // Semantic. Gain and loss always travel with a sign, so hue is never the only cue.
    /// Gain.
    static let up = Color.themed(0x0B6B4C, 0x4FC897, vault: (0x337344, 0x82CB92))
    /// Loss.
    static let down = Color.themed(0xB83A15, 0xFF8D6B, vault: (0xA34A3D, 0xEB8373))
    /// Caution — stale data, drift over target, FX. Legible as text on a card.
    static let warn = Color.themed(0x9A6200, 0xF1BC55, vault: (0x8F4A0E, 0xF8A76E))
    static let upTint = Color.themed(0xE3F1EA, 0x173127, vault: (0xE6ECE4, 0x26372C))
    static let downTint = Color.themed(0xFBE9E3, 0x3A1F17, vault: (0xF3E8E3, 0x362C27))
    static let warnTint = Color.themed(0xFBF0D9, 0x3A2E14, vault: (0xF3E9DE, 0x383126))

    /// The one interface accent — cobalt. Primary buttons, the selected
    /// segment's ink, focus, links. Never a gain or a loss.
    static let brand = Color.themed(0x2E46C8, 0x8FA3FF, vault: (0x826328, 0xD4B27A))
    /// Accent ink on a tinted fill.
    static let brandInk = Color.themed(0x2A3FB5, 0xA9B8FF, vault: (0x74571F, 0xDEC08B))
    /// Accent tint — the fill behind an active chip.
    static let brandTint = Color.themed(0xE8EBFA, 0x232A4D, vault: (0xEFEBE1, 0x333328))

    // Chart series — categorical, never chrome. Mid-tones legible on both grounds.
    static let plum = Color.themed(0x8B4FA6, 0xB17FCB, vault: (0x894D84, 0xE09EDA))
    static let dataTeal = Color.themed(0x1C8C84, 0x4FB0A8, vault: (0x007677, 0x60CDCD))
    static let ochre = Color.themed(0xC8921E, 0xF1BC55, vault: (0x626F1E, 0xB4C475))
    static let periwinkle = Color.themed(0x5F79DB, 0x7C93E8, vault: (0x32669A, 0x85BCF5))
    static let graphite = Color.themed(0x6A6C74, 0x9A9CA3, vault: (0x5F6863, 0xA6B0AA))

    // The web's `--chart-*` series, used where a chart matches one line for line.
    // Ledger draws them the same in light and dark.
    static let chartCobalt = Color.themed(0x4A62E0, 0x4A62E0, vault: (0x826328, 0xD4B27A))
    static let chartTeal = Color.themed(0x259A91, 0x259A91, vault: (0x007677, 0x60CDCD))
    static let chartPlum = Color.themed(0x9A5DB8, 0x9A5DB8, vault: (0x894D84, 0xE09EDA))
    static let chartOchre = Color.themed(0xC8921E, 0xC8921E, vault: (0x626F1E, 0xB4C475))
    static let chartOrange = Color.themed(0xD07A2A, 0xD07A2A, vault: (0xA45714, 0xF8A76E))
    static let chartPink = Color.themed(0xC2588A, 0xC2588A, vault: (0x635898, 0xB6ACF3))
    static let chartPeriwinkle = Color.themed(0x7C93E8, 0x7C93E8, vault: (0x32669A, 0x85BCF5))
    static let chartGain = Color.themed(0x1F9D6C, 0x1F9D6C, vault: (0x337344, 0x82CB92))
    static let chartLoss = Color.themed(0xD2491F, 0xD2491F, vault: (0xA34A3D, 0xEB8373))
    static let chartSlate = Color.themed(0x6A6C74, 0x6A6C74, vault: (0x5F6863, 0xA6B0AA))
    static let chartGraphite = Color.themed(0x8E9099, 0x8E9099, vault: (0x7F8A84, 0x7F8A84))
    /// Label on a tile filled with one of these.
    static let chartTileInk = Color.themed(0xFFFFFF, 0xFFFFFF, vault: (0xFFFFFF, 0x0D1210))
    /// Label on a solid `brand` fill.
    static let onBrand = Color.themed(0xFFFFFF, 0xFFFFFF, vault: (0xFFFFFF, 0x0D1210))
    /// The two ends of the AI chat's gradient, dark enough for a white glyph.
    static let chatStart = Color.themed(0x4F46E5, 0x4F46E5, vault: (0x826328, 0x826328))
    static let chatEnd = Color.themed(0x9A5DB8, 0x9A5DB8, vault: (0x6B501C, 0x6B501C))

    // Retired names, re-pointed at Ledger so existing call sites land on the
    // design language. New code names the role (`brand`, `plum`, `warn`).
    static let brandIndigo = brand
    static let brandTeal = dataTeal
    static let brandViolet = plum
    static let brandPurple = plum
    static let brandAmber = ochre
    static let brandCyan = dataTeal
    static let brandSky = periwinkle
    static let brandEmerald = Color.themed(0x1F9D6C, 0x4FC897, vault: (0x337344, 0x82CB92))
    static let brandRose = Color.themed(0xD2491F, 0xFF8D6B, vault: (0xA34A3D, 0xEB8373))

    /// Overline and small label colour.
    static let sectionText = ink3

    /// The chosen segment of a segmented control: raised white on the inset
    /// track (light), the strong rule colour (dark). Its text is `.primary`,
    /// the others `.ink2` — the twin of the web `.segmented`.
    static let segmentOn = Color.themed(0xFFFFFF, 0x34373F, vault: (0xFFFFFF, 0x34413B))

    /// Card surface: white on paper / #17191E on near-black.
    static let cardBg = Color.themed(0xFFFFFF, 0x17191E, vault: (0xFEFDFA, 0x141B18))
    /// The sunk ground Vault's sidebar stands on; Ledger keeps the system's.
    static let sunk = Color.themed(0xF1F0EA, 0x1E2127, vault: (0xEFEBE2, 0x0A0E0C))
    /// The lit top of a Vault plate. Ledger's cards are flat.
    static let plateHigh = Color.themed(0xFFFFFF, 0x17191E, vault: (0xFFFFFF, 0x18201C))
    /// Card rule.
    static let cardBorder = line
}

// Make the Ledger colours usable as implicit members in ShapeStyle contexts
// (.foregroundStyle, .fill, .background, chart .foregroundStyle) — like the
// built-in `.red`/`.green`, which Ledger replaces.
extension ShapeStyle where Self == Color {
    static var up: Color { Color.up }
    static var down: Color { Color.down }
    static var warn: Color { Color.warn }
    static var brand: Color { Color.brand }
    static var brandIndigo: Color { Color.brandIndigo }
    static var sectionText: Color { Color.sectionText }
    static var paper: Color { Color.paper }
    static var inset: Color { Color.inset }
    static var line: Color { Color.line }
    static var ink2: Color { Color.ink2 }
    static var ink3: Color { Color.ink3 }
    static var plum: Color { Color.plum }
    static var dataTeal: Color { Color.dataTeal }
    static var ochre: Color { Color.ochre }
    static var periwinkle: Color { Color.periwinkle }
}

/// App-wide visual tokens. Centralizes the card chrome that was previously
/// copy-pasted across every feature, so the whole app can be retuned in one place.
enum Theme {
    /// The one interface accent.
    static let brand = Color.brand

    /// Categorical colours for charts and legends — fixed order, never used for
    /// chrome. A tab is not a colour; a sector slice is. Same order as the web
    /// allocation palette.
    static let dataPalette: [Color] = [
        Color.brand,       // cobalt
        Color.dataTeal,    // teal
        Color.ochre,       // ochre
        Color.plum,        // plum
        Color.periwinkle,  // periwinkle
        Color.graphite,    // graphite
    ]

    /// FX overlay accent, matching the web performance graph's FX line.
    static let fx = Color.ochre

    /// Earnings-event accent, matching the web Events card.
    static let earnings = Color.plum

    static let controlRadius: CGFloat = 8    // buttons, chips, rows, inputs
    static let insetRadius: CGFloat = 12     // panels inside a card, menus
    static let cardRadius: CGFloat = 16      // every card, every modal
    static let heroRadius: CGFloat = 20      // one per screen, at most
    static let gutter: CGFloat = 16

    /// Control heights — three steps: toolbar, form, touch.
    static let controlCompact: CGFloat = 28
    static let controlDefault: CGFloat = 36
    static let controlTouch: CGFloat = 44

    /// Card depth tiers. The hero floats highest; insets sit flush inside a card.
    enum Tier { case hero, standard, inset }
}

/// Shared card chrome — Ledger's three tiers, the twin of `.card-inset`,
/// `.card-standard` and `.card-hero` in globals.css:
///
/// - inset: muted fill, no rule — a panel inside a card
/// - standard: white card, 1pt hairline rule, no shadow
/// - hero: the rule plus a soft neutral lift (light appearance only)
///
/// No shine gradient and no tinted shadow: Ledger lifts nothing with colour.
/// Vault's cards are plates: lit along the top edge, with a soft neutral shadow.
struct CardStyle: ViewModifier {
    var tier: Theme.Tier = .standard
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.palette) private var palette

    /// Vault's plate has the one corner, 18pt, whatever stands on it.
    private var radius: CGFloat {
        if palette == .vault { return tier == .inset ? 14 : 18 }
        switch tier {
        case .hero: return Theme.heroRadius
        case .standard: return Theme.cardRadius
        case .inset: return Theme.insetRadius
        }
    }

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        content
            // Clip content (e.g. full-bleed chart fills) to the card's rounded corners.
            .clipShape(shape)
            .overlay(
                shape
                    .strokeBorder(tier == .inset ? Color.clear : Color.cardBorder, lineWidth: 1)
                    .allowsHitTesting(false)
            )
            // The lift is cast by the card's own shape, behind the content. A
            // `.shadow` on the whole card would shadow every chip, pill and
            // label inside it separately.
            .background(
                shape
                    .fill(fill)
                    .shadow(color: lift, radius: palette == .vault ? 7 : 12, x: 0, y: 6)
            )
    }

    private var fill: AnyShapeStyle {
        if tier == .inset { return AnyShapeStyle(Color.inset) }
        guard palette == .vault else { return AnyShapeStyle(Color.cardBg) }
        // A plate catches a little light along its top edge.
        return AnyShapeStyle(LinearGradient(
            stops: [.init(color: .plateHigh, location: 0), .init(color: .cardBg, location: 0.62)],
            startPoint: .top, endPoint: .bottom))
    }

    private var lift: Color {
        switch palette {
        case .ledger:
            return tier == .hero && colorScheme == .light
                ? Color(red: 0.086, green: 0.09, blue: 0.106).opacity(0.06) : .clear
        case .vault:
            return tier == .inset ? .clear : .black.opacity(colorScheme == .dark ? 0.35 : 0.08)
        }
    }
}

extension View {
    /// Apply the shared card chrome at a given depth tier.
    func card(_ tier: Theme.Tier = .standard) -> some View { modifier(CardStyle(tier: tier)) }
}

/// Overline — the small caps label above a figure or a group ("PORTFOLIO
/// VALUE"). 11pt semibold, light tracking; the twin of `.section-label`.
struct SectionLabel: View {
    let title: String
    /// Headers that are too long for a compact width can opt into wrapping
    /// instead of being truncated mid-word.
    var lineLimit: Int = 1
    var body: some View {
        Text(title)
            .appFont(.system(size: 11, weight: .semibold))
            .tracking(0.66)
            .textCase(.uppercase)
            .foregroundStyle(Color.sectionText)
            .lineLimit(lineLimit)
            .fixedSize(horizontal: false, vertical: true)
    }
}

/// KPI tile label — sentence case above the figure ("Win rate"). Capitals
/// are `SectionLabel`'s, for section overlines; the twin of the web's KPI
/// strip label (12px, muted, one line).
struct KpiLabel: View {
    let title: String
    var body: some View {
        Text(title)
            .appFont(.system(size: 12))
            .foregroundStyle(Color.ink3)
            .lineLimit(1)
            .minimumScaleFactor(0.7)
    }
}

/// Ledger badge: a 6pt-radius tag on a tinted fill, no rule — the twin of the
/// web `Badge`. Gain and loss badges still carry their sign in the text.
struct SemanticBadge: View {
    let text: String
    var tint: Color = .brandIndigo
    var isPositive: Bool? = nil

    private var effectiveTint: Color {
        if let pos = isPositive {
            return pos ? Color.up : Color.down
        }
        return tint
    }

    var body: some View {
        Text(text)
            .appFont(.system(size: 12, weight: .semibold))
            .monospacedDigit()
            .foregroundStyle(effectiveTint)
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(effectiveTint.opacity(0.12), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
    }
}

extension Color {
    init(hex: UInt) {
        self.init(.sRGB, red: Double((hex >> 16) & 0xff) / 255, green: Double((hex >> 8) & 0xff) / 255,
                  blue: Double(hex & 0xff) / 255, opacity: 1)
    }
}

/// Compact, consistent empty-state shown inside a card body (muted icon + caption).
struct EmptyHint: View {
    let text: String
    var systemImage: String = "tray"
    var body: some View {
        VStack(spacing: 6) {
            Image(systemName: systemImage).appFont(.title3).foregroundStyle(.tertiary)
            Text(text).appFont(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 14)
    }
}

/// Subtle hover highlight for clickable list rows.
private struct RowHover: ViewModifier {
    @State private var hovering = false
    func body(content: Content) -> some View {
        content
            .background(hovering ? Color.inset : .clear,
                        in: RoundedRectangle(cornerRadius: 8))
            .onHover { hovering = $0 }
    }
}

extension View {
    func rowHover() -> some View { modifier(RowHover()) }
}

/// A unified modifier that applies the iOS 26 / macOS 16 Liquid Glass effect
/// if available, and falls back to a standard material or bar background otherwise.
struct LiquidGlassModifier: ViewModifier {
    var interactive: Bool = false

    func body(content: Content) -> some View {
        if #available(iOS 26.0, macOS 16.0, *) {
            if interactive {
                content.glassEffect(.regular.interactive())
            } else {
                content.glassEffect()
            }
        } else {
            if interactive {
                content
            } else {
                content.background(.bar)
            }
        }
    }
}

extension View {
    /// Applies the Liquid Glass container effect if supported by the OS,
    /// otherwise falls back to a standard bar background.
    func liquidGlass() -> some View {
        modifier(LiquidGlassModifier())
    }

    /// Applies the interactive Liquid Glass effect if supported by the OS.
    /// Use on buttons, toggles, and menus inside a glass container.
    func interactiveGlass() -> some View {
        modifier(LiquidGlassModifier(interactive: true))
    }

    /// Requests the decimal-pad keyboard for numeric text fields on iOS.
    /// No-op on macOS, where `keyboardType` is unavailable.
    @ViewBuilder func decimalKeyboard() -> some View {
        #if os(iOS)
        self.keyboardType(.decimalPad)
        #else
        self
        #endif
    }
}

// MARK: - Vault chrome

/// `.borderedProminent` with a label that stays readable on Vault's dark-mode
/// brass and green, which are too light for the system's white.
struct ProminentButtonStyle: PrimitiveButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        Prominent(configuration: configuration)
    }

    private struct Prominent: View {
        let configuration: Configuration
        @Environment(\.palette) private var palette
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            Button(role: configuration.role, action: configuration.trigger) {
                if palette == .vault && isEnabled {
                    configuration.label.foregroundStyle(Color.onBrand)
                } else {
                    configuration.label
                }
            }
            .buttonStyle(.borderedProminent)
        }
    }
}

extension PrimitiveButtonStyle where Self == ProminentButtonStyle {
    static var prominent: ProminentButtonStyle { ProminentButtonStyle() }
}

/// Vault's sidebar is a sunk panel; Ledger's is the system sidebar material.
private struct VaultSidebarGround: ViewModifier {
    @Environment(\.palette) private var palette
    func body(content: Content) -> some View {
        content
            .scrollContentBackground(palette == .vault ? .hidden : .automatic)
            .background { if palette == .vault { Color.sunk.ignoresSafeArea() } }
    }
}

extension View {
    func vaultSidebarGround() -> some View { modifier(VaultSidebarGround()) }
}
