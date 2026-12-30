import SwiftUI

/// System, Light, Dark and the two Vault themes, stored locally.
///
/// The first two `@AppStorage` keys are the app-wide appearance state read by
/// `MainView.preferredColorScheme`: `appearanceSet == false` means "follow the
/// system", and only once the user picks a side does `forceDark` decide it. `investa.palette` says which
/// design is drawn (`Palette`); System and the plain pair are Ledger.
enum AppearanceChoice: String, CaseIterable, Identifiable {
    case system, light, dark, vaultLight, vaultDark

    init(appearanceSet: Bool, forceDark: Bool, palette: Palette) {
        guard appearanceSet else { self = .system; return }
        switch palette {
        case .ledger: self = forceDark ? .dark : .light
        case .vault: self = forceDark ? .vaultDark : .vaultLight
        }
    }

    var isDark: Bool { self == .dark || self == .vaultDark }
    var palette: Palette { self == .vaultLight || self == .vaultDark ? .vault : .ledger }

    var id: String { rawValue }

    var label: String {
        switch self {
        case .system: return "System"
        case .light: return "Light"
        case .dark: return "Dark"
        case .vaultLight: return "Vault Light"
        case .vaultDark: return "Vault Dark"
        }
    }

    var icon: String {
        switch self {
        case .system: return "circle.lefthalf.filled"
        case .light: return "sun.max"
        case .dark: return "moon"
        case .vaultLight: return "sun.horizon"
        case .vaultDark: return "moon.stars"
        }
    }

    var hint: String {
        switch self {
        case .system: return "Follow the device appearance"
        case .light: return "Always use the light theme"
        case .dark: return "Always use the dark theme"
        case .vaultLight: return "Networth's light theme: warm paper, green ink and brass"
        case .vaultDark: return "Networth's dark theme: green-black ground and brass"
        }
    }
}

/// Appearance lives in Settings, not in the chrome: the theme is a preference
/// the user sets once, so it belongs beside the other preferences rather than
/// occupying a permanent slot in the sidebar footer and the control bar's
/// overflow menu. Mirrors `AppearanceTab.tsx` in the web app.
struct AppearanceSettingsView: View {
    var embedded: Bool = false

    @AppStorage("investa.forceDark") private var forceDark = false
    @AppStorage("investa.appearanceSet") private var appearanceSet = false
    @AppStorage(Palette.storageKey) private var storedPalette = Palette.ledger.rawValue
    @Environment(\.colorScheme) private var colorScheme

    private var choice: AppearanceChoice {
        AppearanceChoice(appearanceSet: appearanceSet, forceDark: forceDark,
                         palette: Palette(rawValue: storedPalette) ?? .ledger)
    }

    var body: some View {
        Group {
            if embedded {
                mainContent
            } else {
                ScrollView {
                    mainContent
                        .padding(16)
                }
                .navigationTitle("Appearance")
                #if os(iOS)
                .navigationBarTitleDisplayMode(.inline)
                #endif
            }
        }
    }

    private var mainContent: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 8) {
                SectionLabel(title: "Theme")
                Spacer(minLength: 0)
            }

            Text("Choose a light or dark theme, or follow whatever the device is set to. Vault is the design of the Networth app.")
                .appFont(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            // A row of chips rather than a segmented picker: it wraps to the
            // width it is given instead of demanding one.
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) { chips }
                VStack(alignment: .leading, spacing: 8) { chips }
            }

            if choice == .system {
                Text("Currently showing the \(colorScheme == .dark ? "dark" : "light") theme.")
                    .appFont(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(18)
        .card()
    }

    @ViewBuilder private var chips: some View {
        ForEach(AppearanceChoice.allCases) { option in
            chip(option)
        }
    }

    private func chip(_ option: AppearanceChoice) -> some View {
        let isActive = choice == option
        return Button {
            select(option)
        } label: {
            HStack(spacing: 6) {
                Image(systemName: option.icon)
                    .font(.system(size: 12, weight: .semibold))
                Text(option.label)
                    .appFont(.system(size: 12, weight: .semibold))
            }
            .lineLimit(1)
            .minimumScaleFactor(0.85)
            .foregroundStyle(isActive ? Color.brandInk : Color.secondary)
            .padding(.horizontal, 12)
            .frame(height: 32)
            .background(
                RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
                    .fill(isActive ? Color.brand.opacity(0.12) : Color.clear)
            )
            .overlay(
                RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
                    .strokeBorder(isActive ? Color.brand.opacity(0.25) : Color.cardBorder, lineWidth: 1)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(option.hint)
        .accessibilityAddTraits(isActive ? [.isSelected] : [])
    }

    private func select(_ option: AppearanceChoice) {
        appearanceSet = option != .system
        if option != .system { forceDark = option.isDark }
        storedPalette = option.palette.rawValue
    }
}
