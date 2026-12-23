import SwiftUI

/// Top-level router: shows a spinner while restoring the session, then either
/// the login screen or the dashboard.
struct RootView: View {
    @EnvironmentObject private var auth: AuthViewModel
    @Environment(\.scenePhase) private var scenePhase
    @State private var sharedURL: URL?
    @State private var shareRevision = UUID()

    var body: some View {
        Group {
            switch auth.state {
            case .checking:
                ProgressView("Loading…")
                    .macMinSize(width: 420, height: 320)
            case .loggedOut:
                LoginView()
            case .loggedIn(let user):
                SignedInRoot(sharedURL: sharedURL, revision: shareRevision)
                    .id(user.id)
            }
        }
        // App-wide typography bump on iOS: the UI is caption-heavy and runs
        // small, so lift every semantic font one Dynamic Type step (≈ +13%).
        // macOS ignores this modifier entirely — it has no Dynamic Type — and
        // gets its bump from `\.appFontScale` instead (see AppFont.swift).
        .dynamicTypeSize(.xLarge)
        .toastOverlay()
        .onOpenURL { url in if ViewNavigation(url: url) != nil { sharedURL = url; shareRevision = UUID() } }
        .task {
            await auth.restoreSession()
        }
        // A launch off the tailnet keeps the token but lands on the login
        // screen. Coming back to the app is the moment the server may be
        // reachable again, so try the token before asking for the password.
        .onChange(of: scenePhase) { _, phase in
            guard phase == .active, auth.canRetryRestore else { return }
            Task { await auth.restoreSession() }
        }
    }
}

/// The signed-in tree, owning one `AppState` per session.
///
/// `AppState` holds the user's accounts, selection, currency and headline
/// figures. It used to live on `RootView`, above the login switch, so it
/// outlived a logout: the next user to sign in inherited all of it — and with
/// it `didLoadSettings`, so their own settings were never fetched and their
/// dashboard was filtered by the previous user's account names.
private struct SignedInRoot: View {
    let sharedURL: URL?
    let revision: UUID
    @StateObject private var appState = AppState()

    var body: some View {
        MainView()
            .environmentObject(appState)
            .task(id: revision) {
                guard let sharedURL else { return }
                if !appState.didLoadSettings { await appState.loadSettings() }
                NotificationCenter.default.post(name: .openSharedView, object: sharedURL)
            }
    }
}
