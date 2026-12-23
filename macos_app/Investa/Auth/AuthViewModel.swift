import Foundation
import Combine

/// Owns authentication state: login, logout, session restore, and reacting to
/// 401s broadcast via `.authExpired`.
@MainActor
final class AuthViewModel: ObservableObject {
    enum State: Equatable {
        case checking      // restoring a saved session on launch
        case loggedOut
        case loggedIn(User)
    }

    @Published private(set) var state: State = .checking
    @Published var isSubmitting = false
    @Published var errorMessage: String?

    private let api: APIClient
    private var cancellable: AnyCancellable?
    private var isRestoring = false

    init(api: APIClient = .shared) {
        self.api = api
        cancellable = NotificationCenter.default
            .publisher(for: .authExpired)
            .receive(on: RunLoop.main)
            .sink { [weak self] note in self?.handleExpiry(rejected: note.object as? String) }
    }

    var currentUser: User? {
        if case .loggedIn(let user) = state { return user }
        return nil
    }

    /// A token is stored but the session is not restored: a launch that could
    /// not reach the server. `RootView` tries again when the app comes back to
    /// the front, so the login screen is not the only way out of it. A logout
    /// or an expiry deletes the token, so neither leaves this true.
    var canRetryRestore: Bool {
        state == .loggedOut && !isSubmitting && !isRestoring && KeychainStore.loadToken() != nil
    }

    /// If a token is stored, verify it via `/auth/me`: on launch, and again
    /// when the app returns to the front after a launch that could not reach
    /// the server. A retry leaves `state` at `.loggedOut` while it runs, so it
    /// does not take the login form away from someone typing in it.
    func restoreSession() async {
        guard let token = KeychainStore.loadToken() else {
            state = .loggedOut
            return
        }
        guard !isRestoring else { return }
        isRestoring = true
        defer { isRestoring = false }
        do {
            let user: User = try await api.get("/auth/me")
            // A login that went through while this was in flight owns the
            // session; this answer is about the token it replaced.
            guard currentUser == nil, KeychainStore.loadToken() == token else { return }
            errorMessage = nil
            state = .loggedIn(user)
        } catch {
            // The same: a retry timing out must not sign out a login that
            // succeeded in the meantime.
            guard currentUser == nil else { return }
            // Only the server can say a token is dead. A failure to reach it
            // (off the tailnet, backend restarting, a timeout) keeps the token,
            // so the session is restored without the password once it answers.
            if Self.invalidatesSession(error) {
                if KeychainStore.loadToken() == token { KeychainStore.deleteToken() }
            } else if !isSubmitting {
                errorMessage = (error as? APIError)?.errorDescription
            }
            state = .loggedOut
        }
    }

    /// Whether a failed `/auth/me` means the stored token is no longer good.
    /// A 401 does, and so does a body that is not a user: the route answers
    /// `200 null` for a token it does not accept. Transport failures and
    /// server errors say nothing about the token.
    nonisolated static func invalidatesSession(_ error: Error) -> Bool {
        guard let error = error as? APIError else { return false }
        switch error {
        case .unauthorized, .decoding: return true
        case .http, .transport, .invalidURL: return false
        }
    }

    func login(username: String, password: String) async {
        errorMessage = nil
        isSubmitting = true
        defer { isSubmitting = false }
        do {
            let token: Token = try await api.postForm(
                "/auth/login",
                fields: ["username": username, "password": password]
            )
            KeychainStore.saveToken(token.accessToken)
            let user: User = try await api.get("/auth/me")
            state = .loggedIn(user)
        } catch let error as APIError {
            errorMessage = error.errorDescription
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func register(username: String, password: String) async {
        errorMessage = nil
        isSubmitting = true
        defer { isSubmitting = false }
        struct Body: Encodable { let username: String; let password: String }
        do {
            // Create the account, then log in to obtain a token.
            let _: User = try await api.send(
                method: "POST", path: "/auth/register",
                body: Body(username: username, password: password)
            )
            await login(username: username, password: password)
        } catch let error as APIError {
            errorMessage = error.errorDescription
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    /// Returns nil on success, or an error message.
    func changePassword(current: String, new: String) async -> String? {
        struct Body: Encodable { let current_password: String; let new_password: String }
        do {
            let _: StatusResponse = try await api.send(
                method: "POST", path: "/auth/change-password",
                body: Body(current_password: current, new_password: new)
            )
            return nil
        } catch let error as APIError {
            return error.errorDescription
        } catch {
            return error.localizedDescription
        }
    }

    func logout() {
        KeychainStore.deleteToken()
        forgetUserData()
        state = .loggedOut
    }

    private func handleExpiry(rejected: String?) {
        guard case .loggedIn = state else { return }
        guard Self.expiresCurrentSession(rejectedAuthorization: rejected, currentToken: KeychainStore.loadToken()) else { return }
        KeychainStore.deleteToken()
        forgetUserData()
        errorMessage = "Your session expired. Please log in again."
        state = .loggedOut
    }

    /// Whether a 401 ends the session this device holds now. It does unless the
    /// rejected `Authorization` header names a different token: a request that
    /// was in flight across a new login (a session restore timing out, say)
    /// fails on the old token and must not sign out the new one. A 401 that
    /// names no credential keeps the old behaviour and ends the session.
    nonisolated static func expiresCurrentSession(rejectedAuthorization: String?, currentToken: String?) -> Bool {
        guard let rejectedAuthorization, let currentToken else { return true }
        return rejectedAuthorization == "Bearer \(currentToken)"
    }

    /// Drop what this device kept for the signed-out user. The in-memory state
    /// goes with the signed-in view tree; the chat history is on disk and would
    /// otherwise open in the next user's session.
    private func forgetUserData() {
        UserDefaults.standard.removeObject(forKey: AIChatViewModel.storageKey)
    }
}
