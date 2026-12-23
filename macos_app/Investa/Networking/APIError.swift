import Foundation

enum APIError: LocalizedError {
    /// HTTP 401 — token missing/expired/invalid. Triggers a logout.
    case unauthorized
    /// A non-2xx response other than 401. Carries status and any `detail` text.
    case http(status: Int, detail: String?)
    /// Networking failure (no connection, backend not running, timeout, …).
    case transport(underlying: Error)
    /// Response body could not be decoded into the expected type.
    case decoding(underlying: Error)
    /// The configured base URL is malformed.
    case invalidURL

    var errorDescription: String? {
        switch self {
        case .unauthorized:
            return "Your session has expired. Please log in again."
        case .http(let status, let detail):
            return detail ?? "Request failed (HTTP \(status))."
        case .transport:
            return "Couldn't reach the Investa backend. Is the server running on the configured address?"
        case .decoding:
            return "Received an unexpected response from the server."
        case .invalidURL:
            return "The server address is invalid."
        }
    }

    /// True when the user has already been told: `APIClient` raises a toast
    /// for a connection failure and for a 5xx, and a 401 ends the session with
    /// its own message. A screen that printed these as well would say them twice.
    var isAnnouncedByClient: Bool {
        switch self {
        case .unauthorized, .transport: return true
        case .http(let status, _): return status >= 500 || status < 0
        case .decoding, .invalidURL: return false
        }
    }

    /// What a screen prints for a failed load: the reason nothing else reports
    /// (a 4xx with the server's own message, an unreadable body), and nil for a
    /// failure that is already announced or for a load that was only cancelled.
    static func screenMessage(for error: Error) -> String? {
        if error is CancellationError { return nil }
        guard let apiError = error as? APIError else { return error.localizedDescription }
        return apiError.isAnnouncedByClient ? nil : apiError.errorDescription
    }
}
