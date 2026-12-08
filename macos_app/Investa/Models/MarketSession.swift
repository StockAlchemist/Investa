import Foundation

/// Which US trading session is running now, as `GET /market_status` reports it.
/// Mirrors `web_app/lib/market_session.ts`.
///
/// Yahoo quotes the pre-market (04:00-09:30 ET) and after hours (16:00-20:00 ET),
/// so prices move then and the app keeps refreshing. Overnight (20:00-04:00 ET)
/// has no data source yet and reads as closed.
enum MarketSession: String, Decodable, Sendable, Equatable {
    case pre, regular, post, closed

    /// True while quotes move: the regular session or either extended session.
    var isTrading: Bool { self != .closed }

    /// Short label for the header badge.
    var label: String {
        switch self {
        case .regular: return "LIVE"
        case .pre: return "PRE-MARKET"
        case .post: return "AFTER HOURS"
        case .closed: return "CLOSED"
        }
    }

    /// Spoken label for the compact status dot.
    var accessibilityLabel: String {
        switch self {
        case .regular: return "Market open"
        case .pre: return "Pre-market trading"
        case .post: return "After-hours trading"
        case .closed: return "Market closed"
        }
    }
}

/// `GET /market_status` -> `{ "is_open": bool, "session": "pre"|..., "is_trading": bool }`.
/// `is_open` still means the regular session. An older backend sends only
/// `is_open`, so `session` falls back to it; an unknown session string does too.
struct MarketStatusResponse: Decodable, Sendable, Equatable {
    let isOpen: Bool
    let session: MarketSession

    private enum CodingKeys: String, CodingKey {
        case isOpen = "is_open"
        case session
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        isOpen = try c.decode(Bool.self, forKey: .isOpen)
        let raw = try c.decodeIfPresent(String.self, forKey: .session)
        session = raw.flatMap(MarketSession.init(rawValue:)) ?? (isOpen ? .regular : .closed)
    }
}
