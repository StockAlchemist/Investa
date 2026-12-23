import Foundation

/// `GET /api/markets/news`. Decoded tolerantly (fields may be missing/null).
struct MarketNewsItem: Decodable, Sendable, Identifiable {
    let title: String
    let summary: String
    let url: String
    let thumbnail: String?
    let provider: String
    let pubDate: String
    let symbol: String?

    init(from decoder: Decoder) throws {
        let raw = try decoder.singleValueContainer().decode([String: JSONValue].self)
        title = raw["title"]?.stringValue ?? ""
        summary = raw["summary"]?.stringValue ?? ""
        url = raw["url"]?.stringValue ?? ""
        thumbnail = raw["thumbnail"]?.stringValue
        provider = raw["provider"]?.stringValue ?? ""
        pubDate = raw["pub_date"]?.stringValue ?? ""
        symbol = raw["symbol"]?.stringValue
    }

    /// Stable identity (url may repeat/empty, so fall back to a composite).
    var id: String { url.isEmpty ? "\(title)|\(provider)|\(pubDate)" : url }
}

extension MarketNewsItem {
    /// How long ago the story was published — "just now", "12m ago", "3h ago",
    /// "2d ago" — which is how every news card dates it (the web's `timeAgo`).
    /// Empty when the stamp cannot be read; never the raw ISO string.
    var timeAgo: String { Self.timeAgo(pubDate) }

    static func timeAgo(_ iso: String, now: Date = Date()) -> String {
        let f = ISO8601DateFormatter()
        guard let d = f.date(from: iso) ?? f.date(from: iso + "Z") else { return "" }
        let m = Int(now.timeIntervalSince(d) / 60)
        if m < 1 { return "just now" }; if m < 60 { return "\(m)m ago" }
        let h = m / 60; if h < 24 { return "\(h)h ago" }
        return "\(h / 24)d ago"
    }
}

/// One index quote from `GET /api/indices` (values keyed by index id).
/// Decoded tolerantly; includes a short sparkline series when present.
struct IndexQuote: Decodable, Sendable, Identifiable, Equatable {
    let name: String?
    let price: Double?
    let change: Double?
    let changesPercentage: Double?
    let sparkline: [Double]
    /// The `/indices` map key (e.g. `.DJI`), used to fetch this index's history.
    var key: String?

    init(from decoder: Decoder) throws {
        let raw = try decoder.singleValueContainer().decode([String: JSONValue].self)
        name = raw["name"]?.stringValue
        price = raw["price"]?.doubleValue
        change = raw["change"]?.doubleValue
        changesPercentage = raw["changesPercentage"]?.doubleValue
        sparkline = raw["sparkline"]?.arrayValue?.compactMap { $0.doubleValue } ?? []
    }

    var id: String { name ?? UUID().uuidString }
}
