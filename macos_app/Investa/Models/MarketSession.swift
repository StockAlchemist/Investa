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

/// `GET /market_status` -> `{ "is_open": bool, "session": "pre"|..., "is_trading": bool,
/// "windows": [...] }`. `is_open` still means the regular session. An older
/// backend sends only `is_open`, so `session` falls back to it; an unknown
/// session string does too. `windows` is empty from a backend that predates it.
struct MarketStatusResponse: Decodable, Sendable, Equatable {
    let isOpen: Bool
    let session: MarketSession
    let windows: [SessionWindow]

    private enum CodingKeys: String, CodingKey {
        case isOpen = "is_open"
        case session
        case windows
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        isOpen = try c.decode(Bool.self, forKey: .isOpen)
        let raw = try c.decodeIfPresent(String.self, forKey: .session)
        session = raw.flatMap(MarketSession.init(rawValue:)) ?? (isOpen ? .regular : .closed)
        windows = (try? c.decodeIfPresent([SessionWindow].self, forKey: .windows)) ?? []
    }
}

/// One NYSE trading day's sessions, as `/market_status` lists them: the
/// pre-market opens at `sessionStart` (04:00 New York), the regular session
/// runs `regularOpen`-`regularClose`, and after hours ends at `sessionEnd`
/// (20:00, or 17:00 after an early close). Mirrors `SessionWindow` in
/// `web_app/lib/market_session.ts`.
struct SessionWindow: Decodable, Sendable, Equatable {
    /// The market day, `yyyy-MM-dd`.
    let date: String
    let sessionStart: Date
    let regularOpen: Date
    let regularClose: Date
    let sessionEnd: Date

    private enum CodingKeys: String, CodingKey {
        case date
        case sessionStart = "session_start"
        case regularOpen = "regular_open"
        case regularClose = "regular_close"
        case sessionEnd = "session_end"
    }

    init(date: String, sessionStart: Date, regularOpen: Date, regularClose: Date, sessionEnd: Date) {
        self.date = date
        self.sessionStart = sessionStart
        self.regularOpen = regularOpen
        self.regularClose = regularClose
        self.sessionEnd = sessionEnd
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        func instant(_ key: CodingKeys) throws -> Date {
            let raw = try c.decode(String.self, forKey: key)
            guard let d = ISO8601DateFormatter().date(from: raw) else {
                throw DecodingError.dataCorruptedError(forKey: key, in: c, debugDescription: "Not an ISO 8601 instant: \(raw)")
            }
            return d
        }
        date = try c.decode(String.self, forKey: .date)
        sessionStart = try instant(.sessionStart)
        regularOpen = try instant(.regularOpen)
        regularClose = try instant(.regularClose)
        sessionEnd = try instant(.sessionEnd)
    }
}

/// The intraday charts' session geometry: the 1D axis runs over the whole
/// trading day (04:00-20:00 New York), pre-market and after hours sit on a
/// faint band, and 5D marks its extended stretches the same way. Mirrors the
/// helpers in `web_app/lib/market_session.ts`.
enum SessionChart {
    private static var nyCalendar: Calendar {
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = TimeZone(identifier: MarketTime.defaultTimeZoneIdentifier) ?? MarketTime.utc
        return cal
    }

    private static let nyDayFormatter = MarketTime.isoFormatter(timeZone: MarketTime.defaultZone)

    /// The market day an instant falls on, on New York's clock — a 19:30 bar
    /// is still that day, though it is the next one in UTC.
    static func nyDay(_ instant: Date) -> String {
        nyDayFormatter.string(from: instant)
    }

    /// 04:00 / 09:30 / 16:00 / 20:00 New York on `day`: what a backend that
    /// sends no windows gets.
    static func defaultWindow(_ day: String) -> SessionWindow? {
        let cal = nyCalendar
        let parts = day.split(separator: "-").compactMap { Int($0) }
        guard parts.count == 3 else { return nil }
        func at(_ h: Int, _ m: Int) -> Date? {
            cal.date(from: DateComponents(year: parts[0], month: parts[1], day: parts[2], hour: h, minute: m))
        }
        guard let s = at(4, 0), let o = at(9, 30), let c = at(16, 0), let e = at(20, 0) else { return nil }
        return SessionWindow(date: day, sessionStart: s, regularOpen: o, regularClose: c, sessionEnd: e)
    }

    /// The window of the day `instant` falls on, from the backend's list when
    /// it has that day (an early close included), else the default one.
    static func window(for instant: Date, in windows: [SessionWindow]) -> SessionWindow? {
        let day = nyDay(instant)
        return windows.first { $0.date == day } ?? defaultWindow(day)
    }

    /// The 1D axis ticks: every two hours from 04:00, plus the open, the close
    /// and the session's end; an even hour within 45 minutes of the open or the
    /// close is dropped so two labels don't collide.
    static func ticks(_ w: SessionWindow) -> [Date] {
        var out: [Date] = []
        var t = w.sessionStart
        while t <= w.sessionEnd {
            let nearOpen = abs(t.timeIntervalSince(w.regularOpen)) < 45 * 60
            let nearClose = abs(t.timeIntervalSince(w.regularClose)) < 45 * 60
            if !nearOpen && !nearClose { out.append(t) }
            t = t.addingTimeInterval(2 * 3600)
        }
        out.append(w.regularOpen)
        out.append(w.regularClose)
        if !out.contains(w.sessionEnd) { out.append(w.sessionEnd) }
        return Array(Set(out)).sorted()
    }

    /// True outside the regular session: pre-market or after hours.
    static func isExtended(_ instant: Date, windows: [SessionWindow]) -> Bool {
        guard let w = window(for: instant, in: windows) else { return false }
        return instant < w.regularOpen || instant > w.regularClose
    }

    /// Runs of consecutive extended-hours points, as index ranges into `dates`
    /// (more than one point each), for the 5D chart's bands.
    static func extendedRuns(_ dates: [Date], windows: [SessionWindow]) -> [ClosedRange<Int>] {
        var runs: [ClosedRange<Int>] = []
        var start: Int?
        for (i, d) in dates.enumerated() {
            if isExtended(d, windows: windows) {
                if start == nil { start = i }
            } else if let s = start {
                if i - 1 > s { runs.append(s...(i - 1)) }
                start = nil
            }
        }
        if let s = start, dates.count - 1 > s { runs.append(s...(dates.count - 1)) }
        return runs
    }
}
