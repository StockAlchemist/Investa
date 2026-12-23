import Foundation

/// One point in the `GET /api/history` performance series. Beyond the typed
/// fields, the endpoint returns dynamic benchmark keys (one per benchmark
/// symbol), so the raw map is retained for overlay access.
struct PerformancePoint: Codable, Sendable, Identifiable {
    let date: String
    let value: Double
    let twr: Double?
    let drawdown: Double?
    let raw: [String: JSONValue]

    enum CodingKeys: String, CodingKey {
        case date = "date"
        case value = "value"
        case twr = "twr"
        case drawdown = "drawdown"
    }

    init(from decoder: Decoder) throws {
        let map = try decoder.singleValueContainer().decode([String: JSONValue].self)
        raw = map
        date = map["date"]?.stringValue ?? ""
        value = map["value"]?.doubleValue ?? 0
        twr = map["twr"]?.doubleValue
        drawdown = map["drawdown"]?.doubleValue
    }

    init(date: String, value: Double, twr: Double?, drawdown: Double?, raw: [String: JSONValue] = [:]) {
        self.date = date
        self.value = value
        self.twr = twr
        self.drawdown = drawdown
        self.raw = raw
    }

    /// A daily series with the live portfolio value at its end — the twin of
    /// `withLiveDailyPoint` in `web_app/lib/market_session.ts`.
    ///
    /// Daily points are official closes: in pre-market the series stops at the
    /// previous session, and in after hours today's point is the 16:00 close
    /// while the headline already quotes the extended-hours value. The live
    /// value replaces today's point if there is one, else becomes a new point
    /// dated `today`. The TWR moves with the value; benchmarks are left off the
    /// new point rather than invented. Unchanged when the value is missing, the
    /// last point is intraday, or the value is more than 25% from the last
    /// point (a sign they are not the same portfolio).
    static func withLiveDailyPoint(_ points: [PerformancePoint], liveValue: Double?, today: String) -> [PerformancePoint] {
        guard let live = liveValue, live.isFinite, live > 0, let last = points.last,
              isDailyStamp(last.date), last.value > 0 else { return points }
        let lastDay = String(last.date.prefix(10))
        guard lastDay <= today else { return points }
        let sameDay = lastDay == today
        let ref = sameDay ? (points.count >= 2 ? points[points.count - 2] : nil) : last
        guard let ref, ref.value > 0, abs(live / last.value - 1) <= 0.25 else { return points }
        let factor = (1 + (ref.twr ?? 0) / 100) * (live / ref.value)
        let head = sameDay ? Array(points.dropLast()) : points
        let peak = max(factor, head.map { 1 + ($0.twr ?? 0) / 100 }.max() ?? factor)
        let date = sameDay ? last.date : today
        let twr = (factor - 1) * 100
        let drawdown: Double? = last.drawdown == nil ? nil : (factor / peak - 1) * 100
        var raw: [String: JSONValue] = sameDay ? last.raw : [:]
        raw["date"] = .string(date)
        raw["value"] = .double(live)
        raw["twr"] = .double(twr)
        raw["drawdown"] = drawdown.map { JSONValue.double($0) }
        let point = PerformancePoint(date: date, value: live, twr: twr, drawdown: drawdown, raw: raw)
        return head + [point]
    }

    /// Whether a point's date is a daily one: a bare `yyyy-MM-dd`, or that day
    /// at UTC midnight, which is the shape `/history` sends
    /// (`2026-12-07T00:00:00+00:00`). Looking for a colon is not the test: the
    /// daily stamp has one.
    static func isDailyStamp(_ date: String) -> Bool {
        guard date.count >= 10 else { return false }
        let tail = String(date.dropFirst(10))
        return tail.isEmpty || ["T00:00:00", "T00:00:00Z", "T00:00:00+00:00", " 00:00:00"].contains(tail)
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        try c.encode(raw)
    }

    func benchmark(_ key: String) -> Double? { raw[key]?.doubleValue }

    /// Historical FX multiplier (local default currency -> display currency) for
    /// this point. Present only when the display currency differs from the
    /// portfolio's base currency; drives the FX overlay on the performance graph.
    var fxRate: Double? { raw["fx_rate"]?.doubleValue }

    var id: String { date }

    /// Parsed `Date` for charting; backend dates are `yyyy-MM-dd` (daily) or a
    /// full intraday timestamp (`yyyy-MM-dd HH:mm:ss`) for the 1D/5D periods.
    var parsedDate: Date? {
        if date.count > 10 {
            return PerformancePoint.intradayFormatter.date(from: date)
                ?? ISO8601DateFormatter().date(from: date)
                ?? PerformancePoint.dayFormatter.date(from: String(date.prefix(10)))
        }
        return PerformancePoint.dayFormatter.date(from: String(date.prefix(10)))
    }

    private static let dayFormatter: DateFormatter = MarketTime.isoFormatter(timeZone: MarketTime.utc)
    private static let intradayFormatter: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd HH:mm:ss"
        return f
    }()
}

/// What the performance graph plots, named and ordered as the web's picker.
enum PerformanceView: String, CaseIterable, Identifiable {
    case twr = "Return %"
    case value = "Value"
    case drawdown = "Drawdown"
    var id: String { rawValue }
}
