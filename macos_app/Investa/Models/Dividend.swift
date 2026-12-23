import Foundation

/// A dividend record from `GET /api/dividends`.
struct Dividend: Codable, Sendable, Identifiable {
    let date: String
    let symbol: String
    let account: String
    let localCurrency: String
    let amountLocal: Double
    let fxRate: Double?
    let amountDisplay: Double
    let taxLocal: Double?
    let taxDisplay: Double?

    enum CodingKeys: String, CodingKey {
        case date = "Date"
        case symbol = "Symbol"
        case account = "Account"
        case localCurrency = "LocalCurrency"
        case amountLocal = "DividendAmountLocal"
        case fxRate = "FXRateUsed"
        case amountDisplay = "DividendAmountDisplayCurrency"
        case taxLocal = "TaxAmountLocal"
        case taxDisplay = "TaxAmountDisplayCurrency"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        date = try c.decodeIfPresent(String.self, forKey: .date) ?? ""
        symbol = try c.decodeIfPresent(String.self, forKey: .symbol) ?? ""
        account = try c.decodeIfPresent(String.self, forKey: .account) ?? ""
        localCurrency = try c.decodeIfPresent(String.self, forKey: .localCurrency) ?? "USD"
        amountLocal = try c.decodeIfPresent(Double.self, forKey: .amountLocal) ?? 0
        fxRate = try c.decodeIfPresent(Double.self, forKey: .fxRate)
        amountDisplay = try c.decodeIfPresent(Double.self, forKey: .amountDisplay) ?? 0
        taxLocal = try c.decodeIfPresent(Double.self, forKey: .taxLocal)
        taxDisplay = try c.decodeIfPresent(Double.self, forKey: .taxDisplay)
    }

    var id: String { "\(date)|\(symbol)|\(account)|\(amountLocal)" }
}

/// The windows the income tiles measure: this year to date, the same stretch
/// of last year, and the trailing twelve months — the twin of
/// `web_app/lib/income_window.ts`.
///
/// Reckoned on the market's clock and compared as `yyyy-MM-dd` day strings.
/// The device's `Date()` is up to a day ahead of New York, and a calendar day
/// parsed at UTC midnight read back through the device's calendar is the day
/// before for a reader west of UTC.
struct IncomeDayWindow {
    private let year: String
    private let priorYear: String
    /// Today's month and day in the prior year. On 29 Feb this names a day
    /// that does not exist, which still sorts where it should.
    private let yearAgo: String

    /// `today` is a `yyyy-MM-dd` market day; a parameter for tests.
    init(today: String = MarketTime.todayISO()) {
        year = String(today.prefix(4))
        priorYear = String((Int(year) ?? 0) - 1)
        yearAgo = priorYear + today.dropFirst(4)
    }

    /// The `yyyy-MM-dd` day of a dividend's date, or nil if it carries none.
    static func day(_ date: String) -> String? {
        MarketTime.calendarDay(date) == nil ? nil : String(date.prefix(10))
    }

    /// Paid in the current market year.
    func isYTD(_ day: String) -> Bool { day.hasPrefix(year) }
    /// Paid last year, no later than today's date in it.
    func isPriorYTD(_ day: String) -> Bool { day.hasPrefix(priorYear) && day <= yearAgo }
    /// Paid after today's date last year.
    func isTrailing12M(_ day: String) -> Bool { day > yearAgo }
}
