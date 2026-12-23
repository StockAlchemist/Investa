import XCTest
@testable import Investa

/// `DD MMM YYYY` is the app's one date notation. These pin it, because the
/// failure mode is silent: `dateStyle = .medium` compiles, looks right on the
/// developer's US-locale machine, and renders "Jul 29, 2026" or "29/07/2026"
/// depending on who is holding the phone.
final class MarketTimeFormatTests: XCTestCase {

    func testFullDateIsDayMonthYear() {
        XCTAssertEqual(MarketTime.formatted("2026-07-29"), "29 Jul 2026")
        XCTAssertEqual(MarketTime.formatted("2024-01-15"), "15 Jan 2024")
    }

    func testDayIsZeroPaddedSoColumnsAlign() {
        XCTAssertEqual(MarketTime.formatted("2026-03-05"), "05 Mar 2026")
    }

    func testDatetimeStringsUseTheirCalendarDay() {
        XCTAssertEqual(MarketTime.formatted("2026-07-29T14:30:00Z"), "29 Jul 2026")
    }

    func testShortFormKeepsTheDayFirstOrder() {
        // Dropping the year must not reorder what is left into "Jul 29".
        XCTAssertEqual(MarketTime.shortDay("2026-07-29"), "29 Jul")
        XCTAssertEqual(MarketTime.shortDay("2026-03-05"), "05 Mar")
    }

    func testMonthYearHasNoDayToPlace() {
        XCTAssertEqual(MarketTime.monthYear("2026-07-29"), "Jul 2026")
    }

    func testMonthInitialIsTheInitialAndNotACutAbbreviation() {
        XCTAssertEqual(MarketTime.monthInitial("2026-09-01"), "S")
        XCTAssertEqual(MarketTime.monthInitial("2026-06-15"), "J")
        // The whole run, which is what a narrow axis draws.
        let months = (1...12).map { MarketTime.monthInitial(String(format: "2026-%02d-01", $0)) }
        XCTAssertEqual(months, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    }

    func testMonthInitialAcceptsABucketKey() {
        // `projected_income` keys its months "yyyy-MM", with no day to parse.
        XCTAssertEqual(MarketTime.monthInitial("2026-09"), "S")
    }

    func testMonthInitialLeavesNonDatesAlone() {
        XCTAssertEqual(MarketTime.monthInitial("Portfolio"), "Portfolio")
    }

    func testNonDatesPassThroughUnchanged() {
        // A label that isn't a date must not be mangled into one.
        XCTAssertEqual(MarketTime.formatted("—"), "—")
        XCTAssertEqual(MarketTime.formatted(""), "")
    }

    func testACalendarDayDoesNotSlideForViewersWestOfUTC() {
        // Date-only strings are days, not instants: rendered in the viewer's
        // zone, 2026-01-01 becomes 31 Dec for anyone west of UTC.
        let day = try? XCTUnwrap(MarketTime.calendarDay("2026-01-01"))
        guard let day else { return }
        XCTAssertEqual(MarketTime.formatted(day), "01 Jan 2026")
    }

    // MARK: The year is the market's, not the device's

    func testTheDisplayLocaleDropsADeviceEraCalendar() {
        // A device set to a Thai region reckons in the Buddhist era, which would
        // date a trade filed in 2018 to 2561.
        let thai = MarketTime.gregorianLocale(Locale(identifier: "en_TH"))
        XCTAssertEqual(thai.calendar.identifier, .gregorian)
        XCTAssertEqual(MarketTime.displayLocale.calendar.identifier, .gregorian)
    }

    func testTheDisplayLocaleKeepsTheReaderSLanguage() {
        // Only the calendar is swapped: month names still come from the reader's
        // own locale, which is the half of the notation that stays localized.
        let thai = MarketTime.gregorianLocale(Locale(identifier: "en_TH"))
        XCTAssertEqual(thai.language.languageCode, Locale.Language(identifier: "en").languageCode)
        XCTAssertEqual(thai.region, Locale.Region("TH"))
    }

    func testAFormatterNamesTheGregorianYearUnderAnEraLocale() {
        // The chart tooltip that reported this: "Thu, 23 Aug 2561" for a day
        // every exchange calls 2018.
        let f = MarketTime.formatter("EEE, dd MMM yyyy", timeZone: TimeZone(identifier: "UTC"))
        f.locale = MarketTime.gregorianLocale(Locale(identifier: "en_TH"))
        let day = try? XCTUnwrap(MarketTime.calendarDay("2018-08-23"))
        guard let day else { return }
        let rendered = f.string(from: day)
        XCTAssertTrue(rendered.hasSuffix("2018"), rendered)
        XCTAssertFalse(rendered.contains("2561"), rendered)
    }

    func testTheWireFormatterWritesAGregorianISODay() {
        // This one is not a notation but a payload: a Buddhist year here posts
        // "2561-08-23" to the backend and stores a trade 543 years out.
        let f = MarketTime.isoFormatter(timeZone: TimeZone(identifier: "UTC"))
        let day = try? XCTUnwrap(MarketTime.calendarDay("2018-08-23"))
        guard let day else { return }
        XCTAssertEqual(f.string(from: day), "2018-08-23")
        XCTAssertEqual(f.calendar.identifier, .gregorian)
    }

    func testTransactionsShowTheNotationNotTheRawISOString() {
        let tx = Transaction(
            id: nil, date: "2024-01-15", account: "IBKR", symbol: "GOOG",
            type: "Buy", quantity: 10, pricePerShare: 100, commission: 0,
            totalAmount: 1000, localCurrency: "USD"
        )
        XCTAssertEqual(tx.displayDate, "15 Jan 2024")
    }
}

/// Long-term means held *more than* a year — the twin of the web's
/// `tests/unit/tax_lots.test.ts`, so both clients flip a lot on the same day.
final class MarketTimeLongTermTests: XCTestCase {

    private func day(_ iso: String) -> Date { MarketTime.calendarDay(iso)! }
    private func iso(_ d: Date?) -> String? { d.map { MarketTime.isoFormatter(timeZone: MarketTime.utc).string(from: $0) } }

    func testLongTermBeginsTheDayAfterTheAnniversary() {
        XCTAssertEqual(iso(MarketTime.longTermDate("2025-03-10")), "2026-03-11")
        XCTAssertEqual(iso(MarketTime.longTermDate("2025-12-31")), "2027-01-01")
    }

    func testALeapDayInTheHoldingYearCostsNothing() {
        // 365 days after 1 Feb 2024 is 31 Jan 2025 — two days early.
        XCTAssertEqual(iso(MarketTime.longTermDate("2024-02-01")), "2025-02-02")
    }

    func testALeapDayPurchaseAnchorsOn28February() {
        XCTAssertEqual(iso(MarketTime.longTermDate("2024-02-29")), "2025-03-01")
    }

    func testTheAnniversaryItselfIsStillShortTerm() {
        XCTAssertEqual(MarketTime.daysUntilLongTerm("2025-03-10", from: day("2026-03-10")), 1)
        XCTAssertEqual(MarketTime.daysUntilLongTerm("2025-03-10", from: day("2026-03-11")), 0)
        XCTAssertNil(MarketTime.daysUntilLongTerm("not a date", from: day("2026-03-11")))
    }

    // MARK: Returns bar titles

    func testRunningYearIsYTDAndAFinishedOneItsNumber() {
        XCTAssertEqual(MarketTime.returnPeriodTitle("2026-12-31", period: "Y", today: "2026-11-10"), "2026 YTD")
        XCTAssertEqual(MarketTime.returnPeriodTitle("2025-12-31", period: "Y", today: "2026-11-10"), "2025")
    }

    func testRunningMonthIsMTD() {
        XCTAssertEqual(MarketTime.returnPeriodTitle("2026-11-30", period: "M", today: "2026-11-10"), "Nov 2026 MTD")
        XCTAssertEqual(MarketTime.returnPeriodTitle("2026-10-31", period: "M", today: "2026-11-10"), "Oct 2026")
    }

    func testRunningWeekIsNamedFromItsMonday() {
        // Weeks are labelled by their Friday; 13 Nov 2026's week opened on 09 Nov.
        XCTAssertEqual(MarketTime.returnPeriodTitle("2026-11-13", period: "W", today: "2026-11-10"),
                       "Week of 09 Nov 2026 WTD")
        XCTAssertEqual(MarketTime.returnPeriodTitle("2026-11-06", period: "W", today: "2026-11-10"), "06 Nov 2026")
    }

    func testPeriodEndingTodayIsStillRunning() {
        XCTAssertEqual(MarketTime.returnPeriodTitle("2026-12-31", period: "Y", today: "2026-12-31"), "2026 YTD")
        XCTAssertEqual(MarketTime.returnPeriodTitle("2026-12-31", period: "Y", today: "2027-01-01"), "2026")
    }

    func testDaysAreLeftAlone() {
        XCTAssertEqual(MarketTime.returnPeriodTitle("2026-11-09", period: "D", today: "2026-11-10"), "09 Nov 2026")
    }

    // MARK: Calendar days on an axis and in a sheet

    /// The position-history points are calendar days at UTC midnight. Read on
    /// New York's clock they fall on the evening before, which labelled the
    /// axis a day early and, at a month's start, a month early.
    func testPositionHistoryAxisLabelsTheDayThePointIsOn() throws {
        let newYear = try XCTUnwrap(MarketTime.calendarDay("2026-01-01"))
        XCTAssertEqual(PositionHistoryChartView.formatXDate(newYear, period: "1y"), "Jan 2026")
        XCTAssertEqual(PositionHistoryChartView.formatXDate(newYear, period: "all"), "Jan 2026")
        XCTAssertEqual(PositionHistoryChartView.formatXDate(newYear, period: "1m"), "01 Jan")
        let aug = try XCTUnwrap(MarketTime.calendarDay("2026-08-05"))
        XCTAssertEqual(PositionHistoryChartView.formatXDate(aug, period: "3M"), "05 Aug")
    }

    /// The insights sheet's "Acquired" date: an ISO day must print as itself
    /// on a device east of UTC, where parsing it at local midnight and printing
    /// in UTC gave the day before.
    func testAnISODayPrintsAsItselfOnABangkokDevice() {
        let original = NSTimeZone.default
        NSTimeZone.default = TimeZone(identifier: "Asia/Bangkok")!
        defer { NSTimeZone.default = original }
        XCTAssertEqual(MarketTime.formatted("2026-03-10"), "10 Mar 2026")
        // The portfolio review's stamp is on New York's clock: its day is its own.
        XCTAssertEqual(MarketTime.formatted("2026-08-05T13:30:00.123456-04:00"), "05 Aug 2026")
    }

    // MARK: News cards

    func testNewsIsDatedByHowLongAgoNeverByItsRawStamp() throws {
        let now = try XCTUnwrap(ISO8601DateFormatter().date(from: "2026-08-05T15:00:00Z"))
        XCTAssertEqual(MarketNewsItem.timeAgo("2026-08-05T14:59:40+00:00", now: now), "just now")
        XCTAssertEqual(MarketNewsItem.timeAgo("2026-08-05T14:30:00+00:00", now: now), "30m ago")
        XCTAssertEqual(MarketNewsItem.timeAgo("2026-08-05T09:30:00-04:00", now: now), "1h ago")
        XCTAssertEqual(MarketNewsItem.timeAgo("2026-08-03T15:00:00+00:00", now: now), "2d ago")
        // A stamp with no zone is read as UTC; one that is not a stamp is dropped.
        XCTAssertEqual(MarketNewsItem.timeAgo("2026-08-05T12:00:00", now: now), "3h ago")
        XCTAssertEqual(MarketNewsItem.timeAgo("Wed, 05 Aug 2026", now: now), "")
    }

    // MARK: Income windows

    func testIncomeWindowsAreDayStringsOnTheMarketYear() {
        let win = IncomeDayWindow(today: "2026-12-23")
        XCTAssertTrue(win.isYTD("2026-01-01"), "a New Year's Day dividend belongs to its own year")
        XCTAssertFalse(win.isYTD("2025-12-31"))
        XCTAssertTrue(win.isPriorYTD("2025-12-23"))
        XCTAssertFalse(win.isPriorYTD("2025-12-24"))
        XCTAssertFalse(win.isPriorYTD("2024-06-30"))
        XCTAssertFalse(win.isTrailing12M("2025-12-23"))
        XCTAssertTrue(win.isTrailing12M("2025-12-24"))

        let leap = IncomeDayWindow(today: "2028-02-29")
        XCTAssertTrue(leap.isPriorYTD("2027-02-28"))
        XCTAssertFalse(leap.isPriorYTD("2027-03-01"))
        XCTAssertTrue(leap.isTrailing12M("2027-03-01"))

        XCTAssertEqual(IncomeDayWindow.day("2026-01-01 00:00:00"), "2026-01-01")
        XCTAssertNil(IncomeDayWindow.day("NaT"))
    }
}
