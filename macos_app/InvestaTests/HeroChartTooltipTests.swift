import XCTest
@testable import Investa

/// The hero chart's hover card names the moment under the cursor. The failure
/// is silent and time-zone shaped: a zoneless intraday timestamp read on the
/// device clock puts the New York open at 02:30 for a reader in Bangkok.
final class HeroChartTooltipTests: XCTestCase {

    func testZonelessIntradayTimestampIsUTCShownOnTheMarketClock() {
        // 14:30 UTC is 10:30 in New York (EDT) on 24 Sep 2026.
        XCTAssertEqual(PortfolioHeroCard.pointLabel("2026-09-24 14:30:00", weekday: true), "Thu, 24 Sep 10:30 AM")
    }

    func testOffsetTimestampKeepsItsOwnZone() {
        XCTAssertEqual(PortfolioHeroCard.pointLabel("2026-09-24T10:30:00-04:00", weekday: true), "Thu, 24 Sep 10:30 AM")
        XCTAssertEqual(PortfolioHeroCard.pointLabel("2026-09-24T14:30:00Z", weekday: false), "24 Sep 10:30 AM")
    }

    func testDailyPointIsACalendarDay() {
        XCTAssertEqual(PortfolioHeroCard.pointLabel("2026-09-24", weekday: true), "24 Sep 2026")
    }

    func testMTDPrefersItsHalfHourlyHistoryAndFallsBackToDaily() {
        func point(_ date: String) -> PerformancePoint {
            PerformancePoint(date: date, value: 1, twr: nil, drawdown: nil)
        }
        let close = point("2026-11-30T21:00:00Z"), step = point("2026-12-01T14:30:00Z")
        let daily = [point("2026-11-27T21:00:00Z"), close, point("2026-12-01T21:00:00Z")]
        // Its own first point is a half-hour bar, which the daily close replaces.
        let fine = [point("2026-11-30T20:59:00Z"), step]
        let cutoff = ISO8601DateFormatter().date(from: "2026-12-01T00:00:00Z")!
        func dates(_ period: HeroPeriod, mtd: [PerformancePoint], long: [PerformancePoint]? = nil) -> [String] {
            PortfolioHeroCard.history(for: period, wtd: [], mtd: mtd, long: long ?? daily, cutoff: cutoff).map(\.date)
        }
        XCTAssertEqual(dates(.mtd, mtd: fine), [close.date, step.date])
        XCTAssertEqual(dates(.mtd, mtd: fine, long: []), fine.map(\.date))
        XCTAssertEqual(dates(.mtd, mtd: []), daily.map(\.date))
        XCTAssertEqual(dates(.ytd, mtd: fine), daily.map(\.date))
    }
}
