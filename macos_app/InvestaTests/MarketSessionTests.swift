import XCTest
@testable import Investa

/// `GET /market_status` gained `session` for the extended hours (04:00-20:00 ET).
/// These pin the decoding, the fallback for an older backend, and which sessions
/// keep the app refreshing. Mirrors `web_app/tests/unit/market-session.test.ts`.
final class MarketSessionTests: XCTestCase {

    private func decode(_ json: String) throws -> MarketStatusResponse {
        try JSONDecoder().decode(MarketStatusResponse.self, from: Data(json.utf8))
    }

    func testEachSessionDecodes() throws {
        XCTAssertEqual(try decode(#"{"is_open": false, "session": "pre", "is_trading": true}"#).session, .pre)
        XCTAssertEqual(try decode(#"{"is_open": true, "session": "regular", "is_trading": true}"#).session, .regular)
        XCTAssertEqual(try decode(#"{"is_open": false, "session": "post", "is_trading": true}"#).session, .post)
        XCTAssertEqual(try decode(#"{"is_open": false, "session": "closed", "is_trading": false}"#).session, .closed)
    }

    func testAnOlderBackendFallsBackToIsOpen() throws {
        XCTAssertEqual(try decode(#"{"is_open": true}"#).session, .regular)
        XCTAssertEqual(try decode(#"{"is_open": false}"#).session, .closed)
    }

    func testAnUnknownSessionFallsBackToIsOpen() throws {
        XCTAssertEqual(try decode(#"{"is_open": false, "session": "overnight"}"#).session, .closed)
    }

    func testOnlyClosedStopsTheRefresh() {
        XCTAssertTrue(MarketSession.pre.isTrading)
        XCTAssertTrue(MarketSession.regular.isTrading)
        XCTAssertTrue(MarketSession.post.isTrading)
        XCTAssertFalse(MarketSession.closed.isTrading)
    }

    func testLabelsMatchTheWebBadge() {
        XCTAssertEqual(MarketSession.regular.label, "LIVE")
        XCTAssertEqual(MarketSession.pre.label, "PRE-MARKET")
        XCTAssertEqual(MarketSession.post.label, "AFTER HOURS")
        XCTAssertEqual(MarketSession.closed.label, "CLOSED")
        XCTAssertEqual(MarketSession.post.accessibilityLabel, "After-hours trading")
    }
}

/// The intraday charts' session geometry and the live daily point. Mirrors
/// `web_app/tests/unit/market-session-charts.test.ts`.
final class SessionChartTests: XCTestCase {
    private func instant(_ iso: String) -> Date { ISO8601DateFormatter().date(from: iso)! }

    func testWindowsDecodeAndAnOlderBackendSendsNone() throws {
        let json = #"""
        {"is_open": false, "session": "post", "is_trading": true, "windows": [
          {"date": "2026-11-27", "session_start": "2026-11-27T04:00:00-05:00",
           "regular_open": "2026-11-27T09:30:00-05:00", "regular_close": "2026-11-27T13:00:00-05:00",
           "session_end": "2026-11-27T17:00:00-05:00"}]}
        """#
        let status = try JSONDecoder().decode(MarketStatusResponse.self, from: Data(json.utf8))
        XCTAssertEqual(status.windows.count, 1)
        XCTAssertEqual(status.windows[0].sessionEnd, instant("2026-11-27T22:00:00Z"))
        let old = try JSONDecoder().decode(MarketStatusResponse.self, from: Data(#"{"is_open": true}"#.utf8))
        XCTAssertTrue(old.windows.isEmpty)
    }

    func testTheDayIsNewYorksAndDefaultsTo4amTo8pm() throws {
        // 19:30 New York is already the next day in UTC.
        XCTAssertEqual(SessionChart.nyDay(instant("2026-12-09T00:30:00Z")), "2026-12-08")
        let w = try XCTUnwrap(SessionChart.window(for: instant("2026-12-08T15:00:00Z"), in: []))
        XCTAssertEqual(w.sessionStart, instant("2026-12-08T09:00:00Z"))
        XCTAssertEqual(w.regularOpen, instant("2026-12-08T14:30:00Z"))
        XCTAssertEqual(w.sessionEnd, instant("2026-12-09T01:00:00Z"))
    }

    func testTicksKeepTheOpenAndClose() throws {
        let w = try XCTUnwrap(SessionChart.defaultWindow("2026-12-08"))
        let ticks = SessionChart.ticks(w)
        XCTAssertTrue(ticks.contains(w.regularOpen))
        XCTAssertTrue(ticks.contains(w.regularClose))
        XCTAssertEqual(ticks.first, w.sessionStart)
        XCTAssertEqual(ticks.last, w.sessionEnd)
        // 10:00 and 16:00 New York crowd the open and the close.
        XCTAssertFalse(ticks.contains(instant("2026-12-08T15:00:00Z")))
    }

    func testExtendedRunsGroupConsecutiveBars() {
        let ts = ["12:00", "13:00", "14:00", "15:00", "20:00", "22:00", "23:00"].map { instant("2026-12-08T\($0):00Z") }
        // 12:00Z-14:00Z is 07:00-09:00 New York; 22:00Z-23:00Z is 17:00-18:00.
        XCTAssertEqual(SessionChart.extendedRuns(ts, windows: []), [0...2, 5...6])
    }

    func testTheLiveValueEndsADailySeries() {
        let series = [
            PerformancePoint(date: "2026-12-04", value: 100, twr: 0, drawdown: 0),
            PerformancePoint(date: "2026-12-07", value: 110, twr: 10, drawdown: 0),
        ]
        let added = PerformancePoint.withLiveDailyPoint(series, liveValue: 121, today: "2026-12-08")
        XCTAssertEqual(added.count, 3)
        XCTAssertEqual(added.last?.date, "2026-12-08")
        XCTAssertEqual(added.last?.twr ?? 0, 21, accuracy: 1e-9)

        let replaced = PerformancePoint.withLiveDailyPoint(added, liveValue: 99, today: "2026-12-08")
        XCTAssertEqual(replaced.count, 3)
        XCTAssertEqual(replaced.last?.value, 99)
        XCTAssertEqual(replaced.last?.twr ?? 0, -1, accuracy: 1e-9)

        XCTAssertEqual(PerformancePoint.withLiveDailyPoint(series, liveValue: nil, today: "2026-12-08").count, 2)
        XCTAssertEqual(PerformancePoint.withLiveDailyPoint(series, liveValue: 500, today: "2026-12-08").count, 2)
    }

    /// `/history` stamps a daily point at UTC midnight, so the stamp always
    /// carries a clock time. The bare dates above are not what the API sends.
    func testTheLiveValueEndsADailySeriesInTheHistoryPayloadShape() {
        let series = [
            PerformancePoint(date: "2026-12-04T00:00:00+00:00", value: 100, twr: 0, drawdown: 0),
            PerformancePoint(date: "2026-12-07T00:00:00+00:00", value: 110, twr: 10, drawdown: 0),
        ]
        // Pre-market: today is a new point.
        let added = PerformancePoint.withLiveDailyPoint(series, liveValue: 121, today: "2026-12-08")
        XCTAssertEqual(added.count, 3)
        XCTAssertEqual(added.last?.date, "2026-12-08")
        XCTAssertEqual(added.last?.value, 121)
        XCTAssertEqual(added.last?.twr ?? 0, 21, accuracy: 1e-9)
        XCTAssertNotNil(added.last?.parsedDate)

        // After hours: today's close is replaced, its stamp kept.
        let withToday = series + [PerformancePoint(date: "2026-12-08T00:00:00+00:00", value: 121, twr: 21, drawdown: 0)]
        let replaced = PerformancePoint.withLiveDailyPoint(withToday, liveValue: 99, today: "2026-12-08")
        XCTAssertEqual(replaced.count, 3)
        XCTAssertEqual(replaced.last?.date, "2026-12-08T00:00:00+00:00")
        XCTAssertEqual(replaced.last?.value, 99)
        XCTAssertEqual(replaced.last?.twr ?? 0, -1, accuracy: 1e-9)
    }

    func testAnIntradaySeriesIsLeftAlone() {
        for stamp in ["2026-12-08T15:30:00-05:00", "2026-12-08T20:30:00+00:00", "2026-12-08 20:30:00"] {
            let series = [
                PerformancePoint(date: "2026-12-07T00:00:00+00:00", value: 110, twr: 10, drawdown: 0),
                PerformancePoint(date: stamp, value: 112, twr: 12, drawdown: 0),
            ]
            let out = PerformancePoint.withLiveDailyPoint(series, liveValue: 121, today: "2026-12-08")
            XCTAssertEqual(out.count, 2, stamp)
            XCTAssertEqual(out.last?.value, 112, stamp)
        }
    }

    /// What `/history` sends today: a daily point at its 16:00 New York close.
    func testTheLiveValueEndsADailySeriesStampedAtTheClose() {
        let series = [
            PerformancePoint(date: "2026-12-04T21:00:00+00:00", value: 100, twr: 0, drawdown: 0),
            PerformancePoint(date: "2026-12-07T21:00:00+00:00", value: 110, twr: 10, drawdown: 0),
        ]
        XCTAssertFalse(PerformancePoint.isIntradaySeries(series))
        let out = PerformancePoint.withLivePoint(series, liveValue: 121, today: "2026-12-08")
        XCTAssertEqual(out.count, 3)
        XCTAssertEqual(out.last?.date, "2026-12-08")
        XCTAssertEqual(out.last?.twr ?? 0, 21, accuracy: 1e-9)
    }

    /// 1M, 3M and 6M step through the day: the live value is a point of its own.
    func testTheLiveValueEndsASeriesInHoursOnThisMoment() throws {
        let series = [
            PerformancePoint(date: "2026-12-07T21:00:00+00:00", value: 100, twr: 0, drawdown: -2),
            PerformancePoint(date: "2026-12-08T14:30:00+00:00", value: 108, twr: 8, drawdown: 0),
            PerformancePoint(date: "2026-12-08T15:30:00+00:00", value: 110, twr: 10, drawdown: -1),
        ]
        let now = try XCTUnwrap(ISO8601DateFormatter().date(from: "2026-12-08T15:50:00Z"))
        XCTAssertTrue(PerformancePoint.isIntradaySeries(series))
        let out = PerformancePoint.withLivePoint(series, liveValue: 99, today: "2026-12-08", now: now)
        XCTAssertEqual(out.count, 4)
        XCTAssertEqual(out.last?.parsedDate, now)
        XCTAssertEqual(out.last?.value, 99)
        XCTAssertEqual(out.last?.twr ?? 0, -1, accuracy: 1e-9)
        XCTAssertEqual(out.last?.drawdown ?? 0, -10.9, accuracy: 1e-9)
        for bad in [nil, 500.0] as [Double?] {
            XCTAssertEqual(PerformancePoint.withLivePoint(series, liveValue: bad, today: "2026-12-08", now: now).count, 3)
        }
    }

    func testAGraphInHoursIsLabelledByTheDay() throws {
        XCTAssertEqual([Period.oneMonth, .threeMonths, .sixMonths, .oneYear].map(\.interval), ["30m", "1h", "1h", "1d"])
        // 19:30 in New York is already the next day in UTC.
        let dates = try ["2026-12-07T21:00:00Z", "2026-12-08T00:30:00Z", "2026-12-08T14:30:00Z", "2026-12-08T15:30:00Z"]
            .map { try XCTUnwrap(ISO8601DateFormatter().date(from: $0)) }
        XCTAssertEqual(PerformanceChartView.dayStarts(dates), [0, 2])
        XCTAssertEqual(PerformanceChartView.xAxisLabel(for: dates[1], period: .oneMonth, stepsThroughDays: true), "07 Dec")
        XCTAssertEqual(PerformanceChartView.tooltipString(dates[2], intraday: true), "Tue, 08 Dec 9:30 AM")
        XCTAssertEqual(PerformanceChartView.tooltipString(dates[0], intraday: false), "07 Dec 2026")
    }
}
