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
