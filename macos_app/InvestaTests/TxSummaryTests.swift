import XCTest
@testable import Investa

/// The twin of the web's `tests/unit/tx_summary.test.ts`.
final class TxSummaryTests: XCTestCase {
    private func tx(_ type: String, _ amount: Double, _ currency: String = "USD", commission: Double = 0) -> Transaction {
        Transaction(id: nil, date: "2026-01-15", account: "Taxable", symbol: "$CASH", type: type,
                    quantity: 1, pricePerShare: 1, commission: commission, totalAmount: amount,
                    localCurrency: currency)
    }

    func testGroupsAddUpToTheTotal() {
        let s = TxSummary([
            tx("Buy", -100), tx("Sell", 50), tx("Dividend", 5), tx("Interest", 1), tx("Deposit", 200),
            tx("Withdrawal", -20), tx("Tax", -1), tx("Fees", -2), tx("Transfer", 10), tx("Split", 0),
        ], preferredCurrency: "USD")
        XCTAssertEqual(s.other, 4)
        XCTAssertEqual(s.buy + s.sell + s.dividend + s.interest + s.deposit + s.withdrawal + s.other, s.total)
    }

    func testNetsCashPerCurrencyLeavingTradesAndTransfersOut() {
        let s = TxSummary([
            tx("Deposit", 1000), tx("Buy", -900, commission: 3), tx("Tax", -10), tx("Fees", -5),
            tx("Transfer", 400, "THB"), tx("Withdrawal", -70, "THB"), tx("Buy", -5, "EUR"),
        ], preferredCurrency: "thb")
        XCTAssertEqual(s.flows.map(\.currency), ["THB", "USD"])
        XCTAssertEqual(s.flows[0].net, -70)
        XCTAssertEqual(s.flows[1].inflow, 1000)
        XCTAssertEqual(s.flows[1].outflow, 15)
        XCTAssertEqual(s.flows[1].fees, 8)
        XCTAssertEqual(s.flows[1].tax, 10)
    }
}
