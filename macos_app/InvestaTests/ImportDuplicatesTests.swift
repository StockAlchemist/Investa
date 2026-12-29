import XCTest
@testable import Investa

/// The twin of the `findDuplicates` cases in the web's
/// `tests/unit/import-duplicates.test.tsx`.
final class ImportDuplicatesTests: XCTestCase {
    private func tx(_ type: String = "Buy", _ symbol: String = "AAPL", qty: Double = 1.2345678,
                    total: Double = -246.91, date: String = "2026-03-10", account: String = "Dime") -> Transaction {
        Transaction(date: date, account: account, symbol: symbol, type: type, quantity: qty,
                    pricePerShare: 200, commission: 0, totalAmount: total, localCurrency: "USD")
    }

    private func check(_ review: [Transaction], _ book: [Transaction], _ expected: [Bool], line: UInt = #line) {
        XCTAssertEqual(ImportDuplicates.find(review, in: book), expected, line: line)
    }

    func testTrades() {
        check([tx()], [tx(date: "2026-03-10 00:00:00")], [true])
        check([tx()], [tx(qty: 1.23457)], [true])
        check([tx(qty: 1.2347)], [tx(qty: 1.23, total: 246.95)], [true])
        check([tx(qty: 1.2347)], [tx(qty: 1.23, total: -240)], [false])
        check([tx()], [tx(qty: 1.3)], [false])
        check([tx()], [tx("Sell")], [false])
        check([tx(), tx()], [tx()], [true, false])
    }

    func testAccounts() {
        check([tx()], [tx(account: "Webull"), tx("Buy", "MSFT")], [false])
        check([tx(account: "TH1234")], [tx()], [true])
    }

    func testDividendsTaxAndCash() {
        check([tx("Dividend")], [tx("Dividend", qty: 0)], [true])
        check([tx("Deposit", "$CASH", qty: 0, total: 100)], [tx("Deposit", "$CASH", qty: 0, total: 250)], [false])
        check([tx("Deposit", "$CASH", qty: 0, total: 100)], [tx("Deposit", "$CASH", qty: 100, total: 0)], [true])
        check([tx("Withholding Tax")], [tx("Tax")], [true])
    }
}
