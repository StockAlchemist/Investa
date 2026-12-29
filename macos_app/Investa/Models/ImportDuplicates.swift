import Foundation

/// Which rows of an import are already in the book. The twin of the web's
/// `components/transactions/importDuplicates.ts`: a rule changed here is changed
/// there, and both have the same test cases.
enum ImportDuplicates {
    private static let sameType = ["fee": "fees", "withholding tax": "tax"]

    private static func kind(_ tx: Transaction) -> String {
        let type = tx.type.trimmingCharacters(in: .whitespaces).lowercased()
        return sameType[type] ?? type
    }

    private static func symbol(_ tx: Transaction) -> String {
        tx.symbol.trimmingCharacters(in: .whitespaces).uppercased()
    }

    private static func account(_ tx: Transaction) -> String {
        tx.account.trimmingCharacters(in: .whitespaces).lowercased()
    }

    private static func key(_ tx: Transaction) -> String {
        "\(symbol(tx))|\(tx.date.prefix(10))|\(kind(tx))"
    }

    private static func sameSize(_ a: Transaction, _ b: Transaction) -> Bool {
        let (ma, mb) = (abs(a.totalAmount), abs(b.totalAmount))
        let (qa, qb) = (abs(a.quantity), abs(b.quantity))
        let sym = symbol(a)
        if sym == "$CASH" || sym == "CASH" || sym.hasPrefix("CASH (") {
            return abs((ma > 0 ? ma : qa) - (mb > 0 ? mb : qb)) < 0.01
        }
        // A dividend or its tax is often recorded without a share count.
        if ["dividend", "tax"].contains(kind(a)) { return true }
        let apart = abs(qa - qb)
        if apart <= max(1e-6, 1e-4 * max(qa, qb)) { return true }
        // Fractional shares typed in to two decimals: the money must agree instead.
        return apart <= 0.0051 && ma > 0 && abs(ma - mb) <= 0.05
    }

    /// Each book row answers for one review row, so two identical purchases with
    /// one of them recorded are one duplicate and one new purchase. A row whose
    /// account the book knows is compared within that account; a parsed account
    /// name the book has never seen is compared with every account.
    static func find(_ review: [Transaction], in book: [Transaction]) -> [Bool] {
        let known = Set(book.map(account))
        var rows = Dictionary(grouping: book, by: key)
        return review.map { tx in
            let k = key(tx)
            let anyAccount = !known.contains(account(tx))
            guard let match = rows[k]?.firstIndex(where: {
                (anyAccount || account($0) == account(tx)) && sameSize(tx, $0)
            }) else { return false }
            rows[k]?.remove(at: match)
            return true
        }
    }
}
