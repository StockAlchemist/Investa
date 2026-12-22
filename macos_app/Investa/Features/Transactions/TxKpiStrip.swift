import SwiftUI

/// The figures behind the Transactions summary card
/// (mirrors web_app/components/transactions/txSummary.ts).
struct TxSummary {
    /// Cash moved in one currency. Currencies are never combined: a
    /// transaction carries no FX rate.
    struct Flow: Identifiable {
        let currency: String
        /// Every transaction in the currency, trades included; orders the currencies.
        var count = 0
        var inflow = 0.0
        var outflow = 0.0
        var fees = 0.0
        var tax = 0.0
        var net: Double { inflow - outflow }
        var id: String { currency }
    }

    var total = 0
    var buy = 0
    var sell = 0
    var dividend = 0
    var interest = 0
    var deposit = 0
    var withdrawal = 0
    /// Everything else (tax, fees, transfers, splits), so the groups add up to `total`.
    var other = 0
    var flows: [Flow] = []

    init(_ transactions: [Transaction], preferredCurrency: String) {
        var byCurrency: [String: Flow] = [:]
        for tx in transactions {
            total += 1
            let type = tx.type.lowercased()
            let currency = tx.localCurrency.uppercased()
            let amount = abs(tx.totalAmount)
            var flow = byCurrency[currency] ?? Flow(currency: currency)
            flow.count += 1
            // Cash flow counts only non-trade money movements; a buy or sell
            // cancels against its own cash leg.
            switch type {
            case "buy": buy += 1
            case "sell": sell += 1
            case "dividend": dividend += 1; flow.inflow += amount
            case "interest": interest += 1; flow.inflow += amount
            case "deposit": deposit += 1; flow.inflow += amount
            case "withdrawal": withdrawal += 1; flow.outflow += amount
            case "tax": other += 1; flow.tax += amount; flow.outflow += amount
            case "fees": other += 1; flow.fees += amount; flow.outflow += amount
            default: other += 1
            }
            if type != "fees" { flow.fees += abs(tx.commission) }
            byCurrency[currency] = flow
        }
        let preferred = preferredCurrency.uppercased()
        flows = byCurrency.values
            // A currency that only appears in trades has no cash flow to show.
            .filter { $0.inflow > 0.001 || $0.outflow > 0.001 || $0.fees > 0.001 || $0.tax > 0.001 }
            .sorted { a, b in
                if (a.currency == preferred) != (b.currency == preferred) { return a.currency == preferred }
                if a.count != b.count { return a.count > b.count }
                return a.currency < b.currency
            }
    }
}

/// Transactions summary: what the cash did in each currency, then what the
/// transactions were (mirrors transactions/TxKpiStrip.tsx).
struct TxKpiStrip: View {
    let transactions: [Transaction]
    let preferredCurrency: String

    /// Width offered to the card's content; 0 until measured, which keeps it stacked.
    @State private var contentWidth: CGFloat = 0

    private struct Group: Identifiable {
        let label: String
        let value: Int
        let detail: String
        var id: String { label }
    }

    var body: some View {
        let summary = TxSummary(transactions, preferredCurrency: preferredCurrency)
        let stacked = prefersStackedLayout(measuredWidth: contentWidth, needs: 620)
        let groups = [
            Group(label: "Trades", value: summary.buy + summary.sell,
                  detail: "\(summary.buy.formatted()) buys · \(summary.sell.formatted()) sells"),
            Group(label: "Income", value: summary.dividend + summary.interest,
                  detail: "\(summary.dividend.formatted()) div · \(summary.interest.formatted()) int"),
            Group(label: "Cash", value: summary.deposit + summary.withdrawal,
                  detail: "\(summary.deposit.formatted()) in · \(summary.withdrawal.formatted()) out"),
            Group(label: "Other", value: summary.other, detail: "Tax, fees, transfers"),
        ]
        return VStack(alignment: .leading, spacing: 12) {
            if !summary.flows.isEmpty {
                LazyVGrid(columns: columns(stacked ? 1 : min(summary.flows.count, 2), spacing: 32),
                          alignment: .leading, spacing: 16) {
                    ForEach(summary.flows) { flowBlock($0) }
                }
                Rectangle().fill(Color.line).frame(height: 1)
            }
            LazyVGrid(columns: columns(stacked ? 2 : 4, spacing: stacked ? 24 : 32),
                      alignment: .leading, spacing: 12) {
                ForEach(groups) { groupCell($0) }
            }
        }
        .readingContainerWidth { contentWidth = $0 }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .card(.standard)
    }

    private func columns(_ count: Int, spacing: CGFloat) -> [GridItem] {
        Array(repeating: GridItem(.flexible(minimum: 0), spacing: spacing, alignment: .top), count: count)
    }

    /// One currency: the net, how in and out compare, and what fees and tax cost.
    private func flowBlock(_ flow: TxSummary.Flow) -> some View {
        let money = { (value: Double) in compact(value, currency: flow.currency) }
        return VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text("\(flow.currency) net cash flow").appFont(.subheadline).foregroundStyle(Color.ink2)
                Spacer(minLength: 8)
                Text("\(flow.net >= 0 ? "+" : "−")\(money(flow.net))")
                    .appFont(.title3.weight(.semibold)).monospacedDigit()
                    .foregroundStyle(flow.net >= 0 ? Color.up : Color.down)
                    .layoutPriority(1)
            }
            if flow.inflow + flow.outflow > 0 { flowBar(flow) }
            pair(("In", money(flow.inflow)), ("Out", money(flow.outflow)))
            if flow.fees > 0.001 || flow.tax > 0.001 {
                pair(("Fees", money(flow.fees)), ("Tax", money(flow.tax)))
            }
        }
        // On the stack, so a figure added later can't opt out of either half.
        .lineLimit(1)
        .minimumScaleFactor(0.6)
    }

    /// In against out, as shares of everything that moved.
    private func flowBar(_ flow: TxSummary.Flow) -> some View {
        GeometryReader { geo in
            let both = flow.inflow > 0 && flow.outflow > 0
            let usable = max(0, geo.size.width - (both ? 2 : 0))
            let share = flow.inflow / (flow.inflow + flow.outflow)
            HStack(spacing: 2) {
                if flow.inflow > 0 { Capsule().fill(Color.up).frame(width: usable * share) }
                if flow.outflow > 0 { Capsule().fill(Color.ink3.opacity(0.4)) }
            }
        }
        .frame(height: 6)
        .accessibilityHidden(true)
    }

    private func pair(_ left: (String, String), _ right: (String, String)) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            figure(left.0, left.1)
            Spacer(minLength: 8)
            figure(right.0, right.1)
        }
    }

    private func figure(_ label: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 4) {
            Text(label).foregroundStyle(.secondary)
            Text(value).fontWeight(.medium).monospacedDigit()
        }
        .appFont(.subheadline)
        .accessibilityElement(children: .combine)
    }

    private func groupCell(_ group: Group) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(group.label).foregroundStyle(Color.ink2)
                Spacer(minLength: 4)
                Text(group.value.formatted()).fontWeight(.semibold).monospacedDigit()
            }
            .appFont(.subheadline)
            Text(group.detail).appFont(.caption2).foregroundStyle(.secondary).monospacedDigit()
        }
        .lineLimit(1)
        .minimumScaleFactor(0.6)
        .accessibilityElement(children: .combine)
    }

    private func compact(_ value: Double, currency: String) -> String {
        let a = abs(value)
        let symbol = Fmt.symbol(currency)
        if a >= 1_000_000 { return symbol + String(format: "%.2fM", a / 1_000_000) }
        if a >= 10_000 { return symbol + String(format: "%.1fK", a / 1_000) }
        return symbol + a.formatted(.number.precision(.fractionLength(0...(a >= 100 ? 0 : 2))))
    }
}
