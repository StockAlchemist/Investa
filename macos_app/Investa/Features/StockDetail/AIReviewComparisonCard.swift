import SwiftUI

/// The current AI review side by side with an earlier one of the same stock:
/// each score now and then, the change, and the earlier verdict and write-ups.
/// Twin of the web's `AIReviewComparison`.
///
/// Earlier reviews exist only from the day Investa started keeping them; a
/// review is archived when a newer one replaces it. Its own view, not more of
/// `analysisTab`, which is already a large body (see the iPhone stack-overflow
/// note on that screen).
struct AIReviewComparisonCard: View {
    let current: StockAnalysis
    let history: [EarlierAIReview]

    @State private var selectedID: Int?

    private var earlier: EarlierAIReview? {
        history.first { $0.id == selectedID } ?? history.first
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            header
            if let earlier {
                provenance(earlier.review)
                ScoreComparisonGrid(now: current, then: earlier.review)
                earlierText(earlier.review)
            } else {
                Text("No earlier reviews yet. When you regenerate this review, the current one is kept here so you can compare the two.")
                    .appFont(.subheadline)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(20)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 20))
    }

    // MARK: Header and picker

    private var header: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 6) {
                Image(systemName: "clock.arrow.circlepath")
                    .appFont(.caption)
                    .foregroundStyle(.secondary)
                SectionLabel(title: "Compare with an earlier review")
            }
            if history.count > 1, let earlier {
                Menu {
                    ForEach(history) { h in
                        Button {
                            selectedID = h.id
                        } label: {
                            if h.id == earlier.id {
                                Label(Self.optionLabel(h.review), systemImage: "checkmark")
                            } else {
                                Text(Self.optionLabel(h.review))
                            }
                        }
                    }
                } label: {
                    HStack(spacing: 6) {
                        Text(Self.optionLabel(earlier.review))
                            .lineLimit(1)
                            .minimumScaleFactor(0.7)
                        Image(systemName: "chevron.up.chevron.down").appFont(.caption2)
                    }
                    .appFont(.caption.weight(.medium))
                    .foregroundStyle(Color.ink2)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Color.line, lineWidth: 1))
                }
                .menuStyle(.borderlessButton)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityLabel("Earlier review to compare with")
            }
        }
    }

    /// "18 May 2026 · Gemini 3.1 Flash-Lite Preview" for the picker.
    static func optionLabel(_ review: StockAnalysis) -> String {
        let date = review.generatedAt.map(MarketTime.formatted) ?? "Undated"
        return "\(date) · \(review.modelLabel ?? "Model not recorded")"
    }

    // MARK: Now / then provenance

    private func provenance(_ then: StockAnalysis) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            VStack(alignment: .leading, spacing: 6) {
                SectionLabel(title: "Now")
                AIReviewProvenance(review: current)
            }
            VStack(alignment: .leading, spacing: 6) {
                SectionLabel(title: "Then")
                AIReviewProvenance(review: then)
            }
        }
    }

    // MARK: Earlier verdict and write-ups

    @ViewBuilder private func earlierText(_ then: StockAnalysis) -> some View {
        if let summary = then.summary {
            VStack(alignment: .leading, spacing: 6) {
                SectionLabel(title: "Earlier verdict")
                Text(StockDetailView.md(summary))
                    .appFont(.subheadline)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        if let a = then.analysis {
            DisclosureGroup {
                VStack(alignment: .leading, spacing: 12) {
                    writeUp("Moat & Edge", a.moat)
                    writeUp("Financial Strength", a.financialStrength)
                    writeUp("Predictability", a.predictability)
                    writeUp("Growth Perspective", a.growthPerspective)
                }
                .padding(.top, 8)
            } label: {
                Text("Earlier write-ups").appFont(.subheadline.weight(.medium)).foregroundStyle(Color.brand)
            }
        }
    }

    private func writeUp(_ title: String, _ text: String?) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).appFont(.subheadline.weight(.semibold))
            Text(StockDetailView.md(text ?? "Not written."))
                .appFont(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// Score | Now | Then | Change, one row per dimension. Every cell is one line
/// in full: the enclosing grid carries `lineLimit(1)` + `minimumScaleFactor`
/// so a figure added later cannot opt out.
struct ScoreComparisonGrid: View {
    let now: StockAnalysis
    let then: StockAnalysis

    private struct Row: Identifiable {
        let label: String
        let now: Double?
        let then: Double?
        let digits: Int
        var id: String { label }
    }

    private var rows: [Row] {
        [
            Row(label: "Moat", now: now.scorecard?.moat, then: then.scorecard?.moat, digits: 1),
            Row(label: "Financial strength", now: now.scorecard?.financialStrength, then: then.scorecard?.financialStrength, digits: 1),
            Row(label: "Predictability", now: now.scorecard?.predictability, then: then.scorecard?.predictability, digits: 1),
            Row(label: "Growth", now: now.scorecard?.growth, then: then.scorecard?.growth, digits: 1),
            Row(label: "Sentiment", now: now.sentiment, then: then.sentiment, digits: 0),
        ]
    }

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 8) {
            GridRow {
                Text("Score").frame(maxWidth: .infinity, alignment: .leading)
                Text("Now").gridColumnAlignment(.trailing)
                Text("Then").gridColumnAlignment(.trailing)
                Text("Change").gridColumnAlignment(.trailing)
            }
            .appFont(.caption)
            .foregroundStyle(.secondary)

            ForEach(rows) { row in
                Divider().gridCellUnsizedAxes(.horizontal)
                GridRow {
                    Text(row.label)
                        .foregroundStyle(Color.ink2)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Text(Fmt.number(row.now, fractionDigits: row.digits)).fontWeight(.semibold)
                    Text(Fmt.number(row.then, fractionDigits: row.digits)).foregroundStyle(Color.ink2)
                    let change = Self.change(row.now, row.then, digits: row.digits)
                    Text(change.text).fontWeight(.semibold).foregroundStyle(change.tone)
                }
                .appFont(.subheadline)
            }
        }
        .monospacedDigit()
        .lineLimit(1)
        .minimumScaleFactor(0.75)
    }

    /// `+0.5`, `−1`, `0`, or `—` when either side has no score. A rise reads as
    /// a gain and a fall as a loss.
    static func change(_ now: Double?, _ then: Double?, digits: Int) -> (text: String, tone: Color) {
        guard let now, let then else { return ("—", .secondary) }
        let scale = pow(10, Double(digits))
        let d = ((now - then) * scale).rounded() / scale
        if d == 0 { return ("0", .secondary) }
        return ((d > 0 ? "+" : "−") + Fmt.number(abs(d), fractionDigits: digits), d > 0 ? .up : .down)
    }
}
