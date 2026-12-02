import SwiftUI

/// Which Gemini model wrote an AI review, whether it searched the web, and the
/// market date it was written. Twin of the web's `AIReviewProvenance`.
///
/// A stored review is served for weeks and can come from any model that has
/// ever been in the chain, so the model shown can be months older than the
/// current default. A review written before models were recorded says so
/// instead of guessing.
///
/// Each chip is one line in full; `WrappingRow` moves a chip that does not fit
/// to the next row rather than squeezing it, and `minimumScaleFactor` covers a
/// single chip wider than the card at an accessibility type size.
struct AIReviewProvenance: View {
    let review: StockAnalysis

    var body: some View {
        WrappingRow(spacing: 6, lineSpacing: 6) {
            chip(review.modelLabel ?? "Model not recorded", systemImage: "cpu")
                .help(review.model.map { "Model ID: \($0)" } ?? "Written before Investa recorded the model")
            if let searched = review.searchGrounded {
                chip(searched ? "Web search" : "No web search", systemImage: "globe")
            }
            if let generated = review.generatedAt {
                chip(MarketTime.formatted(generated), systemImage: "calendar")
                    .help("Date the review was written (US market date)")
            }
        }
        .lineLimit(1)
        .minimumScaleFactor(0.75)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(accessibilitySummary)
    }

    private func chip(_ text: String, systemImage: String) -> some View {
        Label(text, systemImage: systemImage)
            .labelStyle(.titleAndIcon)
            .appFont(.caption.weight(.semibold))
            .foregroundStyle(Color.ink2)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .overlay(Capsule().strokeBorder(Color.line, lineWidth: 1))
    }

    private var accessibilitySummary: String {
        var parts = ["Written by \(review.modelLabel ?? "an unrecorded model")"]
        if let searched = review.searchGrounded { parts.append(searched ? "with web search" : "without web search") }
        if let generated = review.generatedAt { parts.append("on \(MarketTime.formatted(generated))") }
        return parts.joined(separator: ", ")
    }
}
