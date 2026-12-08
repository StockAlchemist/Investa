import XCTest
@testable import Investa

/// `PeriodChartMetrics` decides how three charts draw themselves, and its
/// inputs are widths nobody can see in a screenshot review. These pin the two
/// decisions that were previously constants.
final class PeriodChartMetricsTests: XCTestCase {

    private func metrics(
        width: CGFloat,
        periods: Int,
        series: Int = 1,
        period: StatementPeriod = .quarterly
    ) -> PeriodChartMetrics {
        PeriodChartMetrics(
            containerWidth: width, periodCount: periods, seriesCount: series, periodType: period
        )
    }

    // MARK: Label capacity

    func testPhoneCarriesFewerLabelsThanDesktop() {
        // The card in the bug report: a 393pt phone, 16pt page + 16pt card padding.
        let phone = metrics(width: 329, periods: 20)
        let desktop = metrics(width: 900, periods: 20)
        XCTAssertEqual(phone.labelCapacity, 3)
        XCTAssertEqual(desktop.labelCapacity, 6, "Six is the cap; a wider frame doesn't earn more")
        XCTAssertLessThan(phone.labelCapacity, desktop.labelCapacity)
    }

    func testYearLabelsAreNarrowerSoMoreFit() {
        let quarterly = metrics(width: 329, periods: 20, period: .quarterly)
        let annual = metrics(width: 329, periods: 20, period: .annual)
        XCTAssertGreaterThan(annual.labelCapacity, quarterly.labelCapacity)
    }

    func testUnmeasuredWidthOpensOnThePhoneCount() {
        // The first frame must never be the overprinted one.
        XCTAssertEqual(metrics(width: 0, periods: 20).labelCapacity, 4)
    }

    func testCapacityNeverDropsBelowTwo() {
        XCTAssertEqual(metrics(width: 95, periods: 40).labelCapacity, 2)
    }

    // MARK: Thinning

    func testThinningKeepsTheNewestPeriod() {
        // The right-hand end is the label a reader looks for first.
        let periods = (1...20).map(String.init)
        let kept = metrics(width: 329, periods: 20).thinned(periods)
        XCTAssertEqual(kept.last, "20")
        XCTAssertLessThanOrEqual(kept.count, 3)
    }

    func testInwardHangingEndLabelGetsRoomFromItsNeighbour() {
        // The iPad render: 20 quarters in a 440pt card. Evenly every fourth
        // quarter, "Dec 2024" ran into the inward-hanging "Dec 2025".
        let periods = (0..<20).map { "q\($0)" }
        let m = metrics(width: 440, periods: 20)
        let even = m.thinned(periods)
        XCTAssertEqual(even.suffix(2), ["q15", "q19"], "plain thinning keeps the cramped neighbour")
        let hung = m.thinned(periods, edgeLabelsHangInward: true)
        XCTAssertEqual(hung.last, "q19", "the newest label is never the one dropped")
        XCTAssertFalse(hung.contains("q15"))
        XCTAssertGreaterThanOrEqual(hung.count, 2)
    }

    func testNoTwoInwardHungLabelsCollideAtAnyPhoneTextSize() {
        // The iPhone render: at XXXL "Jun 2023" ran into "Dec 2025", and at
        // AX2 "2015" into "2025". Every kept pair must have the room the
        // pair's anchors need, across widths, text sizes and both periods.
        for period in [StatementPeriod.quarterly, .annual] {
            for count in [5, 19, 20, 76] {
                for width in [280, 297, 329, 360, 440] {
                    for scale in [1.0, 1.15, 1.3, 1.6, 2.0] {
                        let m = PeriodChartMetrics(containerWidth: CGFloat(width), periodCount: count,
                                                   periodType: period, textScale: CGFloat(scale))
                        let kept = m.thinned(Array(0..<count), edgeLabelsHangInward: true)
                        let where_ = "\(period) n=\(count) w=\(width) scale=\(scale): \(kept)"
                        XCTAssertEqual(kept.last, count - 1, "newest kept — \(where_)")
                        let slot = m.plotWidth / CGFloat(count)
                        for (a, b) in zip(kept, kept.dropFirst()) {
                            // Centred labels need one label width between
                            // marks; each end that hangs inward (the oldest
                            // and newest periods) adds half a width.
                            let needed = m.labelWidth * (1 + (a == 0 ? 0.5 : 0) + (b == count - 1 ? 0.5 : 0))
                            XCTAssertGreaterThanOrEqual(CGFloat(b - a) * slot, needed - 0.001, where_)
                        }
                    }
                }
            }
        }
    }

    func testTooNarrowForSpacedLabelsFallsBackToTheTwoEnds() {
        // 20 quarters, a 329pt phone card at XXXL: no evenly spaced pair fits,
        // but the oldest and newest, each hanging inward, do.
        let m = PeriodChartMetrics(containerWidth: 329, periodCount: 20, periodType: .quarterly, textScale: 1.3)
        XCTAssertEqual(m.thinned(Array(0..<20), edgeLabelsHangInward: true), [0, 19])
    }

    func testInwardHangingLabelsAreLeftAloneWhenThereIsRoom() {
        // Five fiscal years on a wide card: every label fits as it is.
        let years = ["2021", "2022", "2023", "2024", "2025"]
        XCTAssertEqual(metrics(width: 700, periods: 5, period: .annual).thinned(years, edgeLabelsHangInward: true), years)
    }

    func testThinningIsAPassthroughWhenEverythingFits() {
        let periods = ["a", "b", "c"]
        XCTAssertEqual(metrics(width: 900, periods: 3).thinned(periods), periods)
    }

    // MARK: Bars vs. lines

    func testTwoSeriesOfQuartersStayBarsOnAPhone() {
        XCTAssertFalse(metrics(width: 329, periods: 20, series: 2).preferLines)
    }

    func testFourSeriesOfQuartersBecomeLinesOnAPhone() {
        // 239pt of plot over 20 periods across 4 series is 3pt of ink each.
        XCTAssertTrue(metrics(width: 329, periods: 20, series: 4).preferLines)
    }

    func testFourSeriesStayBarsWhenThereIsRoom() {
        XCTAssertFalse(metrics(width: 1200, periods: 20, series: 4).preferLines)
    }

    func testLongHistoriesAreLinesAtAnyWidth() {
        // Fifteen years of quarters is a shape, not a set of magnitudes.
        XCTAssertTrue(metrics(width: 2000, periods: 60).preferLines)
    }

    func testUnmeasuredWidthDoesNotFlipAShortHistoryToLines() {
        XCTAssertFalse(metrics(width: 0, periods: 20, series: 2).preferLines)
    }

    // MARK: Y domain

    func testDomainDoesNotGiveHalfTheFrameToOneSmallLoss() {
        // The reported card: twenty quarters of ~25B revenue with one -1B quarter.
        let domain = periodChartDomain([25_000_000_000, 24_000_000_000, -1_000_000_000])
        let range = try? XCTUnwrap(domain)
        guard let range else { return }
        XCTAssertGreaterThan(range.lowerBound, -5_000_000_000,
                             "A -20B floor is what Swift Charts' automatic domain rounds to")
        // The tallest bar should fill most of the frame, not 42% of it.
        let fill = 25_000_000_000 / (range.upperBound - range.lowerBound)
        XCTAssertGreaterThan(fill, 0.75)
    }

    func testAllPositiveDataSitsOnAZeroFloor() {
        let domain = periodChartDomain([10, 20, 30])
        XCTAssertEqual(domain?.lowerBound, 0)
        XCTAssertGreaterThan(domain?.upperBound ?? 0, 30)
    }

    func testAllNegativeDataKeepsZeroAtTheTop() {
        // Capital expenditure is reported negative; the axis is its ceiling.
        let domain = periodChartDomain([-10, -20, -30])
        XCTAssertEqual(domain?.upperBound, 0)
        XCTAssertLessThan(domain?.lowerBound ?? 0, -30)
    }

    // MARK: Stack decision

    func testUnmeasuredWidthPicksTheStackedShape() {
        // Rendering the wide shape first makes it demand its own minimum width,
        // which a vertical ScrollView adopts and re-proposes — after which the
        // probe measures the inflated width and the layout never narrows again.
        XCTAssertTrue(prefersStackedLayout(measuredWidth: 0, needs: 380))
        XCTAssertTrue(prefersStackedLayout(measuredWidth: -1, needs: 380))
    }

    func testStacksBelowWhatTheWideShapeNeeds() {
        XCTAssertTrue(prefersStackedLayout(measuredWidth: 329, needs: 380))
        XCTAssertFalse(prefersStackedLayout(measuredWidth: 380, needs: 380))
        XCTAssertFalse(prefersStackedLayout(measuredWidth: 900, needs: 380))
    }

    func testNoDomainWhereThereIsNothingToScale() {
        XCTAssertNil(periodChartDomain([]))
        XCTAssertNil(periodChartDomain([0, 0, 0]), "Swift Charts' own answer is better than 0...0")
    }
}
