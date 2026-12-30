import SwiftUI
import Charts

struct PositionHistoryChartView: View {
    let symbol: String
    let currency: String
    @ObservedObject var viewModel: StockDetailViewModel

    @State private var viewMode: ViewMode = .value
    @State private var period: String = "1y"
    @State private var selectedBenchmarks: [String] = []
    /// The width the card was offered — what decides whether the view switch
    /// can share a row with the period pills, and how many date labels the
    /// axis can carry.
    @State private var width: CGFloat = 0
    @Environment(\.appFontScale) private var fontScale
    @Environment(\.dynamicTypeSize) private var typeSize

    /// Eight period pills want ~350pt on their own. Below this the 155pt view
    /// switch beside them leaves room for three, and the row stops reading as a
    /// set of choices.
    private var stackedControls: Bool { prefersStackedLayout(measuredWidth: width, needs: 500) }

    /// The widest label the axis will draw, which is what its capacity has to
    /// be budgeted against.
    private var xLabelSample: String {
        ["1m", "3m", "6m"].contains(period.lowercased()) ? "30 Sep" : "Dec 2010"
    }

    /// The dates the axis labels, picked from the series itself.
    ///
    /// `.automatic(desiredCount:)` asked politely and got eight overprinted
    /// labels for an ALL-period history; see `ChartAxis`.
    private var xTicks: [Date] {
        ChartAxis.ticks(
            pts.compactMap(\.parsedDate),
            count: ChartAxis.tickCapacity(xLabelSample, width: width,
                                          scale: fontScale, typeSize: typeSize)
        )
    }

    enum ViewMode: String, CaseIterable {
        case value = "Value"
        case returnPct = "Return %"
    }

    private struct Benchmark {
        let name: String
        let color: Color
    }

    private let benchmarks = [
        Benchmark(name: "S&P 500", color: Color.chartOchre),
        Benchmark(name: "NASDAQ", color: Color.chartPlum),
        Benchmark(name: "Dow Jones", color: Color.chartPeriwinkle),
    ]

    private let periods: [(String, String)] = [
        ("1M", "1m"), ("3M", "3m"), ("6M", "6m"), ("YTD", "ytd"),
        ("1Y", "1y"), ("3Y", "3y"), ("5Y", "5y"), ("ALL", "all"),
    ]

    private var pts: [StockPositionHistoryPoint] {
        viewModel.positionHistory
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            // Header: Title + Badge + Subtitle + Controls
            headerRow

            // Benchmark Toggles (in Return mode)
            if viewMode == .returnPct {
                benchmarkRow
            }

            // Chart Area
            chartArea
        }
        // The same chrome `card(...)` gives every other card on this page: same
        // inset, and filling the column so the stack reads as one width.
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.quaternary, lineWidth: 1))
        // Must be the *offered* width. See `readingContainerWidth`.
        .readingContainerWidth { width = $0 }
        .task {
            await reloadHistory()
        }
        .onChange(of: period) { _, _ in
            Task { await reloadHistory() }
        }
        .onChange(of: selectedBenchmarks) { _, _ in
            Task { await reloadHistory() }
        }
    }

    private func reloadHistory() async {
        await viewModel.loadPositionHistory(period: period, benchmarks: selectedBenchmarks)
    }

    // MARK: - Header

    /// Title, status badge, subtitle, controls.
    ///
    /// Every part of the first row used to be `fixedSize(horizontal: true)`,
    /// which is a demand rather than a preference: at a large type size
    /// "Position History" plus "+$249,895.65 (+125.41%)" asked for more width
    /// than the page has, so this card rendered wider than every other card
    /// beside it. Nothing here pins its width any more — the badge takes a line
    /// of its own when the row cannot hold both.
    @ViewBuilder
    private var headerRow: some View {
        VStack(alignment: .leading, spacing: 6) {
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .center, spacing: 8) {
                    titleGroup
                    Spacer(minLength: 8)
                    statusBadge
                }
                VStack(alignment: .leading, spacing: 6) {
                    titleGroup
                    statusBadge
                }
            }

            Text(viewMode == .value
                 ? "Market value & cost basis over time\(pts.last?.shares ?? 0 < 1e-6 ? " (Position closed)" : "")"
                 : "Holding return % over selected period")
                .appFont(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(1)

            // Controls Row: View Switcher and Period Selector
            Group {
                if stackedControls {
                    VStack(alignment: .leading, spacing: 8) {
                        viewModePicker.frame(maxWidth: .infinity)
                        periodRow
                    }
                } else {
                    HStack(spacing: 8) {
                        viewModePicker.frame(width: 155)
                        periodRow
                    }
                }
            }
            .padding(.top, 2)
        }
    }

    // MARK: - Controls

    private var titleGroup: some View {
        HStack(spacing: 6) {
            Image(systemName: viewMode == .value ? "chart.pie.fill" : "chart.line.uptrend.xyaxis")
                .foregroundStyle(viewMode == .value ? Color.brand : Color.up)
                .appFont(.system(size: 14))
            Text("Position History")
                .appFont(.headline)
                .lineLimit(1).minimumScaleFactor(0.8)
        }
    }

    /// The position's headline number: its return once closed, its unrealized
    /// gain while open.
    @ViewBuilder private var statusBadge: some View {
        if let last = pts.last {
            let closed = last.shares < 1e-6
            if closed, viewMode == .value {
                badge("Closed Position", tint: .secondary, background: Color.secondary.opacity(0.12))
            } else if viewMode == .value {
                badge("\(last.unrealizedGain >= 0 ? "+" : "")\(Fmt.currency(last.unrealizedGain, currency: currency)) (\(Fmt.percent(last.unrealizedGainPct)))",
                      tint: last.unrealizedGain >= 0 ? .up : .down,
                      background: (last.unrealizedGain >= 0 ? Color.up : Color.down).opacity(0.12))
            } else {
                badge("\(last.returnPct >= 0 ? "+" : "")\(Fmt.percent(last.returnPct))",
                      tint: last.returnPct >= 0 ? .up : .down,
                      background: (last.returnPct >= 0 ? Color.up : Color.down).opacity(0.12))
            }
        }
    }

    private func badge(_ text: String, tint: Color, background: Color) -> some View {
        Text(text)
            .appFont(.caption2.weight(.bold))
            .padding(.horizontal, 6).padding(.vertical, 2)
            .background(background, in: Capsule())
            .foregroundStyle(tint)
            // Shrinks rather than demanding. See `headerRow`.
            .lineLimit(1).minimumScaleFactor(0.7)
    }

    private var viewModePicker: some View {
        Picker("", selection: $viewMode) {
            ForEach(ViewMode.allCases, id: \.self) { mode in
                Text(mode.rawValue).tag(mode)
            }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
    }

    private var periodRow: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 4) {
                ForEach(periods, id: \.1) { label, value in
                    Button {
                        period = value
                    } label: {
                        Text(label)
                            .appFont(.caption2.weight(.semibold))
                            .padding(.horizontal, 8).padding(.vertical, 4)
                            .background(period == value ? Color.brandTint : Color.inset, in: RoundedRectangle(cornerRadius: 6))
                            .foregroundStyle(period == value ? Color.brandInk : Color.ink2)
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    private var benchmarkRow: some View {
        HStack(spacing: 8) {
            Text("COMPARE")
                .appFont(.system(size: 10, weight: .bold))
                .foregroundStyle(.secondary)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(benchmarks, id: \.name) { b in
                        let isSelected = selectedBenchmarks.contains(b.name)
                        Button {
                            if isSelected {
                                selectedBenchmarks.removeAll { $0 == b.name }
                            } else {
                                selectedBenchmarks.append(b.name)
                            }
                        } label: {
                            HStack(spacing: 4) {
                                Circle()
                                    .fill(isSelected ? .white : b.color)
                                    .frame(width: 6, height: 6)
                                Text(b.name)
                                    .appFont(.system(size: 10, weight: .bold))
                            }
                            .padding(.horizontal, 8).padding(.vertical, 3)
                            .background(isSelected ? b.color : Color.gray.opacity(0.12), in: Capsule())
                            .foregroundStyle(isSelected ? Color.chartTileInk : .secondary)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
    }

    // MARK: - Chart

    private var yDomain: ClosedRange<Double> {
        guard !pts.isEmpty else { return 0...100 }
        if viewMode == .value {
            let maxVal = pts.map { max($0.value, $0.costBasis) }.max() ?? 100
            return 0...(max(1, maxVal * 1.08))
        } else {
            var allVals = pts.map(\.returnPct)
            for b in selectedBenchmarks {
                allVals += pts.compactMap { $0.benchmarks[b] }
            }
            let minVal = min(0, allVals.min() ?? 0)
            let maxVal = max(0, allVals.max() ?? 0)
            let pad = max(5.0, (maxVal - minVal) * 0.1)
            return (minVal - pad)...(maxVal + pad)
        }
    }

    @ViewBuilder
    private var chartArea: some View {
        if viewModel.isLoadingPositionHistory && pts.isEmpty {
            ProgressView()
                .frame(maxWidth: .infinity, minHeight: 240)
        } else if pts.isEmpty {
            ContentUnavailableView("No history data", systemImage: "chart.xyaxis.line")
                .frame(maxWidth: .infinity, minHeight: 240)
        } else {
            chart
                .frame(height: 250)
        }
    }

    private func formatXDate(_ d: Date) -> String { Self.formatXDate(d, period: period) }

    /// The axis label for a point's day. The points are calendar days at UTC
    /// midnight (`MarketTime.calendarDay`), so they are read back in UTC: on
    /// New York's clock each falls on the evening before, which labelled
    /// 05 Aug as `04 Aug` and 01 Jan 2026 as `Dec 2025`.
    static func formatXDate(_ d: Date, period: String) -> String {
        let pattern = ["1m", "3m", "6m"].contains(period.lowercased()) ? "dd MMM" : "MMM yyyy"
        return MarketTime.formatter(pattern, timeZone: MarketTime.utc).string(from: d)
    }

    private var chart: some View {
        return Chart {
            if viewMode == .value {
                // 1. Market Value Area Fill
                ForEach(pts) { p in
                    if let d = p.parsedDate {
                        AreaMark(
                            x: .value("Date", d),
                            yStart: .value("Floor", 0),
                            yEnd: .value("Value", p.value)
                        )
                        .foregroundStyle(
                            .linearGradient(
                                colors: [Color.brand.opacity(0.30), Color.brand.opacity(0.02)],
                                startPoint: .top,
                                endPoint: .bottom
                            )
                        )
                        .interpolationMethod(.monotone)
                    }
                }

                // 2. Market Value Continuous Line
                ForEach(pts) { p in
                    if let d = p.parsedDate {
                        LineMark(
                            x: .value("Date", d),
                            y: .value("Market Value", p.value),
                            series: .value("Series", "Market Value")
                        )
                        .foregroundStyle(Color.brand)
                        .lineStyle(.init(lineWidth: 2.0))
                        .interpolationMethod(.monotone)
                    }
                }

                // 3. Cost Basis Line (Dashed)
                if pts.contains(where: { $0.costBasis > 0 }) {
                    ForEach(pts) { p in
                        if let d = p.parsedDate {
                            LineMark(
                                x: .value("Date", d),
                                y: .value("Cost Basis", p.costBasis),
                                series: .value("Series", "Cost Basis")
                            )
                            .foregroundStyle(Color.chartGraphite)
                            .lineStyle(.init(lineWidth: 1.5, dash: [4, 4]))
                            .interpolationMethod(.monotone)
                        }
                    }
                }
            } else {
                // Return % View
                let isPos = (pts.last?.returnPct ?? 0) >= 0
                let strokeColor = isPos ? Color.up : Color.down

                RuleMark(y: .value("Zero", 0))
                    .foregroundStyle(Color.secondary.opacity(0.35))
                    .lineStyle(.init(lineWidth: 1, dash: [3, 3]))

                // 1. Return % Area Fill
                ForEach(pts) { p in
                    if let d = p.parsedDate {
                        AreaMark(
                            x: .value("Date", d),
                            yStart: .value("Floor", 0),
                            yEnd: .value("Return", p.returnPct)
                        )
                        .foregroundStyle(
                            .linearGradient(
                                colors: [strokeColor.opacity(0.28), strokeColor.opacity(0.02)],
                                startPoint: .top,
                                endPoint: .bottom
                            )
                        )
                        .interpolationMethod(.monotone)
                    }
                }

                // 2. Return % Continuous Line
                ForEach(pts) { p in
                    if let d = p.parsedDate {
                        LineMark(
                            x: .value("Date", d),
                            y: .value("Position Return", p.returnPct),
                            series: .value("Series", "Position Return")
                        )
                        .foregroundStyle(strokeColor)
                        .lineStyle(.init(lineWidth: 2.0))
                        .interpolationMethod(.monotone)
                    }
                }

                // 3. Benchmark overlays
                ForEach(selectedBenchmarks, id: \.self) { bmName in
                    let bmColor = benchmarks.first(where: { $0.name == bmName })?.color ?? .warn
                    ForEach(pts) { p in
                        if let d = p.parsedDate, let bVal = p.benchmarks[bmName] {
                            LineMark(
                                x: .value("Date", d),
                                y: .value(bmName, bVal),
                                series: .value("Series", bmName)
                            )
                            .foregroundStyle(bmColor)
                            .lineStyle(.init(lineWidth: 1.5))
                            .interpolationMethod(.monotone)
                        }
                    }
                }
            }
        }
        .chartYScale(domain: yDomain)
        .chartYAxis {
            AxisMarks(values: .automatic(desiredCount: width >= 340 ? 5 : 4)) { v in
                AxisGridLine().foregroundStyle(Color.secondary.opacity(0.15))
                AxisValueLabel {
                    if let d = v.as(Double.self) {
                        Text(viewMode == .value
                             ? Fmt.compact(d, code: currency)
                             : "\(d >= 0 ? "+" : "")\(Fmt.number(d, fractionDigits: 0))%")
                            .appFont(.caption2)
                            .foregroundStyle(.secondary)
                            .fixedSize()
                    }
                }
            }
        }
        .chartXAxis {
            let ticks = xTicks
            AxisMarks(values: ticks) { value in
                AxisGridLine().foregroundStyle(Color.secondary.opacity(0.15))
                if let date = value.as(Date.self) {
                    AxisValueLabel(anchor: ChartAxis.anchor(date, in: ticks)) {
                        Text(formatXDate(date))
                            .appFont(.caption2)
                            .foregroundStyle(.secondary)
                            .fixedSize()
                    }
                }
            }
        }
        .chartHoverTooltip(pts.compactMap(\.parsedDate)) { i in
            tooltip(pts[i])
        }
    }

    private func tooltip(_ p: StockPositionHistoryPoint) -> ChartTooltipContent {
        var rows: [ChartTooltipRow] = []

        if viewMode == .value {
            rows.append(ChartTooltipRow(color: .brand, label: "Market Value", value: Fmt.currency(p.value, currency: currency)))
            rows.append(ChartTooltipRow(color: Color.chartGraphite, label: "Cost Basis", value: Fmt.currency(p.costBasis, currency: currency)))
            if p.costBasis > 0 {
                rows.append(ChartTooltipRow(
                    color: p.unrealizedGain >= 0 ? .up : .down,
                    label: "Unrealized G/L",
                    value: "\(p.unrealizedGain >= 0 ? "+" : "")\(Fmt.currency(p.unrealizedGain, currency: currency)) (\(Fmt.percent(p.unrealizedGainPct)))"
                ))
            }
            if p.shares > 0 {
                rows.append(ChartTooltipRow(color: .secondary, label: "Shares", value: "\(Fmt.number(p.shares, fractionDigits: 4)) sh"))
            }
        } else {
            let isPos = p.returnPct >= 0
            rows.append(ChartTooltipRow(
                color: isPos ? .up : .down,
                label: "Position Return",
                value: "\(isPos ? "+" : "")\(Fmt.percent(p.returnPct))"
            ))
            for bmName in selectedBenchmarks {
                if let bVal = p.benchmarks[bmName] {
                    let bmColor = benchmarks.first(where: { $0.name == bmName })?.color ?? .warn
                    rows.append(ChartTooltipRow(
                        color: bmColor,
                        label: bmName,
                        value: "\(bVal >= 0 ? "+" : "")\(Fmt.percent(bVal))"
                    ))
                }
            }
        }

        return ChartTooltipContent(title: MarketTime.formatted(p.date), rows: rows)
    }
}
