import SwiftUI
import Charts

struct PerformanceChartView: View {
    let points: [PerformancePoint]
    let currency: String
    let benchmarks: [String]
    @Binding var period: Period
    @Binding var customFrom: Date
    @Binding var customTo: Date
    var isLoading: Bool = false
    /// Today's change from the portfolio summary — the same number the hero card
    /// and the holdings list quote. Used verbatim for the 1D period so the two
    /// readings of "today" on one screen cannot disagree.
    var dayChange: Double? = nil
    var dayChangePercent: Double? = nil
    /// Trading-day windows from `/market_status`: the 1D axis runs over the
    /// day's whole session and the pre-market / after-hours bands come from them.
    var sessionWindows: [SessionWindow] = []
    /// The live portfolio value while any session trades (nil otherwise); the
    /// daily periods end on it, as the hero card's figure does.
    var liveValue: Double? = nil

    @State private var view: PerformanceView = .value
    /// The width the card was offered — how many date labels the axis can carry.
    @State private var width: CGFloat = 0
    @Environment(\.appFontScale) private var fontScale
    @Environment(\.dynamicTypeSize) private var typeSize

    private struct SeriesPoint: Identifiable {
        let date: Date
        let value: Double
        let series: String
        // Stable identity (vs. a fresh UUID each rebuild) so Swift Charts can diff
        // points across renders instead of tearing down and re-animating the whole
        // chart on every currency/view change.
        var id: String { "\(series)@\(date.timeIntervalSinceReferenceDate)" }
    }

    /// All chart-derived data, computed in a single pass per render. Building this
    /// once (rather than via several interdependent computed properties that each
    /// re-loop `points` and re-parse dates) is what keeps redraws — especially the
    /// currency switch — cheap.
    private struct ChartModel {
        let series: [SeriesPoint]
        let dates: [Date]
        let dIndices: [Date: Int]
        let domain: ClosedRange<Double>
        let fxPoints: [FXPoint]
        let fxDomain: ClosedRange<Double>
        let showFX: Bool
        let fxSeriesName: String
        /// 1M, 3M and 6M once their finer points arrive: instants on the market
        /// clock, under date labels.
        let stepsThroughDays: Bool
        var isEmpty: Bool { series.isEmpty }
    }

    /// The points the chart draws: the series as fetched, with the live value
    /// at its end during any trading session. Not for 1D/5D, whose last bar is
    /// already live, or a custom range ending before today.
    private var plotted: [PerformancePoint] {
        if period == .oneDay || period == .fiveDays || liveValue == nil { return points }
        let today = MarketTime.todayISO(timeZone: MarketTime.defaultTimeZoneIdentifier)
        // `customTo` is a picker date, read on the device's clock as
        // `AppState.customToYMD` reads it; in UTC it is a day early east of it.
        if period == .custom, MarketTime.isoFormatter().string(from: customTo) < today { return points }
        return PerformancePoint.withLivePoint(points, liveValue: liveValue, today: today)
    }

    /// The 1D chart's trading day: the backend's window for the day of the
    /// last point (early closes included), else 04:00-20:00 New York.
    private func dayWindow(_ dates: [Date]) -> SessionWindow? {
        guard period == .oneDay, let last = dates.last else { return nil }
        return SessionChart.window(for: last, in: sessionWindows)
    }

    private func buildModel() -> ChartModel {
        let points = plotted
        let fxName = "FX (\(currency)/USD)"
        let startFX = points.first(where: { $0.fxRate != nil })?.fxRate
        let showFX = currency.uppercased() != "USD" && startFX != nil

        // Series points (single pass). Normalize TWR relative to the first point
        // in the period (mirrors the web PerformanceGraph), so the line starts at
        // 0 and its end equals the period TWR shown in the header.
        let baseFactor = 1 + (points.first(where: { $0.twr != nil })?.twr ?? 0) / 100
        var series: [SeriesPoint] = []
        for p in points {
            guard let d = p.parsedDate else { continue }
            switch view {
            case .value:
                series.append(SeriesPoint(date: d, value: p.value, series: "Portfolio"))
            case .twr:
                if let t = p.twr {
                    let adj = baseFactor != 0 ? ((1 + t / 100) / baseFactor - 1) * 100 : t
                    series.append(SeriesPoint(date: d, value: adj, series: "Portfolio"))
                }
                for b in benchmarks {
                    if let v = p.benchmark(b) { series.append(SeriesPoint(date: d, value: v, series: b)) }
                }
                // FX overlay (return view): the FX rate's % change from the period
                // start, on the shared percentage axis, as a dashed line.
                if showFX, let r = p.fxRate, let s = startFX, s != 0 {
                    series.append(SeriesPoint(date: d, value: (r / s - 1) * 100, series: fxName))
                }
            case .drawdown:
                series.append(SeriesPoint(date: d, value: p.drawdown ?? 0, series: "Portfolio"))
            }
        }
        series = filterMarketHours(series) { $0.date }

        // Distinct x-values and their category indices, derived from `series`.
        var seen = Set<Date>(); var dates: [Date] = []
        for s in series where !seen.contains(s.date) { seen.insert(s.date); dates.append(s.date) }
        var dIndices: [Date: Int] = [:]
        for (i, d) in dates.enumerated() { dIndices[d] = i }

        // FX overlay points (single pass) for the value chart + tooltips.
        var fxPoints: [FXPoint] = []
        if showFX, let s = startFX, s != 0 {
            for p in points {
                guard let d = p.parsedDate, let r = p.fxRate else { continue }
                fxPoints.append(FXPoint(date: d, rate: r, ret: (r / s - 1) * 100))
            }
            fxPoints = filterMarketHours(fxPoints) { $0.date }
        }

        return ChartModel(
            series: series,
            dates: dates,
            dIndices: dIndices,
            domain: chartDomain(series.map(\.value)),
            fxPoints: fxPoints,
            fxDomain: chartDomain(fxPoints.map(\.rate), pad: 0.05),
            showFX: showFX,
            fxSeriesName: fxName,
            stepsThroughDays: period != .oneDay && period != .fiveDays && PerformancePoint.isIntradaySeries(points)
        )
    }

    /// The 1D chart spans the day's whole trading session (04:00-20:00 New
    /// York, or the backend's window); trim any points outside it. Shared by
    /// every series (portfolio, benchmarks, FX).
    private func filterMarketHours<T>(_ items: [T], date: (T) -> Date) -> [T] {
        guard period == .oneDay, let lastD = items.last.map(date),
              let w = SessionChart.window(for: lastD, in: sessionWindows) else { return items }
        return items.filter { date($0) >= w.sessionStart && date($0) <= w.sessionEnd }
    }

    // MARK: - FX overlay

    /// The FX line's series name / legend label, e.g. "FX (THB/USD)". Cheap
    /// (O(1)) — safe to reference from per-point styling closures.
    private var fxSeriesName: String { "FX (\(currency)/USD)" }

    /// FX multiplier at the first point that carries one — the FX-return baseline.
    private var startFX: Double? { points.first(where: { $0.fxRate != nil })?.fxRate }

    /// Show the FX overlay only when the display currency isn't USD and the
    /// backend actually returned historical FX rates. Referenced O(1) times per
    /// render (legend, colors, view guards) — never inside a per-point loop.
    private var showFX: Bool { currency.uppercased() != "USD" && startFX != nil }

    private struct FXPoint: Identifiable {
        let date: Date
        let rate: Double
        let ret: Double
        var id: TimeInterval { date.timeIntervalSinceReferenceDate }
    }

    /// Map an FX rate into the primary (value) axis coordinate space so the FX
    /// line can share the value chart, and its inverse for the right-axis labels.
    /// Both take the precomputed domains — never recompute them here (hot path).
    private func fxToValueY(_ rate: Double, valueDomain: ClosedRange<Double>, fxDomain: ClosedRange<Double>) -> Double {
        guard fxDomain.upperBound > fxDomain.lowerBound else { return valueDomain.lowerBound }
        let t = (rate - fxDomain.lowerBound) / (fxDomain.upperBound - fxDomain.lowerBound)
        return valueDomain.lowerBound + t * (valueDomain.upperBound - valueDomain.lowerBound)
    }
    private func valueYToFX(_ y: Double, valueDomain: ClosedRange<Double>, fxDomain: ClosedRange<Double>) -> Double {
        guard valueDomain.upperBound > valueDomain.lowerBound else { return fxDomain.lowerBound }
        let t = (y - valueDomain.lowerBound) / (valueDomain.upperBound - valueDomain.lowerBound)
        return fxDomain.lowerBound + t * (fxDomain.upperBound - fxDomain.lowerBound)
    }
    /// Value-axis positions for the five evenly spaced FX ticks on the right axis.
    private func fxAxisPositions(valueDomain: ClosedRange<Double>, fxDomain: ClosedRange<Double>) -> [Double] {
        let n = 5
        return (0..<n).map { i in
            let rate = fxDomain.lowerBound + Double(i) / Double(n - 1) * (fxDomain.upperBound - fxDomain.lowerBound)
            return fxToValueY(rate, valueDomain: valueDomain, fxDomain: fxDomain)
        }
    }

    /// Headline stats for the selected period, matching the web PerformanceGraph:
    /// the value change (currency + %) for the Value view, and the period TWR
    /// (plus annualized when over a year) for the TWR view.
    private struct PeriodStat: Identifiable { let id = UUID(); let label: String; let text: String; let positive: Bool }

    private func pctStr(_ v: Double) -> String { Fmt.percent(v) }

    private var periodStats: [PeriodStat]? {
        let points = plotted
        guard points.count >= 2 else { return nil }
        switch view {
        case .value:
            // For 1D, quote the summary's day change rather than re-deriving one
            // from the series: both describe today's move, but they come from
            // different engines (live quotes vs. the historical valuation), and
            // the hero card above this chart shows the summary's figure.
            if period == .oneDay, let change = dayChange {
                return [PeriodStat(label: "Day Change",
                                   text: "\(Fmt.currency(change, code: currency)) (\(pctStr(dayChangePercent ?? 0)))",
                                   positive: change >= 0)]
            }
            guard let startVal = points.first?.value, let endVal = points.last?.value else { return nil }
            let change = endVal - startVal
            let pct = startVal != 0 ? change / startVal * 100 : 0
            return [PeriodStat(label: "Period Change",
                               text: "\(Fmt.currency(change, code: currency)) (\(pctStr(pct)))",
                               positive: change >= 0)]
        case .twr:
            let twrs = points.compactMap(\.twr)
            guard let startTwr = twrs.first, let endTwr = twrs.last else { return nil }
            let baseFactor = 1 + startTwr / 100
            let periodTwr = baseFactor != 0 ? ((1 + endTwr / 100) / baseFactor - 1) * 100 : endTwr
            var stats = [PeriodStat(label: "Period TWR", text: pctStr(periodTwr), positive: periodTwr >= 0)]
            if let sd = points.first?.parsedDate, let ed = points.last?.parsedDate {
                let years = ed.timeIntervalSince(sd) / (365.25 * 86400)
                if years > 1 {
                    let ann = (pow(1 + periodTwr / 100, 1 / years) - 1) * 100
                    stats.append(PeriodStat(label: "Ann. TWR", text: pctStr(ann), positive: ann >= 0))
                }
            }
            return stats
        case .drawdown:
            return nil
        }
    }

    var body: some View {
        let model = buildModel()
        return VStack(alignment: .leading, spacing: 8) {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 7) {
                    Image(systemName: "chart.xyaxis.line").appFont(.caption.weight(.semibold)).foregroundStyle(Theme.brand)
                    Text("Performance").appFont(.caption.weight(.semibold)).tracking(0.8).textCase(.uppercase)
                        .foregroundStyle(.secondary)
                    if isLoading {
                        ProgressView().controlSize(.small)
                    }
                    Spacer()
                }
                if let stats = periodStats {
                    HStack(spacing: 16) {
                        ForEach(stats) { s in
                            HStack(spacing: 6) {
                                Text(s.label).appFont(.caption2.weight(.medium)).foregroundStyle(.secondary).textCase(.uppercase)
                                Text(s.text).appFont(.callout.weight(.bold))
                                    .foregroundStyle(s.positive ? .up : .down)
                                    .lineLimit(1).minimumScaleFactor(0.7)
                            }
                        }
                        Spacer(minLength: 0)
                    }
                }
                Picker("View", selection: $view) {
                    ForEach(PerformanceView.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
            }
            Divider()

            periodRow
            if period == .custom { customDateRow }

            if isLoading && model.isEmpty {
                ProgressView()
                    .frame(height: 240)
                    .frame(maxWidth: .infinity)
            } else if model.isEmpty {
                ContentUnavailableView("No history", systemImage: "chart.xyaxis.line")
                    .frame(height: 240)
            } else {
                chart(model)
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .card(.standard)
        // Must be the *offered* width. See `readingContainerWidth`.
        .readingContainerWidth { width = $0 }
    }

    private var periodRow: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(Period.allCases) { p in
                    Button { period = p } label: {
                        Text(p.label).appFont(.caption.weight(.semibold))
                            .padding(.horizontal, 10).padding(.vertical, 4)
                            .background(period == p ? Color.brandTint : Color.inset, in: Capsule())
                            .foregroundStyle(period == p ? Color.brandInk : Color.ink2)
                    }.buttonStyle(.plain)
                }
            }.padding(.vertical, 1)
        }
    }

    private var customDateRow: some View {
        HStack(spacing: 8) {
            Text("FROM").appFont(.system(size: 11, weight: .bold)).foregroundStyle(.secondary)
            DatePicker("", selection: $customFrom, in: ...customTo, displayedComponents: .date)
                .labelsHidden().datePickerStyle(.compact).fixedSize().gregorianCalendar()
            Text("TO").appFont(.system(size: 11, weight: .bold)).foregroundStyle(.secondary)
            DatePicker("", selection: $customTo, in: customFrom...Date(), displayedComponents: .date)
                .labelsHidden().datePickerStyle(.compact).fixedSize().gregorianCalendar()
            Spacer()
        }
        .padding(.vertical, 2)
    }
    @ViewBuilder private func chart(_ model: ChartModel) -> some View {
        let domain = model.domain
        let dates = model.dates
        let dIndices = model.dIndices
        let fxDomain = model.fxDomain

        let window = dayWindow(dates)
        let runs = period == .fiveDays ? SessionChart.extendedRuns(dates, windows: sessionWindows) : []

        Group {
            if period == .oneDay {
                Chart {
                    // Pre-market and after hours: a faint neutral band, under
                    // the line. Colour carries meaning only, so not a hue.
                    if let w = window {
                        RectangleMark(xStart: .value("Date", w.sessionStart), xEnd: .value("Date", w.regularOpen))
                            .foregroundStyle(Color.ink3.opacity(0.07))
                        if w.sessionEnd > w.regularClose {
                            RectangleMark(xStart: .value("Date", w.regularClose), xEnd: .value("Date", w.sessionEnd))
                                .foregroundStyle(Color.ink3.opacity(0.07))
                        }
                    }
                    ForEach(model.series) { item in
                        if view == .value {
                            AreaMark(x: .value("Date", item.date), yStart: .value("Min", domain.lowerBound), yEnd: .value("Value", item.value))
                                .foregroundStyle(.linearGradient(colors: [Color.accentColor.opacity(0.30), Color.accentColor.opacity(0.02)], startPoint: .top, endPoint: .bottom))
                        } else if view == .drawdown {
                            AreaMark(x: .value("Date", item.date), y: .value("Value", item.value))
                                .foregroundStyle(.linearGradient(colors: [Color.down.opacity(0.30), Color.down.opacity(0.02)], startPoint: .top, endPoint: .bottom))
                        }
                        LineMark(x: .value("Date", item.date), y: .value("Value", item.value))
                            .foregroundStyle(by: .value("Series", item.series))
                            .lineStyle(seriesStroke(item.series))
                            .interpolationMethod(.monotone)
                    }
                    if view == .value, model.showFX {
                        ForEach(model.fxPoints) { fp in
                            LineMark(x: .value("Date", fp.date), y: .value("FX", fxToValueY(fp.rate, valueDomain: domain, fxDomain: fxDomain)))
                                .foregroundStyle(Theme.fx)
                                .lineStyle(StrokeStyle(lineWidth: 1.5, dash: [5, 5]))
                                .interpolationMethod(.monotone)
                        }
                    }
                }
                .chartXScale(domain: (window?.sessionStart ?? dates.first ?? Date())...(window?.sessionEnd ?? dates.last ?? Date()))
                .chartXAxis {
                    // Picked here, not by `.automatic(desiredCount:)`, which
                    // overshoots on a time scale and overprints. See `ChartAxis`.
                    let ticks = window.map { ChartAxis.ticks(SessionChart.ticks($0), count: xLabelCapacity) } ?? xTicks(dates)
                    AxisMarks(values: ticks) { value in
                        if let date = value.as(Date.self) {
                            AxisValueLabel(anchor: ChartAxis.anchor(date, in: ticks)) {
                                Text(xAxisLabel(for: date, period: period)).fixedSize()
                            }
                        }
                    }
                }
                .chartHoverTooltip(dates) { i in tooltipContent(for: dates[i], model: model) }
            } else {
                Chart {
                    // 5D: each pre-market / after-hours stretch on a faint band.
                    ForEach(Array(runs.enumerated()), id: \.offset) { _, run in
                        RectangleMark(xStart: .value("Index", run.lowerBound), xEnd: .value("Index", run.upperBound))
                            .foregroundStyle(Color.ink3.opacity(0.07))
                    }
                    ForEach(model.series) { item in
                        let xIdx = dIndices[item.date] ?? 0
                        if view == .value {
                            AreaMark(x: .value("Index", xIdx), yStart: .value("Min", domain.lowerBound), yEnd: .value("Value", item.value))
                                .foregroundStyle(.linearGradient(colors: [Color.accentColor.opacity(0.30), Color.accentColor.opacity(0.02)], startPoint: .top, endPoint: .bottom))
                        } else if view == .drawdown {
                            AreaMark(x: .value("Index", xIdx), y: .value("Value", item.value))
                                .foregroundStyle(.linearGradient(colors: [Color.down.opacity(0.30), Color.down.opacity(0.02)], startPoint: .top, endPoint: .bottom))
                        }
                        LineMark(x: .value("Index", xIdx), y: .value("Value", item.value))
                            .foregroundStyle(by: .value("Series", item.series))
                            .lineStyle(seriesStroke(item.series))
                            .interpolationMethod(.monotone)
                    }
                    if view == .value, model.showFX {
                        ForEach(model.fxPoints) { fp in
                            LineMark(x: .value("Index", dIndices[fp.date] ?? 0), y: .value("FX", fxToValueY(fp.rate, valueDomain: domain, fxDomain: fxDomain)))
                                .foregroundStyle(Theme.fx)
                                .lineStyle(StrokeStyle(lineWidth: 1.5, dash: [5, 5]))
                                .interpolationMethod(.monotone)
                        }
                    }
                }
                .chartXAxis {
                    let ticks = xIndexTicks(dates, stepsThroughDays: model.stepsThroughDays)
                    AxisMarks(values: ticks) { value in
                        if let idx = value.as(Int.self), idx >= 0, idx < dates.count {
                            AxisValueLabel(anchor: ChartAxis.anchor(idx, in: ticks)) {
                                Text(Self.xAxisLabel(for: dates[idx], period: period, stepsThroughDays: model.stepsThroughDays)).fixedSize()
                            }
                        }
                    }
                }
                .chartXScale(domain: 0...max(0, dates.count - 1))
                .chartHoverTooltip(Array(dates.indices)) { i in tooltipContent(for: dates[i], model: model) }
            }
        }
        .chartForegroundStyleScale(range: seriesColors)
        .chartYScale(domain: domain)
        .chartLegend(view == .twr && (!benchmarks.isEmpty || showFX) ? .visible : .hidden)
        .chartYAxis {
            AxisMarks { value in
                AxisGridLine()
                AxisValueLabel {
                    if let v = value.as(Double.self) {
                        Text(formatAxis(v, domain: domain, isPercent: view != .value))
                            .fixedSize()
                    }
                }
            }
            // Secondary (right) FX-rate axis for the value view, matching the web.
            if view == .value, model.showFX {
                AxisMarks(position: .trailing, values: fxAxisPositions(valueDomain: domain, fxDomain: fxDomain)) { value in
                    if let y = value.as(Double.self) {
                        AxisValueLabel {
                            Text(String(format: "%.2f", valueYToFX(y, valueDomain: domain, fxDomain: fxDomain)))
                                .foregroundStyle(Theme.fx)
                                .fixedSize()
                        }
                    }
                }
            }
        }
        .frame(height: 260)
    }

    /// Dash the FX line; every other series stays solid.
    private func seriesStroke(_ series: String) -> StrokeStyle {
        series == fxSeriesName ? StrokeStyle(lineWidth: 1.5, dash: [5, 5]) : StrokeStyle(lineWidth: 2)
    }

    /// Tooltip card for the hovered date: portfolio/benchmark rows plus the FX
    /// rate and its period return, mirroring the web PerformanceGraph tooltip.
    private func tooltipContent(for date: Date, model: ChartModel) -> ChartTooltipContent? {
        let entries = model.series.filter { $0.date == date && $0.series != model.fxSeriesName }
        var rows = entries.map {
            ChartTooltipRow(color: seriesColor($0.series), label: $0.series,
                            value: view == .value ? Fmt.currency($0.value, code: currency) : Fmt.percent($0.value))
        }
        if model.showFX, let fp = model.fxPoints.first(where: { $0.date == date }) {
            rows.append(ChartTooltipRow(color: Theme.fx, label: "FX Rate", value: String(format: "%.4f", fp.rate)))
            rows.append(ChartTooltipRow(color: Theme.fx, label: "FX Ret", value: Fmt.percent(fp.ret)))
        }
        guard !rows.isEmpty else { return nil }
        return ChartTooltipContent(title: Self.tooltipString(date, intraday: period == .oneDay || period == .fiveDays || model.stepsThroughDays), rows: rows)
    }

    /// Y-axis label: dynamically formats K, M, B for both value and percent
    private func formatAxis(_ v: Double, domain: ClosedRange<Double>, isPercent: Bool) -> String {
        let maxMagnitude = max(abs(domain.upperBound), abs(domain.lowerBound))
        let divisor: Double
        let suffix: String
        
        if maxMagnitude >= 1_000_000_000 {
            divisor = 1_000_000_000
            suffix = "B"
        } else if maxMagnitude >= 1_000_000 {
            divisor = 1_000_000
            suffix = "M"
        } else if maxMagnitude >= 1_000 {
            divisor = 1_000
            suffix = "K"
        } else {
            divisor = 1
            suffix = ""
        }
        
        let range = (domain.upperBound - domain.lowerBound) / divisor
        let step = max(range / 5, 1e-9)   // ~5 ticks
        let decimals = min(3, max(0, Int(ceil(-log10(step)))))
        
        let formattedValue = String(format: "%.\(decimals)f", v / divisor)
        if isPercent {
            return "\(formattedValue)\(suffix)%"
        } else {
            return "\(Fmt.symbol(currency))\(formattedValue)\(suffix)"
        }
    }

    private func seriesColor(_ name: String) -> Color {
        if name == "Portfolio" { return view == .drawdown ? .down : .accentColor }
        if name == fxSeriesName { return Theme.fx }
        let palette: [Color] = [.brand, .warn, .up, .plum, .plum, .dataTeal]
        if let idx = benchmarks.firstIndex(of: name) { return palette[idx % palette.count] }
        return .secondary
    }

    static func tooltipString(_ d: Date, intraday: Bool) -> String {
        let f = intraday
            ? MarketTime.formatter("EEE, dd MMM h:mm a", timeZone: MarketTime.defaultZone)
            : MarketTime.formatter("dd MMM yyyy", timeZone: MarketTime.utc)
        return f.string(from: d)
    }

    /// The widest label this period draws — what the axis budgets against.
    private var xLabelSample: String {
        switch period {
        case .oneDay: return "10:30 AM"
        case .fiveDays: return "Wed"
        case .oneMonth, .threeMonths, .sixMonths, .ytd, .oneYear: return "30 Sep"
        default: return "Sep 2010"
        }
    }

    private var xLabelCapacity: Int {
        ChartAxis.tickCapacity(xLabelSample, width: width, scale: fontScale, typeSize: typeSize)
    }

    /// The dates the axis labels, on the intraday (date-scale) chart.
    private func xTicks(_ dates: [Date]) -> [Date] {
        ChartAxis.ticks(dates, count: xLabelCapacity)
    }

    /// The same, for the index scale every other period plots against.
    /// A graph that steps through the day is labelled at the start of its days.
    private func xIndexTicks(_ dates: [Date], stepsThroughDays: Bool) -> [Int] {
        ChartAxis.ticks(stepsThroughDays ? Self.dayStarts(dates) : Array(dates.indices), count: xLabelCapacity)
    }

    /// The index of the first point of each New York day.
    static func dayStarts(_ dates: [Date]) -> [Int] {
        var previous: String?
        return dates.indices.filter { i in
            let day = SessionChart.nyDay(dates[i])
            defer { previous = day }
            return day != previous
        }
    }

    private func xAxisLabel(for d: Date, period: Period) -> String {
        Self.xAxisLabel(for: d, period: period)
    }

    static func xAxisLabel(for d: Date, period: Period, stepsThroughDays: Bool = false) -> String {
        if stepsThroughDays {
            return MarketTime.formatter("dd MMM", timeZone: MarketTime.defaultZone).string(from: d)
        }
        let f: DateFormatter
        switch period {
        case .oneDay: f = MarketTime.formatter("h:mm a", timeZone: MarketTime.defaultZone)
        case .fiveDays: f = MarketTime.formatter("E", timeZone: MarketTime.defaultZone)
        // Daily points: read in UTC, the zone the API wrote them in. Up to a
        // year the label drops the year, never the day; past that a tick is a
        // month of a year, as on the web graph.
        case .oneMonth, .threeMonths, .sixMonths, .ytd, .oneYear: f = MarketTime.formatter("dd MMM", timeZone: MarketTime.utc)
        default: f = MarketTime.formatter("MMM yyyy", timeZone: MarketTime.utc)
        }
        return f.string(from: d)
    }

    private var seriesColors: [Color] {
        let palette: [Color] = [.brand, .warn, .up, .plum, .plum, .dataTeal]
        switch view {
        case .value: return [.accentColor]
        case .drawdown: return [.down]
        case .twr:
            // Order must match series first-appearance in seriesData: Portfolio,
            // benchmarks, then the FX return line.
            return [.accentColor] + Array(palette.prefix(benchmarks.count)) + (showFX ? [Theme.fx] : [])
        }
    }
}
