import SwiftUI
import Charts

/// The valuation / earnings / profitability / market readings for one company,
/// presented as either a dense 4-panel grid or historical time-series graphs.
///
/// Mirrors `web_app/components/StockKeyMetrics.tsx`.
struct StockKeyMetricsView: View {
    let metrics: [String: Double]
    var beta: Double?
    var averageVolume: Double?
    var viewModel: StockDetailViewModel?

    @Environment(\.horizontalSizeClass) private var hSizeClass
    @State private var viewMode: ViewMode = .grid
    @State private var selectedGroup: String = "Valuation"
    @State private var range: StatementRange = .fiveYears

    enum ViewMode: String, CaseIterable {
        case grid = "Table"
        case graphs = "Graphs"
    }

    struct MetricChartDef: Identifiable {
        var id: String { dataKey }
        let group: String
        let dataKey: String
        let title: String
        let color: Color
        var isPercent: Bool = false
        var isCount: Bool = false
    }

    static let chartDefs: [MetricChartDef] = [
        // 1. Valuation
        MetricChartDef(group: "Valuation", dataKey: "P/E Ratio", title: "Price to Earnings (P/E)", color: Color(hex: 0x1F9D6C)),
        MetricChartDef(group: "Valuation", dataKey: "P/S Ratio", title: "Price to Sales (P/S)", color: Color(hex: 0x259A91)),
        MetricChartDef(group: "Valuation", dataKey: "P/B Ratio", title: "Price to Book (P/B)", color: Color(hex: 0x9A5DB8)),
        MetricChartDef(group: "Valuation", dataKey: "EV/EBITDA", title: "EV / EBITDA", color: Color(hex: 0xC8921E)),
        MetricChartDef(group: "Valuation", dataKey: "EV/Sales", title: "EV / Sales", color: Color(hex: 0xC2588A)),
        MetricChartDef(group: "Valuation", dataKey: "P/FCF Ratio", title: "Price to Free Cash Flow (P/FCF)", color: Color(hex: 0x259A91)),
        MetricChartDef(group: "Valuation", dataKey: "Dividend Yield (%)", title: "Dividend Yield", color: Color(hex: 0x1F9D6C), isPercent: true),

        // 2. Profitability
        MetricChartDef(group: "Profitability", dataKey: "Return on Invested Capital (ROIC) (%)", title: "Return on Invested Capital (ROIC)", color: Color(hex: 0xC2588A), isPercent: true),
        MetricChartDef(group: "Profitability", dataKey: "Return on Equity (ROE) (%)", title: "Return on Equity (ROE)", color: Color(hex: 0x1F9D6C), isPercent: true),
        MetricChartDef(group: "Profitability", dataKey: "Return on Assets (ROA) (%)", title: "Return on Assets (ROA)", color: Color(hex: 0x259A91), isPercent: true),
        MetricChartDef(group: "Profitability", dataKey: "Gross Profit Margin (%)", title: "Gross Margin", color: Color(hex: 0x9A5DB8), isPercent: true),
        MetricChartDef(group: "Profitability", dataKey: "Net Profit Margin (%)", title: "Net Margin", color: Color(hex: 0xC8921E), isPercent: true),
        MetricChartDef(group: "Profitability", dataKey: "Free Cash Flow Margin (%)", title: "Free Cash Flow Margin", color: Color(hex: 0x259A91), isPercent: true),

        // 3. Balance Sheet
        MetricChartDef(group: "Balance Sheet", dataKey: "Current Ratio", title: "Current Ratio", color: Color(hex: 0x1F9D6C)),
        MetricChartDef(group: "Balance Sheet", dataKey: "Quick Ratio", title: "Quick Ratio", color: Color(hex: 0x259A91)),
        MetricChartDef(group: "Balance Sheet", dataKey: "Debt-to-Equity Ratio", title: "Debt to Equity", color: Color(hex: 0xC8921E)),
        MetricChartDef(group: "Balance Sheet", dataKey: "Long-Term Debt to Equity", title: "LT Debt to Equity", color: Color(hex: 0x9A5DB8)),
        MetricChartDef(group: "Balance Sheet", dataKey: "Interest Coverage Ratio", title: "Interest Coverage Ratio", color: Color(hex: 0xC2588A)),
        MetricChartDef(group: "Balance Sheet", dataKey: "Asset Turnover", title: "Asset Turnover", color: Color(hex: 0x259A91)),
        MetricChartDef(group: "Balance Sheet", dataKey: "Diluted Shares Outstanding", title: "Diluted Shares Outstanding", color: Color(hex: 0x6A6C74), isCount: true),

        // 4. Earnings & Sales
        MetricChartDef(group: "Earnings & Sales", dataKey: "Diluted EPS", title: "Diluted EPS ($)", color: Color(hex: 0x1F9D6C)),
        MetricChartDef(group: "Earnings & Sales", dataKey: "Total Revenue", title: "Total Revenue (Sales)", color: Color(hex: 0x259A91), isCount: true),
        MetricChartDef(group: "Earnings & Sales", dataKey: "Revenue Growth YoY (%)", title: "Revenue Growth YoY", color: Color(hex: 0x9A5DB8), isPercent: true),
        MetricChartDef(group: "Earnings & Sales", dataKey: "EPS Growth YoY (%)", title: "EPS Growth YoY", color: Color(hex: 0xC2588A), isPercent: true),
        MetricChartDef(group: "Earnings & Sales", dataKey: "Operating Margin (%)", title: "Operating Margin", color: Color(hex: 0xC8921E), isPercent: true),
    ]

    private var columns: Int { hSizeClass == .regular ? 2 : 1 }

    private var populatedGroups: [StockMetric.Group] {
        StockMetric.Group.allCases.filter { group in
            StockMetric.inGroup(group).contains { metrics[$0.field] != nil }
                || (group == .market && !extraRows.isEmpty)
        }
    }

    private var extraRows: [(label: String, value: String)] {
        var rows: [(String, String)] = []
        if let beta { rows.append(("Beta", String(format: "%.2f", beta))) }
        if let averageVolume { rows.append(("Avg Volume", StockMetric.compactCount(averageVolume))) }
        return rows
    }

    var body: some View {
        if !populatedGroups.isEmpty {
            VStack(alignment: .leading, spacing: 12) {
                headerRow

                if viewMode == .grid {
                    LazyVGrid(
                        columns: Array(repeating: GridItem(.flexible(), spacing: 12, alignment: .top),
                                       count: columns),
                        alignment: .leading, spacing: 12
                    ) {
                        ForEach(populatedGroups, id: \.self) { group in
                            panel(group)
                        }
                    }
                } else if let vm = viewModel {
                    graphsView(vm)
                }
            }
            .task(id: viewMode) {
                if viewMode == .graphs, let vm = viewModel, vm.ratios == nil {
                    await vm.loadRatios()
                }
            }
            .onChange(of: viewMode) { _, mode in
                if mode == .graphs, let vm = viewModel, vm.ratios == nil {
                    Task { await vm.loadRatios() }
                }
            }
        }
    }

    // MARK: - Header

    private var headerRow: some View {
        Group {
            if hSizeClass == .compact {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        HStack(spacing: 6) {
                            Image(systemName: "square.grid.3x3").foregroundStyle(Color.brandIndigo)
                            Text("Key Metrics").appFont(.headline)
                        }
                        Spacer()
                        if viewModel != nil {
                            Picker("", selection: $viewMode) {
                                ForEach(ViewMode.allCases, id: \.self) { mode in
                                    Text(mode.rawValue).tag(mode)
                                }
                            }
                            .pickerStyle(.segmented)
                            .frame(width: 140)
                        }
                    }
                    if viewMode == .grid {
                        legend
                    } else if let vm = viewModel {
                        HStack(spacing: 6) {
                            Picker("", selection: $range) {
                                ForEach(StatementRange.allCases) { r in
                                    Text(r.rawValue == "MAX" ? "ALL" : r.rawValue).tag(r)
                                }
                            }
                            .pickerStyle(.segmented)

                            periodPicker(vm)
                        }
                    }
                }
            } else {
                HStack(alignment: .center) {
                    HStack(spacing: 8) {
                        Label("Key Metrics", systemImage: "square.grid.3x3").appFont(.headline)

                        if viewModel != nil {
                            Picker("", selection: $viewMode) {
                                ForEach(ViewMode.allCases, id: \.self) { mode in
                                    Text(mode.rawValue).tag(mode)
                                }
                            }
                            .pickerStyle(.segmented)
                            .frame(width: 140)
                        }
                    }

                    Spacer(minLength: 12)

                    if viewMode == .grid {
                        legend
                    } else if let vm = viewModel {
                        HStack(spacing: 6) {
                            Picker("", selection: $range) {
                                ForEach(StatementRange.allCases) { r in
                                    Text(r.rawValue == "MAX" ? "ALL" : r.rawValue).tag(r)
                                }
                            }
                            .pickerStyle(.segmented)
                            .frame(width: 140)

                            periodPicker(vm)
                        }
                    }
                }
            }
        }
    }

    private var legend: some View {
        HStack(spacing: 4) {
            Text("Green").foregroundStyle(Color.up).fontWeight(.semibold)
            Text("beats,")
            Text("red").foregroundStyle(Color.down).fontWeight(.semibold)
            Text("trails a typical S&P 500 company")
        }
        .appFont(.caption2)
        .foregroundStyle(.secondary)
        .lineLimit(1)
        .minimumScaleFactor(0.8)
    }

    private func periodPicker(_ vm: StockDetailViewModel) -> some View {
        Picker("", selection: Binding(
            get: { vm.ratiosPeriod },
            set: { p in Task { await vm.loadRatios(period: p) } }
        )) {
            ForEach(StatementPeriod.allCases) { p in Text(p.title).tag(p) }
        }
        .pickerStyle(.segmented)
        .frame(width: 160)
    }

    // MARK: - Grid Panel View

    private func panel(_ group: StockMetric.Group) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionLabel(title: group.rawValue)
                .padding(.bottom, 6)

            ForEach(StockMetric.inGroup(group)) { metric in
                let value = metrics[metric.field]
                row(
                    metric.label,
                    value.map { metric.formatted($0) } ?? "–",
                    value.map { metric.tone($0) } ?? .secondary.opacity(0.5)
                ) {
                    if viewModel != nil {
                        let grpName: String = (group == .market ? "Valuation" : group.rawValue)
                        selectedGroup = grpName
                        viewMode = .graphs
                    }
                }
                Divider().opacity(0.3)
            }
            if group == .market {
                ForEach(extraRows, id: \.label) { extra in
                    row(extra.label, extra.value, .primary)
                    Divider().opacity(0.3)
                }
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 10)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(Color.cardBg, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(Color.cardBorder.opacity(0.5), lineWidth: 0.8))
    }

    private func row(_ label: String, _ value: String, _ tone: Color, action: (() -> Void)? = nil) -> some View {
        Button {
            action?()
        } label: {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(label)
                    .appFont(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Spacer(minLength: 8)
                Text(value)
                    .appFont(.caption.weight(.semibold))
                    .monospacedDigit()
                    .foregroundStyle(tone)
                    .lineLimit(1).minimumScaleFactor(0.7)
            }
            .padding(.vertical, 4)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    // MARK: - Graphs View

    @ViewBuilder
    private func graphsView(_ vm: StockDetailViewModel) -> some View {
        let groups = ["Valuation", "Earnings & Sales", "Profitability", "Balance Sheet"]
        let rawHistory = vm.ratios?.historical ?? []
        let rangeLimit = range.periods(vm.ratiosPeriod)
        let history = Array(rawHistory.prefix(rangeLimit))
        let activeDefs = Self.chartDefs.filter { $0.group == selectedGroup }

        VStack(alignment: .leading, spacing: 14) {
            // Category selector
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(groups, id: \.self) { grp in
                        Button {
                            selectedGroup = grp
                        } label: {
                            Text(grp)
                                .appFont(.caption.weight(.semibold))
                                .padding(.horizontal, 10).padding(.vertical, 5)
                                .background(selectedGroup == grp ? Color.brandTint : Color.inset, in: Capsule())
                                .foregroundStyle(selectedGroup == grp ? Color.brandInk : Color.ink2)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }

            if vm.isLoadingRatios {
                ProgressView().frame(maxWidth: .infinity, minHeight: 180)
            } else if history.isEmpty {
                VStack(spacing: 12) {
                    ContentUnavailableView("No ratio data available", systemImage: "chart.line.uptrend.xyaxis")
                    Button("Reload Ratios") {
                        Task { await vm.loadRatios() }
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                }
                .frame(maxWidth: .infinity, minHeight: 180)
            } else {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 280), spacing: 14)], spacing: 14) {
                    ForEach(activeDefs) { def in
                        chartCard(def, history: history, period: vm.ratiosPeriod)
                    }
                }
            }
        }
        .task(id: vm.ratiosPeriod) {
            if vm.ratios == nil {
                await vm.loadRatios()
            }
        }
    }

    private func chartCard(_ def: MetricChartDef, history: [[String: JSONValue]], period: StatementPeriod) -> some View {
        let points = FiledPeriodChart.points(history, key: def.dataKey)

        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(def.title)
                    .appFont(.caption.weight(.bold))
                    .foregroundStyle(.secondary)
                    .textCase(.uppercase)
                    .lineLimit(1)
                Spacer(minLength: 8)
                if let last = points.last {
                    Text(formatRatioVal(last.value, isPercent: def.isPercent, isCount: def.isCount))
                        .appFont(.caption.weight(.bold))
                        .monospacedDigit()
                        .foregroundStyle(def.color)
                        .lineLimit(1).minimumScaleFactor(0.7)
                }
            }

            if points.isEmpty {
                Text("No data filed").appFont(.caption2).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity).frame(height: 140)
            } else {
                FiledPeriodChart(
                    points: points,
                    color: def.color,
                    periodType: period,
                    height: 140,
                    label: def.title,
                    format: { formatRatioVal($0, isPercent: def.isPercent, isCount: def.isCount) }
                )
            }
        }
        .padding(12)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.quaternary, lineWidth: 1))
    }

    private func formatRatioVal(_ v: Double, isPercent: Bool, isCount: Bool) -> String {
        if isCount { return StockMetric.compactCount(v) }
        return isPercent ? Fmt.percent(v) : Fmt.number(v, fractionDigits: 2)
    }
}
