import SwiftUI

/// Performance tab — mirrors the web app's Dashboard composition and order
/// (lib/dashboard_constants.ts DEFAULT_ITEMS + page.tsx).
struct DashboardView: View {
    @EnvironmentObject private var appState: AppState
    @StateObject private var viewModel = DashboardViewModel()
    #if os(iOS)
    @Environment(\.horizontalSizeClass) private var hSize
    private var isPhone: Bool { hSize == .compact }
    #else
    private var isPhone: Bool { false }
    #endif

    private var cur: String { appState.displayCurrency }

    var body: some View {
        #if os(iOS)
        ScrollView {
            VStack(spacing: 0) {
                VStack(spacing: 16) {
                    if let error = viewModel.errorMessage { errorBanner(error) }
                    else if !viewModel.widgetErrors.isEmpty { errorBanner("Some analytics are unavailable. Retry to update them.") }

                    // Overview
                    if vis("portfolioHero") {
                        PortfolioHeroCard(metrics: viewModel.metrics, currency: cur, longHistory: viewModel.heroHistory, intradayHistory: viewModel.heroIntraday, wtdHistory: viewModel.heroWTD, mtdHistory: viewModel.heroMTD, isTrading: appState.marketSession?.isTrading == true, sessionWindows: appState.sessionWindows, isLoading: viewModel.isLoading, onOpenMTD: { await viewModel.loadHeroMTD() })
                    }
                    if vis("todayStrip") {
                        TodayStripCard(holdings: viewModel.holdings, currency: cur,
                                       portfolioDayPct: viewModel.metrics?.dayChangePercent,
                                       indices: appState.indices,
                                       onSelectSymbol: { appState.openStock($0) })
                    }

                    // Insights & Events
                    if anyInsightsVisible { sectionDivider("Insights & Events") }
                    eventsAndInsights

                    // Compact metric grid (visible scalar cards, in DEFAULT_ITEMS order)
                    if anyMetricVisible { sectionDivider("Key Metrics") }
                    metricGrid

                    // Analytics
                    if anyAnalyticsVisible { sectionDivider("Analytics") }
                    if vis("portfolioDonut") {
                        PortfolioCompositionCard(holdings: viewModel.holdings, currency: cur)
                    }
                    if vis("performanceGraph") {
                        PerformanceChartView(points: viewModel.history, currency: cur,
                                             benchmarks: appState.benchmarks, period: $appState.period,
                                             customFrom: $appState.customFrom, customTo: $appState.customTo,
                                             isLoading: viewModel.isLoading,
                                             dayChange: viewModel.metrics?.dayChangeDisplay,
                                             dayChangePercent: viewModel.metrics?.dayChangePercent,
                                             sessionWindows: appState.sessionWindows,
                                             liveValue: appState.marketSession?.isTrading == true ? viewModel.metrics?.marketValue : nil)
                    }
                    detailedAnalyticsButton
                    if vis("projection") {
                        ProjectionCardView(projection: viewModel.projection, currency: cur,
                                           backtest: viewModel.projectionBacktest,
                                           isLoadingBacktest: viewModel.isLoadingBacktest,
                                           onShowBacktest: { await viewModel.loadProjectionBacktest(currency: cur, accounts: appState.accountsQuery) })
                    }
                    if vis("riskMetrics") {
                        if let health = viewModel.health {
                            twoColumn(PortfolioHealthCard(health: health), RiskMetricsCard(risk: viewModel.risk))
                        } else {
                            RiskMetricsCard(risk: viewModel.risk)
                        }
                    }
                    attributionRow
                }
                .padding(isPhone ? 14 : 20)
            }
        }
        .macMinSize(width: 900, height: 600)
        .task {
            if !appState.didLoadSettings { await appState.loadSettings() }
            reload()
        }
        .onChange(of: selectionSignature) { _, _ in reload() }
        .onReceive(NotificationCenter.default.publisher(for: .refreshRequested)) { _ in reload(force: true) }
        .onChange(of: viewModel.isLoading) { _, loading in appState.isRefreshing = loading || viewModel.backendRefreshing }
        .onChange(of: viewModel.backendRefreshing) { _, refreshing in appState.isRefreshing = refreshing || viewModel.isLoading }
        .onChange(of: viewModel.calculatedAt) { _, date in appState.lastUpdated = date }
        #else
        VStack(spacing: 0) {
            ScrollView {
                VStack(spacing: 16) {
                    if let error = viewModel.errorMessage { errorBanner(error) }
                    else if !viewModel.widgetErrors.isEmpty { errorBanner("Some analytics are unavailable. Retry to update them.") }

                    // Overview
                    if vis("portfolioHero") {
                        PortfolioHeroCard(metrics: viewModel.metrics, currency: cur, longHistory: viewModel.heroHistory, intradayHistory: viewModel.heroIntraday, wtdHistory: viewModel.heroWTD, mtdHistory: viewModel.heroMTD, isTrading: appState.marketSession?.isTrading == true, sessionWindows: appState.sessionWindows, isLoading: viewModel.isLoading, onOpenMTD: { await viewModel.loadHeroMTD() })
                    }
                    if vis("todayStrip") {
                        TodayStripCard(holdings: viewModel.holdings, currency: cur,
                                       portfolioDayPct: viewModel.metrics?.dayChangePercent,
                                       indices: appState.indices,
                                       onSelectSymbol: { appState.openStock($0) })
                    }

                    // Insights & Events
                    if anyInsightsVisible { sectionDivider("Insights & Events") }
                    eventsAndInsights

                    // Compact metric grid (visible scalar cards, in DEFAULT_ITEMS order)
                    if anyMetricVisible { sectionDivider("Key Metrics") }
                    metricGrid

                    // Analytics
                    if anyAnalyticsVisible { sectionDivider("Analytics") }
                    if vis("portfolioDonut") {
                        PortfolioCompositionCard(holdings: viewModel.holdings, currency: cur)
                    }
                    if vis("performanceGraph") {
                        PerformanceChartView(points: viewModel.history, currency: cur,
                                             benchmarks: appState.benchmarks, period: $appState.period,
                                             customFrom: $appState.customFrom, customTo: $appState.customTo,
                                             isLoading: viewModel.isLoading,
                                             dayChange: viewModel.metrics?.dayChangeDisplay,
                                             dayChangePercent: viewModel.metrics?.dayChangePercent,
                                             sessionWindows: appState.sessionWindows,
                                             liveValue: appState.marketSession?.isTrading == true ? viewModel.metrics?.marketValue : nil)
                    }
                    detailedAnalyticsButton
                    if vis("projection") {
                        ProjectionCardView(projection: viewModel.projection, currency: cur,
                                           backtest: viewModel.projectionBacktest,
                                           isLoadingBacktest: viewModel.isLoadingBacktest,
                                           onShowBacktest: { await viewModel.loadProjectionBacktest(currency: cur, accounts: appState.accountsQuery) })
                    }
                    if vis("riskMetrics") {
                        if let health = viewModel.health {
                            twoColumn(PortfolioHealthCard(health: health), RiskMetricsCard(risk: viewModel.risk))
                        } else {
                            RiskMetricsCard(risk: viewModel.risk)
                        }
                    }
                    attributionRow
                }
                .padding(20)
            }
        }
        .macMinSize(width: 900, height: 600)
        .task {
            if !appState.didLoadSettings { await appState.loadSettings() }
            reload()
        }
        .onChange(of: selectionSignature) { _, _ in reload() }
        .onReceive(NotificationCenter.default.publisher(for: .refreshRequested)) { _ in reload(force: true) }
        .onChange(of: viewModel.isLoading) { _, loading in appState.isRefreshing = loading || viewModel.backendRefreshing }
        .onChange(of: viewModel.backendRefreshing) { _, refreshing in appState.isRefreshing = refreshing || viewModel.isLoading }
        .onChange(of: viewModel.calculatedAt) { _, date in appState.lastUpdated = date }
        #endif
    }

    private func sectionDivider(_ label: String) -> some View {
        HStack(spacing: 12) {
            LinearGradient(colors: [.clear, Color.cardBorder.opacity(0.7), .clear], startPoint: .leading, endPoint: .trailing)
                .frame(height: 1)
            SectionLabel(title: label)
                .fixedSize()
            LinearGradient(colors: [.clear, Color.cardBorder.opacity(0.7), .clear], startPoint: .leading, endPoint: .trailing)
                .frame(height: 1)
        }
        .padding(.top, 6)
        .padding(.bottom, 2)
    }

    private func twoColumn<L: View, R: View>(_ left: L, _ right: R) -> some View {
        AdaptiveTwoColumn(left: left, right: right, spacing: 16)
    }

    private var detailedAnalyticsButton: some View {
        let ids = ["projection", "riskMetrics", "sectorContribution", "topContributors"]
        let expanded = ids.contains(where: vis)
        return Button(expanded ? "Hide detailed analytics" : "Show detailed analytics") {
            for id in ids where vis(id) == expanded { appState.toggle(.performance, id) }
        }.buttonStyle(.bordered)
        .accessibilityValue(expanded ? "Expanded" : "Collapsed")
    }

    private func vis(_ id: String) -> Bool { appState.isVisible(.performance, id) }
    private var anyInsightsVisible: Bool {
        vis("dashboardEvents") || vis("dashboardInsights") || vis("trendSignal")
    }
    private var anyMetricVisible: Bool { metricOrder.contains(where: vis) }
    private var anyAnalyticsVisible: Bool {
        vis("portfolioDonut") || vis("performanceGraph") || vis("projection") || vis("riskMetrics") || vis("sectorContribution") || vis("topContributors")
    }

    @ViewBuilder private var eventsAndInsights: some View {
        let events = vis("dashboardEvents")
        if events {
            twoColumn(UpcomingEventsCard(dividends: viewModel.dividendEvents,
                                         earnings: viewModel.earningsEvents, currency: cur,
                                         onSelectSymbol: { appState.openStock($0) }),
                      trendAndInsightsColumn)
        } else {
            trendAndInsightsColumn
        }
    }

    /// The market trend indicator stacked above insights — the short panels
    /// share one column so the long events list can fill the other.
    @ViewBuilder private var trendAndInsightsColumn: some View {
        VStack(spacing: 16) {
            if vis("trendSignal") { MarketTrendPanel() }
            if vis("dashboardInsights") {
                ActionableInsightsCard(holdings: viewModel.holdings, currency: cur,
                                       targets: appState.targetAllocation)
            }
        }
    }

    @ViewBuilder private var attributionRow: some View {
        if let attr = viewModel.attribution {
            let sector = vis("sectorContribution")
            let top = vis("topContributors")
            if sector && top {
                twoColumn(SectorAttributionCard(attribution: attr, currency: cur), topContributors(attr))
            } else if sector {
                SectorAttributionCard(attribution: attr, currency: cur)
            } else if top {
                topContributors(attr)
            }
        }
    }

    private func topContributors(_ attr: Attribution) -> some View {
        TopContributorsCard(attribution: attr, currency: cur,
                            accounts: appState.accountsQuery, showClosed: appState.showClosed,
                            onSelectSymbol: { appState.openStock($0) })
    }

    private var metricOrder: [String] { TabLayout.metricCardOrder }

    // Compact metric grid: the web's 12 scalar cards, filtered by Layout visibility, in order.
    private var metricGrid: some View {
        let m = viewModel.metrics
        func pct(_ v: Double?) -> String? { v == nil ? nil : Fmt.percent(v, includeSign: true) }
        // YTD Return: the summary's YTD TWR (a percent); risk metrics carry the
        // same figure, from the same backend helper, as a fraction — mirrors
        // the web Dashboard.
        let ytdReturn: Double? = m?.ytdReturn ?? viewModel.risk?.ytdReturn.map { $0 * 100 }
        let byId: [String: MetricCard] = [
            "totalReturn": MetricCard(
                title: "Total Return",
                value: Fmt.currency(m?.totalGain, code: cur),
                subtitle: pct(m?.totalReturnPct),
                tint: Fmt.tint(for: m?.totalGain),
                accent: Color.brandIndigo,
                icon: "waveform.path.ecg"
            ),
            "unrealizedGL": MetricCard(
                title: "Unrealized G/L",
                value: Fmt.currency(m?.unrealizedGain, code: cur),
                subtitle: pct(m?.unrealizedReturnPct),
                tint: Fmt.tint(for: m?.unrealizedGain),
                accent: Color.brandIndigo,
                icon: "chart.line.uptrend.xyaxis"
            ),
            "realizedGain": MetricCard(
                title: "Realized Gain",
                value: Fmt.currency(m?.realizedGain, code: cur),
                tint: Fmt.tint(for: m?.realizedGain),
                accent: Color.brandPurple,
                icon: "dollarsign.square"
            ),
            "annualTWR": MetricCard(
                title: "Total TWR",
                value: Fmt.percent(m?.cumulativeTWR, includeSign: true),
                subtitle: m?.annualizedTWR != nil ? "\(Fmt.percent(m?.annualizedTWR, includeSign: true)) p.a." : nil,
                tint: Fmt.tint(for: m?.cumulativeTWR),
                accent: Color.brandIndigo,
                icon: "percent"
            ),
            "mwr": MetricCard(
                title: "IRR (MWR)",
                value: Fmt.percent(m?.portfolioMWR, includeSign: true),
                subtitle: "p.a.",
                tint: Fmt.tint(for: m?.portfolioMWR),
                accent: Color.brandCyan,
                icon: "chart.xyaxis.line"
            ),
            "ytdDividends": MetricCard(
                title: "Total Dividends",
                value: Fmt.currency(m?.dividends, code: cur),
                tint: .up,
                accent: Color.brandEmerald,
                icon: "dollarsign.circle"
            ),
            "dividendYield": MetricCard(
                title: "Dividend Yield",
                value: Fmt.percent(m?.dividendReturnCumulative),
                subtitle: m?.dividendReturnAnnualized != nil ? "\(Fmt.percent(m?.dividendReturnAnnualized)) p.a." : nil,
                tint: Fmt.tint(for: m?.dividendReturnCumulative),
                accent: Color.brandAmber,
                icon: "percent"
            ),
            "ytdReturn": MetricCard(
                title: "YTD Return",
                value: Fmt.percent(ytdReturn, includeSign: true),
                tint: Fmt.tint(for: ytdReturn),
                accent: Color.brand,
                icon: "chart.line.uptrend.xyaxis"
            ),
            "cashBalance": MetricCard(
                title: "Cash Balance",
                value: Fmt.currency(m?.cashBalance, code: cur),
                tint: .primary,
                accent: Color.brandSky,
                icon: "dollarsign.circle"
            ),
            "fxGL": MetricCard(
                title: "FX Gain/Loss",
                value: Fmt.currency(m?.fxGainLossDisplay, code: cur),
                subtitle: pct(m?.fxGainLossPct),
                tint: Fmt.tint(for: m?.fxGainLossDisplay),
                accent: Color.brandAmber,
                icon: "arrow.left.arrow.right"
            ),
            "fees": MetricCard(
                title: "Fees",
                value: Fmt.currency(m?.commissions, code: cur),
                tint: .down,
                accent: Color.brandRose,
                icon: "receipt"
            ),
            "taxes": MetricCard(
                title: "Taxes",
                value: Fmt.currency(m?.taxes, code: cur),
                tint: .down,
                accent: Color.brandRose,
                icon: "doc.text"
            ),
        ]
        let cards = metricOrder.filter { vis($0) }.compactMap { byId[$0] }
        #if os(macOS)
        let columns = Array(repeating: GridItem(.flexible(), spacing: 12), count: 6)
        #else
        let columns = [GridItem(.adaptive(minimum: 170), spacing: 12)]
        #endif
        return LazyVGrid(columns: columns, spacing: 12) {
            ForEach(cards) { MetricCardView(card: $0) }
        }
    }

    private func errorBanner(_ message: String) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
            Text(message)
            Spacer()
            Button("Retry") { reload(force: true) }
        }
        .appFont(.callout)
        .padding(12)
        .background(.down.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
        .foregroundStyle(.down)
    }

    private var selectionSignature: String {
        let accounts = appState.selectedAccounts.sorted().joined(separator: ",")
        let benches = appState.benchmarks.sorted().joined(separator: ",")
        let custom = appState.period == .custom ? "\(appState.customFromYMD)>\(appState.customToYMD)" : ""
        return "\(cur)|\(appState.period.rawValue)|\(custom)|\(appState.showClosed)|\(accounts)|\(benches)|\(appState.visibleOrdered(.performance))"
    }

    private func reload(force: Bool = false) {
        viewModel.reload(currency: cur, accounts: appState.accountsQuery, period: appState.period,
                         showClosed: appState.showClosed, benchmarks: appState.benchmarks,
                         customFrom: appState.period == .custom ? appState.customFromYMD : nil,
                         customTo: appState.period == .custom ? appState.customToYMD : nil,
                         visibleItems: Set(appState.visibleOrdered(.performance)), force: force)
    }
}
