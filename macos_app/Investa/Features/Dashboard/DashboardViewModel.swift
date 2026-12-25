import Combine
import Foundation

/// Loads and holds the Performance tab's data: headline metrics, full summary,
/// holdings, performance history (with benchmarks), risk metrics, portfolio
/// health, attribution, and the dividend calendar. Refetches when the shared
/// selection (currency / accounts / period / benchmarks) changes.
@MainActor
final class DashboardViewModel: ObservableObject {
    @Published var metrics: Metrics?
    @Published var holdings: [Holding] = []
    @Published var history: [PerformancePoint] = []
    /// 1-year daily history used by the hero card's WTD/MTD/YTD/1Y selector,
    /// independent of the global period that drives the performance graph.
    @Published var heroHistory: [PerformancePoint] = []
    @Published var heroIntraday: [PerformancePoint] = []
    @Published var heroWTD: [PerformancePoint] = []
    /// The market month in half-hour steps, fetched once MTD is opened.
    @Published var heroMTD: [PerformancePoint] = []
    @Published var risk: RiskMetrics?
    @Published var projection: Projection?
    /// Loaded only when the user opens the projection card's Backtest tab —
    /// the walk-forward refit is far too heavy to run on every dashboard load.
    @Published var projectionBacktest: ProjectionBacktest?
    @Published var isLoadingBacktest = false
    @Published var health: PortfolioHealth?
    @Published var attribution: Attribution?
    @Published var dividendEvents: [DividendEvent] = []
    @Published var earningsEvents: [EarningsEvent] = []

    @Published var isLoading = false
    @Published var errorMessage: String?
    @Published var widgetErrors: [String: String] = [:]
    @Published var calculatedAt: Date?
    @Published var backendRefreshing = false
    private var generation = UUID()
    private var loadedScope: String?
    private var chartCache: [String: [PerformancePoint]] = [:]
    /// The request whose own points `history` holds; nil while it shows the
    /// daily stand-in of a finer-stepped period, or nothing.
    private var shownChartKey: String?

    private let api: APIClient
    private var loadTask: Task<Void, Never>?
    /// Selection the loaded backtest belongs to, so re-opening the tab doesn't refetch.
    private var backtestKey: String?
    /// Whether the user has opened the Backtest tab this session — once they
    /// have, a reload refetches it instead of leaving the tab empty.
    private var backtestRequested = false

    private var holdingsQuery: [URLQueryItem] = []
    private var heroMTDQuery: [URLQueryItem] = []
    /// Whether MTD has been opened: once it has, a reload refetches it.
    private var heroMTDRequested = false
    private var reviewCancellable: AnyCancellable?

    init(api: APIClient = .shared) {
        self.api = api
        // Here rather than in the view, which may be off screen behind the
        // stock page when the review arrives.
        reviewCancellable = NotificationCenter.default.publisher(for: .aiReviewLoaded)
            .compactMap { $0.object as? ReviewedScore }
            .sink { [weak self] reviewed in
                Task { @MainActor [weak self] in await self?.refreshHoldings(after: reviewed) }
            }
    }

    /// Re-read the holdings when a review has changed a holding's AI score.
    /// They are costly to compute, so an unchanged score reloads nothing.
    func refreshHoldings(after reviewed: ReviewedScore) async {
        let changed = holdings.contains {
            $0.symbol == reviewed.symbol && abs(($0.double("ai_score") ?? -1) - reviewed.score) > 0.001
        }
        guard changed else { return }
        await fetch("/holdings", query: holdingsQuery, revision: generation, enabled: true) { (value: [Holding]) in
            self.holdings = value
        }
    }

    /// Portfolio data is independent of the chart period. Publish each resource
    /// when it arrives, and reject every update belonging to an old selection.
    func reload(currency: String, accounts: [String]?, period: Period, showClosed: Bool, benchmarks: [String],
                customFrom: String? = nil, customTo: String? = nil,
                visibleItems: Set<String> = TabLayout.performanceInitialVisible, force: Bool = false) {
        loadTask?.cancel()
        generation = UUID()
        let revision = generation
        let scope = "\(APIConfig.baseURL)|\(currency)|\((accounts ?? []).sorted())|\(showClosed)|\(visibleItems.sorted())"
        let sameSelection = loadedScope == scope
        let sameScope = sameSelection && !force
        if !sameSelection {
            loadedScope = nil
            metrics = nil; holdings = []; risk = nil; projection = nil; health = nil
            attribution = nil; dividendEvents = []; earningsEvents = []
            heroHistory = []; heroIntraday = []; heroWTD = []; heroMTD = []; calculatedAt = nil; backendRefreshing = false
            projectionBacktest = nil; backtestKey = nil; isLoadingBacktest = false; chartCache.removeAll()
            history = []; shownChartKey = nil
        }
        widgetErrors = [:]; errorMessage = nil; isLoading = true
        loadTask = Task { [weak self] in
            guard let self else { return }
            defer { if self.generation == revision { self.isLoading = false } }
            let cur = URLQueryItem(name: "currency", value: currency)
            let accountItems = APIClient.arrayQuery("accounts", accounts)
            let core = [cur, URLQueryItem(name: "show_closed", value: showClosed ? "true" : "false")] + accountItems
            self.holdingsQuery = core
            let base = [cur] + accountItems
            var chart = base + [URLQueryItem(name: "period", value: period.rawValue), URLQueryItem(name: "interval", value: period.interval)] + APIClient.arrayQuery("benchmarks", benchmarks)
            if period == .custom {
                if let from = customFrom { chart.append(URLQueryItem(name: "from", value: from)) }
                if let to = customTo { chart.append(URLQueryItem(name: "to", value: to)) }
            }
            let chartItems = chart
            let chartKey = chartItems.map { "\($0.name)=\($0.value ?? "")" }.joined(separator: "&")
            if let cached = self.chartCache[chartKey] { self.history = cached; self.shownChartKey = chartKey }
            else if !force { self.history = []; self.shownChartKey = nil }
            let needsChart = visibleItems.contains("performanceGraph") && (force || self.chartCache[chartKey] == nil)
            // The finer steps of 1M, 3M and 6M can take a while the first time:
            // draw the daily graph until they arrive, and keep it if they fail.
            let needsStandIn = needsChart && period.hasFineSteps && self.shownChartKey != chartKey
            let standInItems = chartItems.map { $0.name == "interval" ? URLQueryItem(name: "interval", value: "1d") : $0 }
            let needsCore = !sameScope
            async let headline: Void = self.fetch("/summary/headline", query: base, revision: revision, enabled: needsCore) { (response: SummaryResponse) in
                if self.metrics == nil { self.metrics = response.metrics; self.calculatedAt = response.freshness?.date; self.backendRefreshing = response.freshness?.refreshing ?? false }
            }
            async let summary: Void = self.fetch("/summary", query: core, revision: revision, enabled: needsCore, critical: true) { (response: SummaryResponse) in
                self.metrics = response.metrics; self.calculatedAt = response.freshness?.date; self.backendRefreshing = response.freshness?.refreshing ?? false
            }
            async let holdings: Void = self.fetch("/holdings", query: core, revision: revision, enabled: needsCore, critical: true) { (value: [Holding]) in self.holdings = value }
            async let standIn: Void = self.fetch("/history", query: standInItems, revision: revision, enabled: needsStandIn, critical: true) { (value: [PerformancePoint]) in
                if self.shownChartKey != chartKey { self.history = value }
            }
            async let history: Void = self.fetch("/history", query: chartItems, revision: revision, enabled: needsChart, critical: !needsStandIn) { (value: [PerformancePoint]) in
                guard !(value.isEmpty && needsStandIn) else { return }
                self.history = value
                self.shownChartKey = chartKey
                if self.chartCache.count >= 10 { self.chartCache.removeAll() }
                self.chartCache[chartKey] = value
            }
            let needsHero = needsCore && visibleItems.contains("portfolioHero")
            let mtdItems = base + [URLQueryItem(name: "period", value: "mtd"), URLQueryItem(name: "interval", value: "30m")]
            self.heroMTDQuery = mtdItems
            let needsHeroMTD = needsHero && self.heroMTDRequested
            async let heroHistory: Void = self.fetch("/history", query: base + [URLQueryItem(name: "period", value: "1y"), URLQueryItem(name: "interval", value: "1d")], revision: revision, enabled: needsHero) { (value: [PerformancePoint]) in self.heroHistory = value }
            async let heroIntraday: Void = self.fetch("/history", query: base + [URLQueryItem(name: "period", value: "1d"), URLQueryItem(name: "interval", value: "5m")], revision: revision, enabled: needsHero) { (value: [PerformancePoint]) in self.heroIntraday = value }
            async let heroWTD: Void = self.fetch("/history", query: base + [URLQueryItem(name: "period", value: "5d"), URLQueryItem(name: "interval", value: "15m")], revision: revision, enabled: needsHero) { (value: [PerformancePoint]) in self.heroWTD = value }
            async let heroMTD: Void = self.fetch("/history", query: mtdItems, revision: revision, enabled: needsHeroMTD) { (value: [PerformancePoint]) in self.heroMTD = value }
            // The YTD card reads the summary's ytd_return; only Risk Analytics needs this.
            async let risk: Void = self.fetch("/risk_metrics", query: core, revision: revision, enabled: needsCore && visibleItems.contains("riskMetrics")) { (value: RiskMetrics) in self.risk = value }
            async let projection: Void = self.fetch("/projection", query: base, revision: revision, enabled: needsCore && visibleItems.contains("projection")) { (value: Projection) in self.projection = value }
            async let health: Void = self.fetch("/portfolio_health", query: core, revision: revision, enabled: needsCore && !visibleItems.isDisjoint(with: ["riskMetrics", "dashboardInsights"])) { (value: PortfolioHealth) in self.health = value }
            async let attr: Void = self.fetch("/attribution", query: core, revision: revision, enabled: needsCore && !visibleItems.isDisjoint(with: ["sectorContribution", "topContributors"])) { (value: Attribution) in self.attribution = value }
            async let dividends: Void = self.fetch("/dividend_calendar", query: base, revision: revision, enabled: needsCore && visibleItems.contains("dashboardEvents")) { (value: [DividendEvent]) in self.dividendEvents = value }
            async let earnings: Void = self.fetch("/earnings_calendar", query: accountItems, revision: revision, enabled: needsCore && visibleItems.contains("dashboardEvents")) { (value: [EarningsEvent]) in self.earningsEvents = value }
            _ = await (headline, summary, holdings, standIn, history, heroHistory, heroIntraday, heroWTD, heroMTD, risk, projection, health, attr, dividends, earnings)
            guard self.generation == revision, !Task.isCancelled else { return }
            if self.errorMessage == nil { self.loadedScope = scope }
            if self.backtestRequested && needsCore { await self.loadProjectionBacktest(currency: currency, accounts: accounts) }
            if self.backendRefreshing {
                try? await Task.sleep(nanoseconds: 2_000_000_000)
                guard self.generation == revision, !Task.isCancelled else { return }
                self.reload(currency: currency, accounts: accounts, period: period, showClosed: showClosed,
                            benchmarks: benchmarks, customFrom: customFrom, customTo: customTo,
                            visibleItems: visibleItems, force: true)
            }
        }
    }

    private func fetch<T: Decodable & Sendable>(_ path: String, query: [URLQueryItem], revision: UUID,
                                      enabled: Bool, critical: Bool = false, publish: @MainActor (T) -> Void) async {
        guard enabled, generation == revision, !Task.isCancelled else { return }
        do {
            let value: T = try await api.get(path, query: query)
            guard generation == revision, !Task.isCancelled else { return }
            publish(value)
        } catch {
            guard generation == revision, !Task.isCancelled else { return }
            widgetErrors[path] = error.localizedDescription
            if critical { errorMessage = "Could not load portfolio data. Retry to update it." }
        }
    }

    /// Fetch the hero's half-hourly month the first time MTD is opened: it needs
    /// every holding's bars, too much for each dashboard load.
    func loadHeroMTD() async {
        guard !heroMTDRequested else { return }
        heroMTDRequested = true
        // Before the first load there is no selection yet; that load fetches it.
        guard !heroMTDQuery.isEmpty else { return }
        await fetch("/history", query: heroMTDQuery, revision: generation, enabled: true) { (value: [PerformancePoint]) in
            self.heroMTD = value
        }
    }

    /// Fetch the projection backtest for the current selection, once. The walk-
    /// forward refit is expensive, so this runs only when the Backtest tab is open.
    func loadProjectionBacktest(currency: String, accounts: [String]?) async {
        backtestRequested = true
        let key = "\(currency)|\((accounts ?? []).joined(separator: ","))"
        if backtestKey == key, projectionBacktest != nil { return }
        if isLoadingBacktest { return }
        let revision = generation
        isLoadingBacktest = true
        defer { if generation == revision { isLoadingBacktest = false } }
        let query = [URLQueryItem(name: "currency", value: currency)] + APIClient.arrayQuery("accounts", accounts)
        let result: ProjectionBacktest? = try? await api.get("/projection/backtest", query: query)
        guard generation == revision, !Task.isCancelled else { return }
        // A failed request still has to resolve the card's spinner, so it lands
        // as an explicit unavailable-with-reason rather than staying nil.
        projectionBacktest = result ?? ProjectionBacktest(
            available: false, reason: "error", currency: currency, marketTimezone: nil,
            historyYears: nil, historyStart: nil, historyEnd: nil, requiredYears: nil,
            horizons: nil, replay: nil)
        backtestKey = result == nil ? nil : key
    }
}
