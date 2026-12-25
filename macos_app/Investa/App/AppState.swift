import Foundation
import Combine

/// History period options matching the backend's accepted `period` values
/// (mirrors the web `PeriodSelector`).
enum Period: String, CaseIterable, Identifiable, Sendable {
    case oneDay = "1d"
    case fiveDays = "5d"
    case oneMonth = "1m"
    case threeMonths = "3m"
    case sixMonths = "6m"
    case ytd = "ytd"
    case oneYear = "1y"
    case threeYears = "3y"
    case fiveYears = "5y"
    case tenYears = "10y"
    case all = "all"
    case custom = "custom"

    var id: String { rawValue }
    var label: String {
        switch self {
        case .oneDay: return "1D"
        case .fiveDays: return "5D"
        case .oneMonth: return "1M"
        case .threeMonths: return "3M"
        case .sixMonths: return "6M"
        case .ytd: return "YTD"
        case .oneYear: return "1Y"
        case .threeYears: return "3Y"
        case .fiveYears: return "5Y"
        case .tenYears: return "10Y"
        case .all: return "All"
        case .custom: return "Custom"
        }
    }

    /// Sampling interval for the history fetch (mirrors the web `graphInterval`).
    var interval: String {
        switch self {
        case .oneDay: return "2m"
        case .fiveDays: return "15m"
        // Yahoo keeps half-hour bars for 60 days and hourly ones for two years.
        case .oneMonth: return "30m"
        case .threeMonths, .sixMonths: return "1h"
        default: return "1d"
        }
    }

    /// Whether the graph steps through the day over weeks or months. Those bars
    /// are slow to gather the first time, so the daily graph stands in for them.
    var hasFineSteps: Bool {
        self == .oneMonth || self == .threeMonths || self == .sixMonths
    }
}

/// Shared selection state driving every dashboard panel: display currency,
/// selected accounts, history period, and whether to include closed accounts.
/// Mirrors the web app's ControlBar/CurrencySelector/AccountSelector state.
@MainActor
final class AppState: ObservableObject {
    @Published var displayCurrency: String = "USD"
    @Published var availableCurrencies: [String] = ["USD"]
    @Published var allAccounts: [String] = []
    @Published var accountGroups: [String: [String]] = [:]
    @Published var accountGroupOrder: [String] = []
    /// Empty set means "all accounts" (no `accounts` query param sent).
    @Published var selectedAccounts: Set<String> = []
    @Published var period: Period = .oneYear
    /// Custom date range for the performance graph (used when `period == .custom`).
    /// Both default from today on the market's clock: they are sent as
    /// `from`/`to`, and the device's date can be a day ahead of New York.
    @Published var customFrom: Date = MarketTime.localCalendar.date(byAdding: .year, value: -1, to: MarketTime.todayForPicker()) ?? MarketTime.todayForPicker()
    @Published var customTo: Date = MarketTime.todayForPicker()
    @Published var showClosed: Bool = false
    @Published var benchmarks: [String] = []
    /// Target allocation per bucket (quoteType/sector/country/symbol) → name → %.
    /// Drives the Dashboard "Actionable Insights" drift detection.
    @Published var targetAllocation: [String: [String: Double]] = [:]
    @Published private(set) var didLoadSettings = false
    /// Per-tab Layout configurator state: web tab id → set of visible section ids.
    @Published var tabVisible: [String: Set<String>] = [:]
    /// Accounts marked closed (for the account-selector indicator).
    @Published var closedAccounts: Set<String> = []
    /// account → ISO currency code (e.g. "IBKR USD" → "USD").
    @Published var accountCurrencyMap: [String: String] = [:]
    /// account → cash mode: "Auto" or "Manual".
    @Published var accountCashModeMap: [String: String] = [:]
    
    /// Current exchange rate of displayCurrency to USD (if not USD).
    @Published var currentFXRateToUSD: Double? = nil

    /// Global market indices for the app title bar strip.
    @Published var indices: [IndexQuote] = []
    /// Whether the US regular session (09:30-16:00 ET) is open (nil until first fetch).
    @Published var marketIsOpen: Bool? = nil
    /// The current trading session, including pre-market and after hours
    /// (nil until first fetch). Quotes move whenever this is not `.closed`.
    @Published var marketSession: MarketSession? = nil
    /// Recent trading days' session windows from `/market_status`: the
    /// intraday charts' axis and pre-market / after-hours bands.
    @Published var sessionWindows: [SessionWindow] = []
    /// When the global market data (indices / market status) was last fetched.
    @Published var lastUpdated: Date? = nil
    /// Total portfolio value + day change shown beside the section title in the
    /// header (the twin of the web PageHeader's mini KPI). Filtered by the
    /// current display currency and account selection, like the web's
    /// `headlineQuery`; nil until the first fetch lands.
    @Published private(set) var headlineMarketValue: Double? = nil
    @Published private(set) var headlineDayChangePct: Double? = nil
    @Published var isRefreshing: Bool = false
    /// In-window stock detail navigation state.
    @Published var selectedStock: String? = nil
    @Published var stockHistory: [String] = []

    func openStock(_ symbol: String) {
        let sym = symbol.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        guard !sym.isEmpty else { return }
        if let current = selectedStock, current != sym {
            stockHistory.append(current)
        }
        selectedStock = sym
    }

    func closeStock() {
        if !stockHistory.isEmpty {
            selectedStock = stockHistory.removeLast()
        } else {
            selectedStock = nil
        }
    }

    func clearStock() {
        selectedStock = nil
        stockHistory.removeAll()
    }

    private let api: APIClient

    private let visibleDefaultsKey = "investa.tabVisible"
    /// Background poll that keeps prices fresh while the market is open.
    private var autoRefreshTask: Task<Void, Never>?
    private let autoRefreshInterval: UInt64 = 60_000_000_000  // 60s
    /// The in-flight `loadSettings` call, so concurrent callers join it.
    private var settingsTask: Task<Void, Never>?
    private var refreshCancellable: AnyCancellable?
    private var headlineCancellable: AnyCancellable?

    init(api: APIClient = .shared) {
        self.api = api
        loadVisiblePersisted()
        // Re-sync account/group lists whenever a refresh is requested, so
        // accounts added, renamed, or closed on the backend appear without
        // relaunching the app. Tab data reloads are handled by each view.
        refreshCancellable = NotificationCenter.default
            .publisher(for: .refreshRequested)
            .sink { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self, self.didLoadSettings else { return }
                    await self.loadSettings(initial: false)
                }
            }
        // The header KPI is scoped to the currency and account pickers, so it
        // has to re-fetch when either moves. Debounced because @Published fires
        // on `willSet` — after the delay the properties hold their new values,
        // and a burst of account toggles collapses into one request.
        headlineCancellable = Publishers.CombineLatest($displayCurrency, $selectedAccounts)
            .dropFirst()
            .debounce(for: .milliseconds(300), scheduler: DispatchQueue.main)
            .sink { [weak self] _, _ in
                Task { @MainActor [weak self] in
                    guard let self, self.didLoadSettings else { return }
                    await self.fetchHeadline()
                }
            }
    }

    // MARK: - Layout configurator (per-tab visible sections)

    func isVisible(_ section: AppSection, _ id: String) -> Bool {
        let set = tabVisible[section.rawValue] ?? TabLayout.defaultVisible(for: section)
        return set.contains(id)
    }

    func toggle(_ section: AppSection, _ id: String) {
        var set = tabVisible[section.rawValue] ?? TabLayout.defaultVisible(for: section)
        if set.contains(id) {
            if set.count > 1 { set.remove(id) }   // keep at least one, like the web
        } else {
            set.insert(id)
        }
        tabVisible[section.rawValue] = set
        persistVisible(syncPerformanceToBackend: section == .performance)
    }

    func resetLayout(_ section: AppSection) {
        tabVisible[section.rawValue] = TabLayout.defaultVisible(for: section)
        persistVisible(syncPerformanceToBackend: section == .performance)
    }

    /// Visible ids for a tab, in the registry's canonical order.
    func visibleOrdered(_ section: AppSection) -> [String] {
        let set = tabVisible[section.rawValue] ?? TabLayout.defaultVisible(for: section)
        return TabLayout.items(for: section).map(\.id).filter { set.contains($0) }
    }

    private func persistVisible(syncPerformanceToBackend: Bool = false) {
        let encodable = tabVisible.mapValues { Array($0) }
        if let data = try? JSONEncoder().encode(encodable) {
            UserDefaults.standard.set(data, forKey: visibleDefaultsKey)
        }
        if syncPerformanceToBackend {
            let ordered = visibleOrdered(.performance)
            struct Body: Encodable { let visible_items: [String] }
            Task { let _: StatusResponse? = try? await api.send(method: "POST", path: "/settings/update", body: Body(visible_items: ordered)) }
        }
    }
    private func loadVisiblePersisted() {
        guard let data = UserDefaults.standard.data(forKey: visibleDefaultsKey),
              let decoded = try? JSONDecoder().decode([String: [String]].self, from: data) else { return }
        tabVisible = decoded.mapValues { Set($0) }
        if let saved = tabVisible[AppSection.performance.rawValue] {
            tabVisible[AppSection.performance.rawValue] = TabLayout.originalVisible(saved)
        }
    }

    /// The `accounts` query value: nil when nothing (or everything) is selected.
    var accountsQuery: [String]? {
        selectedAccounts.isEmpty ? nil : Array(selectedAccounts)
    }

    private static let ymd: DateFormatter = MarketTime.isoFormatter()
    var customFromYMD: String { Self.ymd.string(from: customFrom) }
    var customToYMD: String { Self.ymd.string(from: customTo) }

    /// Update the benchmark selection and persist it to the backend settings.
    func setBenchmarks(_ list: [String]) {
        guard list != benchmarks else { return }
        benchmarks = list
        struct Body: Encodable { let benchmarks: [String] }
        Task { let _: StatusResponse? = try? await api.send(method: "POST", path: "/settings/update", body: Body(benchmarks: list)) }
    }

    /// Load currency options, account list, and saved defaults from the backend.
    /// `initial: false` re-syncs the account/group lists (e.g. after accounts are
    /// added, renamed, or closed on the backend) without clobbering in-session
    /// UI state: display currency, show-closed, benchmarks, and the current
    /// account selection are only applied on the first load.
    ///
    /// Concurrent callers are coalesced: the shell's `.task` and the Dashboard's
    /// both fire on the first render and both see `didLoadSettings == false`
    /// (it only flips once the whole sequence has returned), so without this the
    /// app opens by fetching `/settings`, `/summary/headline`, `/indices` and
    /// `/market_status` twice over.
    func loadSettings(initial: Bool = true) async {
        if let running = settingsTask {
            await running.value
            return
        }
        // Safe on @MainActor: no suspension point between the read above and
        // the assignment below, so a second caller cannot slip in between.
        let task = Task { @MainActor [weak self] in
            guard let self else { return }
            await self.performLoadSettings(initial: initial)
        }
        settingsTask = task
        await task.value
        settingsTask = nil
    }

    private func performLoadSettings(initial: Bool) async {
        do {
            let settings: AppSettings = try await api.get("/settings")
            availableCurrencies = settings.availableCurrencies?.isEmpty == false
                ? settings.availableCurrencies! : ["USD"]
            accountGroups = settings.accountGroups ?? [:]
            accountGroupOrder = settings.accountGroupOrder ?? Array(accountGroups.keys).sorted()
            if initial {
                if tabVisible[AppSection.performance.rawValue] == nil, let items = settings.visibleItems, !items.isEmpty {
                    tabVisible[AppSection.performance.rawValue] = TabLayout.originalVisible(Set(items))
                    persistVisible()
                }
                if let cur = settings.displayCurrency, availableCurrencies.contains(cur) {
                    displayCurrency = cur
                } else if !availableCurrencies.contains(displayCurrency) {
                    displayCurrency = availableCurrencies.first ?? "USD"
                }
                showClosed = settings.showClosed ?? false
                benchmarks = settings.benchmarks ?? []
            }
            targetAllocation = settings.targetAllocation ?? [:]
            // Accounts with a closure date on/before today are "closed".
            // On the market's clock, as the backend decides it (`get_est_today`).
            let today = MarketTime.todayISO()
            closedAccounts = Set((settings.accountClosureDates ?? [:]).compactMap { acc, date in
                String(date.prefix(10)) <= today ? acc : nil
            })
            // Full account list comes from the summary's _available_accounts (all
            // transaction accounts, incl. closed) — union with closed + grouped.
            var accounts = Set<String>()
            // Unfiltered so every transaction account shows up in the selector;
            // its metrics double as the header KPI when nothing is filtered out.
            let allAccountsHeadline: SummaryResponse? = try? await api.get(
                "/summary/headline", query: [URLQueryItem(name: "currency", value: displayCurrency)])
            if let list = allAccountsHeadline?.metrics?.raw["_available_accounts"]?
                .arrayValue?.compactMap({ $0.stringValue }) {
                accounts.formUnion(list)
            }
            accounts.formUnion(settings.allAccounts)
            accounts.formUnion(closedAccounts)
            accounts.formUnion(accountGroups.values.flatMap { $0 })
            allAccounts = accounts.sorted()
            accountCurrencyMap = settings.accountCurrencyMap ?? [:]
            accountCashModeMap = settings.accountCashModeMap ?? [:]
            if initial {
                if let saved = settings.selectedAccounts, !saved.isEmpty {
                    selectedAccounts = Set(saved.filter { allAccounts.contains($0) })
                }
            } else {
                // Drop selections that no longer exist (renamed/split accounts).
                selectedAccounts = selectedAccounts.filter { allAccounts.contains($0) }
            }
            if selectedAccounts.isEmpty, let metrics = allAccountsHeadline?.metrics {
                applyHeadline(metrics)   // same request the selector list came from
                lastUpdated = allAccountsHeadline?.freshness?.date
            } else {
                await fetchHeadline()
            }
            await fetchFXRate()
            await fetchIndices()
            didLoadSettings = true
        } catch {
            // Non-fatal: fall back to defaults so the dashboard still loads.
            didLoadSettings = true
            await fetchIndices()
        }
    }

    /// Fetch the header KPI (portfolio value + day change) for the current
    /// currency and account selection. Cheap enough to re-run on every refresh
    /// — it's the same `/summary/headline` the web header polls.
    func fetchHeadline() async {
        let currency = displayCurrency
        let accounts = selectedAccounts.sorted()
        let query = [URLQueryItem(name: "currency", value: currency)]
            + APIClient.arrayQuery("accounts", accounts)
        guard let res: SummaryResponse = try? await api.get("/summary/headline", query: query) else { return }
        // Drop a response the user has already navigated away from.
        guard displayCurrency == currency, selectedAccounts.sorted() == accounts else { return }
        applyHeadline(res.metrics)
        lastUpdated = res.freshness?.date
    }

    private func applyHeadline(_ metrics: Metrics?) {
        headlineMarketValue = metrics?.marketValue
        headlineDayChangePct = metrics?.dayChangePercent
    }

    /// Fetch the exchange rate for the current display currency vs USD.
    func fetchFXRate() async {
        guard displayCurrency != "USD" else {
            currentFXRateToUSD = nil
            return
        }
        struct FXRateResponse: Codable { let rate: Double? }
        let currentCur = displayCurrency
        do {
            let res: FXRateResponse = try await api.get("/fx_rate/\(currentCur)")
            if self.displayCurrency == currentCur {
                self.currentFXRateToUSD = res.rate
            }
        } catch {
            print("Failed to fetch FX rate: \(error)")
        }
    }

    /// Fetch shared market indices for the title bar and Today comparisons.
    func fetchIndices() async {
        do {
            if let map: [String: IndexQuote] = try await api.get("/indices") {
                let preferredOrder = ["S&P 500", "Dow Jones", "NASDAQ", "Russell 2000", "VIX"]
                indices = Array(map.values).sorted { (a: IndexQuote, b: IndexQuote) -> Bool in
                    let iA = preferredOrder.firstIndex(of: a.name ?? "") ?? 99
                    let iB = preferredOrder.firstIndex(of: b.name ?? "") ?? 99
                    if iA != iB { return iA < iB }
                    return (a.name ?? "") < (b.name ?? "")
                }
            }
        } catch {
            print("Failed to fetch indices: \(error)")
        }
        if let status: MarketStatusResponse = try? await api.get("/market_status") {
            marketIsOpen = status.isOpen
            marketSession = status.session
            if !status.windows.isEmpty { sessionWindows = status.windows }
        }
    }

    // MARK: - Auto-refresh while the market is trading

    /// Enable/disable the background poll (call with `true` when the app is
    /// foregrounded, `false` when backgrounded). While running it refreshes
    /// market data + the active tab every 60s, but only while a session is trading
    /// (pre-market, regular or after hours: 04:00-20:00 ET).
    func setAutoRefresh(_ enabled: Bool) {
        autoRefreshTask?.cancel()
        guard enabled else { autoRefreshTask = nil; return }
        autoRefreshTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: self?.autoRefreshInterval ?? 60_000_000_000)
                guard let self, !Task.isCancelled else { return }
                if self.marketSession?.isTrading == true {
                    // `loadSettings` (run by this notification's own handler)
                    // ends in `fetchIndices()`, so fetching here as well would
                    // hit /indices and /market_status twice per tick.
                    NotificationCenter.default.post(name: .refreshRequested, object: nil)
                }
            }
        }
    }
}
