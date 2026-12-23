import Foundation

@MainActor
final class StockDetailViewModel: ObservableObject {
    let symbol: String

    @Published var fundamentals: Fundamentals?
    @Published var history: [StockHistoryPoint] = []
    @Published var intrinsic: IntrinsicValueResponse?
    @Published var earnings: [EarningsDate] = []
    @Published var analysis: StockAnalysis?
    /// Earlier AI reviews of this stock, for the comparison card. Nil until
    /// loaded, so a failed fetch hides the card rather than claiming "none".
    @Published var earlierReviews: [EarlierAIReview]?
    @Published var financials: FinancialsResponse?
    /// Quarterly by default: it is the reporting cadence a holder actually
    /// follows. Only the annual statements carry the SEC-filed back history.
    @Published var financialsPeriod: StatementPeriod = .quarterly
    @Published var ratios: RatiosResponse?
    /// Ratios follow the same cadence rule as the statements: quarterly first.
    @Published var ratiosPeriod: StatementPeriod = .quarterly
    @Published var trackRecord: TrackRecord?
    @Published var userPosition: Holding?
    @Published var positionData: StockPositionResponse?
    @Published var positionHistory: [StockPositionHistoryPoint] = []
    @Published var news: [MarketNewsItem] = []
    /// Set when the archive knows this symbol's stored history is unreliable.
    /// Surfaced above every tab, because a broken series affects the chart, the
    /// returns and anything derived from them — not one tab.
    @Published var dataQuality: DataQualityFlag?

    @Published var isLoading = false
    @Published var isLoadingPosition = false
    @Published var isLoadingPositionHistory = false
    @Published var isLoadingAnalysis = false
    @Published var isLoadingFinancials = false
    @Published var isLoadingRatios = false
    @Published var isLoadingNews = false
    @Published var period = "1y"
    @Published var positionPeriod = "1y"
    @Published var positionView = "value"
    @Published var positionBenchmarks: [String] = []
    @Published var errorMessage: String?

    let currency: String
    /// The global account selection (`AppState.accountsQuery`): nil for the
    /// whole book. The web's stock detail scopes the same three calls by it.
    let accounts: [String]?
    private let api: APIClient
    private var statementCache: [StatementPeriod: FinancialsResponse] = [:]
    private var ratioCache: [StatementPeriod: RatiosResponse] = [:]
    /// Whether the track record has been asked for, as opposed to found. A 404 is
    /// the normal answer for anything that does not file with the SEC, so keying
    /// the retry off `trackRecord == nil` would ask again on every tab switch and
    /// never stop for exactly the holdings that can never have one.
    private var trackRecordRequested = false

    init(symbol: String, currency: String = "USD", accounts: [String]? = nil, api: APIClient = .shared) {
        self.symbol = symbol
        self.currency = currency
        self.accounts = accounts
        self.api = api
    }

    /// Display currency plus the account filter: the scope of every call that
    /// reads the user's own position (`/holdings`, `/stock/{symbol}/position`,
    /// `/stock/{symbol}/position_history`).
    var positionScopeQuery: [URLQueryItem] {
        [URLQueryItem(name: "currency", value: currency)] + APIClient.arrayQuery("accounts", accounts)
    }

    func loadAll() async {
        isLoading = true; errorMessage = nil
        defer { isLoading = false }
        async let f: Fundamentals = api.get("/fundamentals/\(symbol)")
        async let iv: IntrinsicValueResponse = api.get("/intrinsic_value/\(symbol)")
        async let e: [EarningsDate] = api.get("/earnings_dates/\(symbol)")
        let scope = positionScopeQuery
        async let h: [Holding] = api.get("/holdings", query: scope)
        async let pos: StockPositionResponse = api.get("/stock/\(symbol)/position", query: scope)
        async let r: RatiosResponse = api.get("/ratios/\(symbol)", query: [URLQueryItem(name: "period_type", value: ratiosPeriod.rawValue)])
        async let dq: DataQualityResponse = api.get("/data_quality", query: [URLQueryItem(name: "symbols", value: symbol)])
        do { fundamentals = try await f } catch { errorMessage = APIError.screenMessage(for: error) }
        do { intrinsic = try await iv } catch { print("Intrinsic error: \(error)") }
        do { earnings = try await e } catch {}
        do { positionData = try await pos } catch { print("Position error: \(error)") }
        do {
            let rat = try await r
            ratioCache[ratiosPeriod] = rat
            ratios = rat
        } catch {
            print("loadAll ratios error: \(error)")
        }
        // A missing or failed flag means "nothing known against this symbol",
        // which is the same as a clean one from the user's point of view: never
        // block the page on it.
        dataQuality = (try? await dq)?.symbols[symbol.uppercased()]
        // Aggregate the user's position in this symbol across accounts.
        if let holdings = try? await h {
            userPosition = aggregatePosition(holdings.filter { $0.symbol == symbol })
        }
        await loadPositionHistory()
        await loadAnalysis()
    }

    func loadPositionHistory(period: String? = nil, benchmarks: [String]? = nil) async {
        let p = period ?? positionPeriod
        positionPeriod = p
        let bm = benchmarks ?? positionBenchmarks
        positionBenchmarks = bm

        isLoadingPositionHistory = true
        defer { isLoadingPositionHistory = false }

        var query = positionScopeQuery + [URLQueryItem(name: "period", value: p)]
        for b in bm {
            query.append(URLQueryItem(name: "benchmarks", value: b))
        }

        do {
            positionHistory = try await api.get("/stock/\(symbol)/position_history", query: query)
        } catch {
            positionHistory = []
        }
    }

    private func aggregatePosition(_ rows: [Holding]) -> Holding? {
        rows.first   // backend already aggregates per symbol+account; first match is representative
    }

    func loadNews() async {
        guard news.isEmpty else { return }
        isLoadingNews = true
        defer { isLoadingNews = false }
        news = (try? await api.get("/markets/news",
            query: [URLQueryItem(name: "symbols", value: symbol), URLQueryItem(name: "limit", value: "20")])) ?? []
    }

    func loadHistory() async {
        do {
            history = try await api.get(
                "/stock_history/\(symbol)",
                query: [
                    URLQueryItem(name: "period", value: period),
                    URLQueryItem(name: "interval", value: "1d"),
                ]
            )
        } catch { /* tolerate */ }
    }

    /// Financial statements + ratios are heavy, so loaded on demand. Statements
    /// are cached per period, so flipping Quarterly/Annual costs one fetch each.
    func loadFinancials(period: StatementPeriod? = nil) async {
        let wanted = period ?? financialsPeriod
        financialsPeriod = wanted

        if let cached = statementCache[wanted] {
            financials = cached
        } else {
            financials = nil
            isLoadingFinancials = true
            do {
                let fin: FinancialsResponse = try await api.get(
                    "/financials/\(symbol)",
                    query: [URLQueryItem(name: "period_type", value: wanted.rawValue)]
                )
                statementCache[wanted] = fin
                // A switch while this was in flight must not overwrite the newer one.
                if financialsPeriod == wanted { financials = fin }
            } catch {}
            isLoadingFinancials = false
        }

        await loadRatios()

        if !trackRecordRequested {
            trackRecordRequested = true
            // A 404 here is the normal answer for anything that does not file with
            // the SEC — every SET holding — so the panel simply stays hidden.
            do { trackRecord = try await api.get("/track-record/\(symbol)") } catch {}
        }
    }

    /// The ratio history, cached per period. Quarterly measures the same ratios
    /// on trailing-twelve-month flows at each quarter end, so switching is a
    /// change of sampling rate rather than of measurement.
    func loadRatios(period: StatementPeriod? = nil) async {
        let wanted = period ?? ratiosPeriod
        ratiosPeriod = wanted

        if let cached = ratioCache[wanted] {
            ratios = cached
            return
        }
        ratios = nil
        isLoadingRatios = true
        defer { isLoadingRatios = false }
        do {
            let response: RatiosResponse = try await api.get(
                "/ratios/\(symbol)",
                query: [URLQueryItem(name: "period_type", value: wanted.rawValue)]
            )
            ratioCache[wanted] = response
            // A switch while this was in flight must not overwrite the newer one.
            if ratiosPeriod == wanted { ratios = response }
        } catch {}
    }

    /// AI analysis is expensive, so it's loaded on demand.
    func loadAnalysis(force: Bool = false) async {
        isLoadingAnalysis = true; errorMessage = nil
        defer { isLoadingAnalysis = false }
        do {
            analysis = try await api.get(
                "/stock-analysis/\(symbol)",
                query: [URLQueryItem(name: "force", value: force ? "true" : "false")]
            )
            if let reviewed = ReviewedScore(symbol: symbol, review: analysis) {
                NotificationCenter.default.post(name: .aiReviewLoaded, object: reviewed)
            }
        } catch { errorMessage = APIError.screenMessage(for: error) }
        // A regenerate archives the review it replaced: re-read the list.
        if analysis?.summary != nil { await loadEarlierReviews() }
    }

    /// Non-critical: a failure leaves the comparison card hidden and says nothing.
    func loadEarlierReviews() async {
        let page: EarlierAIReviews? = try? await api.get("/stock-analysis/\(symbol)/history")
        earlierReviews = page?.reviews
    }
}
