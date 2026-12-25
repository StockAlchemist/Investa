import XCTest
@testable import Investa

final class ModelDecodingTests: XCTestCase {

    /// The data-quality flag mirrors `web_app/lib/api.ts` and the
    /// `/api/data_quality` response. The snake_case key and the severity
    /// fallback are the two things that would fail silently.
    func testDataQualityFlagDecoding() throws {
        let json = """
        {
            "symbols": {
                "BYND": {
                    "symbol": "BYND",
                    "severity": "high",
                    "findings": 3,
                    "kinds": ["unapplied", "mixed"],
                    "occurred_on": "2026-08-14",
                    "detail": "A 0.0333 split is on record, but the stored prices do not reflect it."
                }
            },
            "count": 1,
            "scanned": true
        }
        """.data(using: .utf8)!

        let decoded = try JSONDecoder().decode(DataQualityResponse.self, from: json)
        let flag = try XCTUnwrap(decoded.symbols["BYND"])

        XCTAssertEqual(flag.severity, .high)
        XCTAssertEqual(flag.findings, 3)
        XCTAssertEqual(flag.kinds, ["unapplied", "mixed"])
        XCTAssertEqual(flag.occurredOn, "2026-08-14", "occurred_on must map to occurredOn")
        XCTAssertTrue(decoded.scanned)
    }

    /// An estimated price carries its explanation; an ordinary one carries none.
    func testEstimatedPriceNote() throws {
        let json = """
        [{"Symbol": "PVD-X", "price_estimated_as_of": "2026-03-05"}, {"Symbol": "AAPL"}]
        """.data(using: .utf8)!

        let holdings = try JSONDecoder().decode([Holding].self, from: json)

        let note = try XCTUnwrap(holdings[0].estimatedPriceNote)
        XCTAssertTrue(note.hasPrefix("Estimated for \(MarketTime.formatted("2026-03-05")) "))
        XCTAssertNil(holdings[1].estimatedPriceNote)
    }

    /// A severity this build does not know about must read as the milder one,
    /// so an older client understates rather than alarms.
    func testUnknownSeverityDegradesToMedium() throws {
        let json = """
        {"symbols": {"X": {"symbol": "X", "severity": "catastrophic",
         "findings": 1, "kinds": [], "occurred_on": null, "detail": null}},
         "count": 1, "scanned": true}
        """.data(using: .utf8)!

        let decoded = try JSONDecoder().decode(DataQualityResponse.self, from: json)

        XCTAssertEqual(decoded.symbols["X"]?.severity, .medium)
        XCTAssertNil(decoded.symbols["X"]?.occurredOn)
    }

    func testAppSettingsDecodingAndComputedProperties() throws {
        let json = """
        {
            "available_currencies": ["USD", "EUR", "THB"],
            "account_groups": {
                "Retirement": ["Roth IRA", "401k"],
                "Taxable": ["Brokerage Main", "Margin"]
            },
            "account_group_order": ["Taxable", "Retirement"],
            "display_currency": "USD",
            "selected_accounts": ["Brokerage Main"],
            "benchmarks": ["S&P 500", "NASDAQ"],
            "show_closed": false,
            "manual_overrides": {
                "AAPL": 175.50,
                "NVDA": { "price": 120.0, "currency": "USD" }
            },
            "account_closure_dates": {
                "Old Account": "2024-01-01"
            },
            "account_currency_map": {
                "SET": "THB",
                "Brokerage Main": "USD"
            },
            "account_cash_mode_map": {
                "Brokerage Main": "Auto"
            },
            "gemini_api_key": "test_gemini_key",
            "fmp_api_key": "test_fmp_key",
            "sec_th_api_key": "test_sec_key",
            "bot_api_key": "test_bot_key",
            "tiingo_api_key": "test_tiingo_key"
        }
        """.data(using: .utf8)!

        let decoder = JSONDecoder()
        let settings = try decoder.decode(AppSettings.self, from: json)

        XCTAssertEqual(settings.displayCurrency, "USD")
        XCTAssertEqual(settings.availableCurrencies, ["USD", "EUR", "THB"])
        XCTAssertEqual(settings.accountGroupOrder, ["Taxable", "Retirement"])
        XCTAssertEqual(settings.accountGroups?["Retirement"], ["Roth IRA", "401k"])
        XCTAssertEqual(settings.accountGroups?["Taxable"], ["Brokerage Main", "Margin"])

        // Test allAccounts computed property respecting accountGroupOrder
        let allAccounts = settings.allAccounts
        XCTAssertEqual(allAccounts, ["Brokerage Main", "Margin", "Roth IRA", "401k"])

        // Test manualOverridePrices computed property (both number and object forms)
        let prices = settings.manualOverridePrices
        XCTAssertEqual(prices["AAPL"], 175.50)
        XCTAssertEqual(prices["NVDA"], 120.0)

        // Test closure dates & mappings
        XCTAssertEqual(settings.accountClosureDates?["Old Account"], "2024-01-01")
        XCTAssertEqual(settings.accountCurrencyMap?["SET"], "THB")
        XCTAssertEqual(settings.accountCashModeMap?["Brokerage Main"], "Auto")

        // Test API keys decoding
        XCTAssertEqual(settings.geminiApiKey, "test_gemini_key")
        XCTAssertEqual(settings.fmpApiKey, "test_fmp_key")
        XCTAssertEqual(settings.secThApiKey, "test_sec_key")
        XCTAssertEqual(settings.botApiKey, "test_bot_key")
        XCTAssertEqual(settings.tiingoApiKey, "test_tiingo_key")
    }

    func testHoldingDecoding() throws {
        let json = """
        {
            "Symbol": "AAPL",
            "Description": "Apple Inc.",
            "Quantity": 50.0,
            "Price": 180.0,
            "Market Value (USD)": 9000.0,
            "Cost Basis": 7500.0,
            "Unrealized Gain": 1500.0,
            "Total Return %": 20.0,
            "Account": "Taxable Main",
            "Local Currency": "USD",
            "Sector": "Technology"
        }
        """.data(using: .utf8)!

        let decoder = JSONDecoder()
        let holding = try decoder.decode(Holding.self, from: json)

        XCTAssertEqual(holding.symbol, "AAPL")
        XCTAssertEqual(holding.quantity, 50.0)
        XCTAssertEqual(holding.account, "Taxable Main")
        XCTAssertEqual(holding.sector, "Technology")
        XCTAssertEqual(holding.marketValue(currency: "USD"), 9000.0)
        XCTAssertEqual(holding.double("Unrealized Gain"), 1500.0)
    }

    func testTransactionDecoding() throws {
        let json = """
        {
            "Date": "2024-05-15",
            "Type": "Buy",
            "Symbol": "MSFT",
            "Quantity": 10.0,
            "Price/Share": 420.0,
            "Total Amount": -4200.0,
            "Commission": 1.50,
            "Account": "Retirement",
            "Local Currency": "USD"
        }
        """.data(using: .utf8)!

        let decoder = JSONDecoder()
        let tx = try decoder.decode(Transaction.self, from: json)

        XCTAssertEqual(tx.symbol, "MSFT")
        XCTAssertEqual(tx.type, "Buy")
        XCTAssertEqual(tx.quantity, 10.0)
        XCTAssertEqual(tx.pricePerShare, 420.0)
        XCTAssertEqual(tx.totalAmount, -4200.0)
        XCTAssertEqual(tx.commission, 1.50)
        XCTAssertEqual(tx.cashImpact, .outflow)
    }

    func testDividendDecoding() throws {
        let json = """
        {
            "Symbol": "KO",
            "Date": "2024-06-01",
            "DividendAmountLocal": 48.50,
            "DividendAmountDisplayCurrency": 48.50,
            "Account": "Taxable Main",
            "LocalCurrency": "USD"
        }
        """.data(using: .utf8)!

        let decoder = JSONDecoder()
        let div = try decoder.decode(Dividend.self, from: json)

        XCTAssertEqual(div.symbol, "KO")
        XCTAssertEqual(div.amountLocal, 48.50)
        XCTAssertEqual(div.amountDisplay, 48.50)
        XCTAssertEqual(div.account, "Taxable Main")
    }

    func testCapitalGainDecoding() throws {
        let json = """
        {
            "Symbol": "NVDA",
            "Date": "2024-01-10",
            "Type": "Sell",
            "Quantity": 20.0,
            "Total Proceeds (Display)": 10000.0,
            "Total Cost Basis (Display)": 3000.0,
            "Realized Gain (Display)": 7000.0,
            "Account": "Brokerage"
        }
        """.data(using: .utf8)!

        let decoder = JSONDecoder()
        let gain = try decoder.decode(CapitalGain.self, from: json)

        XCTAssertEqual(gain.symbol, "NVDA")
        XCTAssertEqual(gain.quantity, 20.0)
        XCTAssertEqual(gain.proceedsDisplay, 10000.0)
        XCTAssertEqual(gain.realizedGainDisplay, 7000.0)
    }

    func testAPIErrorDescriptions() {
        let unauthorized = APIError.unauthorized
        XCTAssertTrue(unauthorized.errorDescription?.contains("expired") == true)

        let http = APIError.http(status: 404, detail: "Resource not found")
        XCTAssertEqual(http.errorDescription, "Resource not found")

        let httpFallback = APIError.http(status: 500, detail: nil)
        XCTAssertEqual(httpFallback.errorDescription, "Request failed (HTTP 500).")

        let invalid = APIError.invalidURL
        XCTAssertEqual(invalid.errorDescription, "The server address is invalid.")
    }

    /// The AI review travels on every ranked row. `rank` is the blended
    /// position and `base_rank` the stored one; the shift between them is what
    /// the row marks, and an unreviewed company must decode as nil, not 0.
    func testBuffettRankRowDecodesTheAIReview() throws {
        let json = """
        {
            "total": 2,
            "ai_weight": 0.2,
            "rows": [
                {"symbol": "DECK", "model": "generic", "rank": 1, "base_rank": 3,
                 "ai_moat": 8.5, "ai_financial_strength": 9.0, "ai_predictability": 7.0,
                 "ai_growth": 8.0, "ai_rating": 8.125, "ai_score": 94.0},
                {"symbol": "WTM", "model": "insurer", "rank": 5, "base_rank": 5,
                 "ai_rating": null, "ai_score": null}
            ]
        }
        """.data(using: .utf8)!

        let page = try JSONDecoder().decode(BuffettRankPage.self, from: json)
        let reviewed = page.rows[0]
        let unreviewed = page.rows[1]

        XCTAssertEqual(reviewed.baseRank, 3)
        XCTAssertEqual(reviewed.rankShift, 2, "rose from 3 to 1")
        XCTAssertEqual(reviewed.aiMoat, 8.5)
        XCTAssertEqual(reviewed.aiScore, 94.0)
        XCTAssertNil(unreviewed.aiScore)
        XCTAssertNil(unreviewed.rankShift, "an unmoved company carries no marker")
    }

    func testStockAnalysisDecodesWhichModelWroteIt() throws {
        let json = """
        {"summary": "A durable franchise.", "scorecard": {"moat": 9},
         "model": "gemini-4-neon", "model_label": "Gemini 4 Neon",
         "search_grounded": true, "generated_at": "2026-12-02T09:15:00-05:00"}
        """.data(using: .utf8)!
        let a = try JSONDecoder().decode(StockAnalysis.self, from: json)
        XCTAssertEqual(a.model, "gemini-4-neon")
        XCTAssertEqual(a.modelLabel, "Gemini 4 Neon")
        XCTAssertEqual(a.searchGrounded, true)
        XCTAssertEqual(MarketTime.formatted(a.generatedAt ?? ""), "02 Dec 2026")

        let old = try JSONDecoder().decode(StockAnalysis.self, from: """
        {"summary": "Written before models were recorded.", "model": null, "model_label": null}
        """.data(using: .utf8)!)
        XCTAssertNil(old.modelLabel, "an unrecorded review carries no label to guess from")
        XCTAssertNil(old.searchGrounded)
    }

    func testEarlierAIReviewsDecodeAsReviewsWithTheirModel() throws {
        let json = """
        {"symbol": "MSFT", "reviews": [
            {"id": 7, "archived_at": "2026-12-02T09:15:00-05:00",
             "summary": "A rare compounding machine.", "sentiment": 62,
             "scorecard": {"moat": 9.5, "financial_strength": 9, "predictability": 9, "growth": 8.5},
             "analysis": {"moat": "Insurmountable."},
             "model": "gemini-3.1-flash-lite-preview", "model_label": "Gemini 3.1 Flash-Lite Preview",
             "search_grounded": false, "generated_at": "2026-05-18T19:11:33"}
        ]}
        """.data(using: .utf8)!
        let page = try JSONDecoder().decode(EarlierAIReviews.self, from: json)
        XCTAssertEqual(page.reviews.count, 1)
        let r = page.reviews[0]
        XCTAssertEqual(r.id, 7)
        XCTAssertEqual(r.review.scorecard?.moat, 9.5)
        XCTAssertEqual(r.review.analysis?.moat, "Insurmountable.")
        XCTAssertEqual(r.review.searchGrounded, false)
        XCTAssertEqual(AIReviewComparisonCard.optionLabel(r.review), "18 May 2026 · Gemini 3.1 Flash-Lite Preview")
    }

    func testScoreChangeReadsLikeTheScores() {
        XCTAssertEqual(ScoreComparisonGrid.change(9.0, 9.5, digits: 1).text, "−0.5")
        XCTAssertEqual(ScoreComparisonGrid.change(8.0, 9.0, digits: 1).text, "−1", "no trailing .0, as the scores print")
        XCTAssertEqual(ScoreComparisonGrid.change(9.0, 8.5, digits: 1).text, "+0.5")
        XCTAssertEqual(ScoreComparisonGrid.change(58, 62, digits: 0).text, "−4")
        XCTAssertEqual(ScoreComparisonGrid.change(7, 7, digits: 1).text, "0")
        XCTAssertEqual(ScoreComparisonGrid.change(nil, 7, digits: 1).text, "—")
        // A 9.5 tile must not round to 10.
        XCTAssertEqual(Fmt.number(9.5, fractionDigits: 1), "9.5")
        XCTAssertEqual(Fmt.number(9.0, fractionDigits: 1), "9")
    }

    func testAIReviewWeightOnlyHonoursPresets() {
        XCTAssertEqual(AIReviewWeight.normalised(0.3), 0.3)
        XCTAssertEqual(AIReviewWeight.normalised(0.37), AIReviewWeight.defaultValue)
        XCTAssertEqual(AIReviewWeight.label(0), "Off")
        XCTAssertEqual(AIReviewWeight.label(0.2), "20%")
        XCTAssertEqual(AIReviewWeight.queryItem(0.5).value, "0.5")
        // The full range is offered: the review alone can decide the order.
        XCTAssertEqual(AIReviewWeight.presets.last, 1.0)
        XCTAssertEqual(AIReviewWeight.label(1), "100%")
        XCTAssertEqual(AIReviewWeight.queryItem(1).value, "1.0")
    }

    /// Favorites is marked by the server, never inferred from the name, and an
    /// older server that omits the flag must decode as "not favorites".
    func testWatchlistMetaAndMembershipDecoding() throws {
        let lists = """
        [{"id": 7, "name": "Favorites", "created_at": "2026-09-25", "is_favorites": true},
         {"id": 1, "name": "My Watchlist", "created_at": "2026-01-01"}]
        """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode([WatchlistMeta].self, from: lists)
        XCTAssertEqual(decoded[0].isFavorites, true)
        XCTAssertNil(decoded[1].isFavorites)

        let membership = """
        {"symbol": "AAPL", "watchlist_ids": [1, 7]}
        """.data(using: .utf8)!
        let parsed = try JSONDecoder().decode(WatchlistMembership.self, from: membership)
        XCTAssertEqual(parsed.watchlistIDs, [1, 7])
    }

    /// A Thai feeder fund is valued through its ETF; an ordinary stock's answer
    /// has no such block and must still decode.
    func testFundProxyValuationDecoding() throws {
        let fund = """
        {"current_price": 12.0, "average_intrinsic_value": 11.8, "models": {}, "valuation_status": "index_model",
         "fund_proxy": {"fund_code": "TLUSNDQRMF", "fund_name": "Talis US Nasdaq-100 RMF", "etf_symbol": "QQQM",
          "etf_name": "Invesco NASDAQ 100 ETF", "etf_currency": "USD", "index_name": "Nasdaq-100", "etf_price": null,
          "etf_value": 245.7, "etf_upside_pct": null, "forward_pe": null, "implied_return": null,
          "hedging": "unhedged", "hedging_note": "Not hedged.", "nav_date": "2026-12-18",
          "assumptions_as_of": "2026-12-23", "assumptions_stale": false, "assumptions_source": "Consensus.",
          "scenarios": [{"name": "base", "next_year_eps": 13.3, "growth": 0.1, "terminal_growth": 0.045,
                         "required_return": 0.095, "etf_value": 245.7}]}}
        """.data(using: .utf8)!
        let iv = try JSONDecoder().decode(IntrinsicValueResponse.self, from: fund)
        XCTAssertEqual(iv.status, .indexModel)
        XCTAssertFalse(iv.isRefusal)
        XCTAssertEqual(iv.fundProxy?.etfSymbol, "QQQM")
        XCTAssertNil(iv.fundProxy?.etfPrice)
        XCTAssertEqual(iv.fundProxy?.scenarios.first?.requiredReturn, 0.095)

        let stock = #"{"current_price": 1.0, "valuation_status": "ok"}"#.data(using: .utf8)!
        XCTAssertNil(try JSONDecoder().decode(IntrinsicValueResponse.self, from: stock).fundProxy)
    }

    // MARK: Transactions

    /// The edit form has no Tags field, so what it sends back is what it was
    /// given: a row's tags must survive decode -> edit -> encode, and a row
    /// without any must send no `Tags` key (the backend then leaves the column).
    func testTransactionCarriesItsTagsThroughAnEdit() throws {
        let json = """
        {"id": 7, "Date": "2026-01-02", "Type": "Buy", "Symbol": "AAPL", "Quantity": 3,
         "Price/Share": 100.0, "Total Amount": 300.0, "Commission": 0.0, "Account": "IBKR",
         "Local Currency": "USD", "Note": null, "Tags": "core,growth"}
        """.data(using: .utf8)!
        let fetched = try JSONDecoder().decode(Transaction.self, from: json)
        XCTAssertEqual(fetched.tags, "core,growth")

        // What `TransactionEditView.submit` builds.
        let edited = Transaction(
            id: fetched.id, date: fetched.date, account: fetched.account, symbol: fetched.symbol,
            type: fetched.type, quantity: fetched.quantity, pricePerShare: fetched.pricePerShare,
            commission: fetched.commission, totalAmount: fetched.totalAmount,
            localCurrency: fetched.localCurrency, note: "edited", tags: fetched.tags
        )
        let sent = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(edited)) as? [String: Any])
        XCTAssertEqual(sent["Tags"] as? String, "core,growth")
        XCTAssertEqual(sent["Note"] as? String, "edited")

        let untagged = Transaction(
            date: "2026-01-02", account: "IBKR", symbol: "AAPL", type: "Buy", quantity: 1,
            pricePerShare: 1, commission: 0, totalAmount: 1, localCurrency: "USD"
        )
        let bare = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(untagged)) as? [String: Any])
        XCTAssertNil(bare["Tags"], "an absent tag must not be sent as null, which would clear the column")
    }

    // MARK: Stock detail scope

    /// The stock detail reads the user's position through the global account
    /// selection, as the web's does; with nothing selected it sends no filter.
    @MainActor
    func testStockDetailScopesItsPositionCallsByAccount() {
        let scoped = StockDetailViewModel(symbol: "AAPL", currency: "THB", accounts: ["IBKR", "SET"])
        XCTAssertEqual(scoped.positionScopeQuery, [
            URLQueryItem(name: "currency", value: "THB"),
            URLQueryItem(name: "accounts", value: "IBKR"),
            URLQueryItem(name: "accounts", value: "SET"),
        ])
        let whole = StockDetailViewModel(symbol: "AAPL", currency: "USD")
        XCTAssertEqual(whole.positionScopeQuery, [URLQueryItem(name: "currency", value: "USD")])
    }
}

/// Figures and labels the native app must write the way the web app does.
final class ClientParityTests: XCTestCase {

    /// A fund holding is counted in fractional units; two places rounds them away.
    func testShareCountsKeepFourPlacesAndDropTrailingZeros() {
        XCTAssertEqual(Fmt.shares(350), "350")
        XCTAssertEqual(Fmt.shares(0.5), "0.5")
        XCTAssertTrue(Fmt.shares(1234.5678).hasSuffix("5678"), Fmt.shares(1234.5678))
    }

    /// A compact figure keeps its currency symbol at every size.
    func testCompactCurrencyCarriesItsSymbol() {
        XCTAssertEqual(Fmt.compact(12_340, code: "THB"), "฿12.34K")
        XCTAssertEqual(Fmt.compact(-2_500_000, code: "USD"), "-$2.5M")
        XCTAssertEqual(Fmt.compact(950, code: "USD"), "$950")
    }

    /// A change travels with its sign; a level (yield, weight) carries none.
    func testHoldingPercentIsSignedOnlyForAChange() {
        XCTAssertEqual(HoldingsTableView.pctString(2.25, signed: true), "+2.25%")
        XCTAssertEqual(HoldingsTableView.pctString(-1.5, signed: true), "-1.50%")
        XCTAssertEqual(HoldingsTableView.pctString(3.1), "3.10%")
        XCTAssertEqual(HoldingsTableView.pctString(-1.5), "-1.50%")
        XCTAssertEqual(HoldingsTableView.pctString(nil, signed: true), "—")
    }

    /// Up to a year the axis drops the year, never the day; past that a tick is
    /// a month of a year. `yyyy` alone printed one label five times on a 3M chart.
    func testPerformanceAxisNamesTheDayOrTheMonthNeverOnlyTheYear() throws {
        let aug = try XCTUnwrap(MarketTime.calendarDay("2026-08-05"))
        for period in [Period.oneMonth, .threeMonths, .sixMonths, .ytd, .oneYear] {
            XCTAssertEqual(PerformanceChartView.xAxisLabel(for: aug, period: period), "05 Aug", period.rawValue)
        }
        for period in [Period.threeYears, .fiveYears, .tenYears, .all, .custom] {
            XCTAssertEqual(PerformanceChartView.xAxisLabel(for: aug, period: period), "Aug 2026", period.rawValue)
        }
    }

    func testPerformanceViewPickerReadsAsTheWebs() {
        XCTAssertEqual(PerformanceView.allCases.map(\.rawValue), ["Return %", "Value", "Drawdown"])
    }

    /// The exempt threshold is stored in the account's currency and the balance
    /// is shown in the display currency: a ฿3,500 threshold is $100 at 35 THB/USD.
    func testCashYieldConvertsTheThresholdBeforeSubtractingIt() {
        let interest = CashYieldSettingsView.estimatedInterest(
            balance: 1_000, threshold: 3_500, fxRate: 1.0 / 35.0, ratePct: 2)
        XCTAssertEqual(interest, 18, accuracy: 1e-9)
        // Same currency on both sides: no rate, nothing to convert.
        XCTAssertEqual(CashYieldSettingsView.estimatedInterest(
            balance: 1_000, threshold: 400, fxRate: nil, ratePct: 5), 30, accuracy: 1e-9)
        XCTAssertEqual(CashYieldSettingsView.estimatedInterest(
            balance: 100, threshold: 400, fxRate: 1, ratePct: 5), 0)
    }

    /// A screen prints only what nothing else reports: the client already
    /// raises a toast for a dead connection and a 5xx, and a 401 ends the session.
    func testAScreenPrintsOnlyTheFailuresTheClientDidNotAnnounce() {
        XCTAssertEqual(APIError.screenMessage(for: APIError.http(status: 404, detail: "Symbol not found")), "Symbol not found")
        XCTAssertEqual(APIError.screenMessage(for: APIError.http(status: 422, detail: nil)), "Request failed (HTTP 422).")
        XCTAssertNotNil(APIError.screenMessage(for: APIError.decoding(underlying: URLError(.cannotParseResponse))))
        XCTAssertNil(APIError.screenMessage(for: APIError.http(status: 503, detail: "down")))
        XCTAssertNil(APIError.screenMessage(for: APIError.transport(underlying: URLError(.timedOut))))
        XCTAssertNil(APIError.screenMessage(for: APIError.unauthorized))
        XCTAssertNil(APIError.screenMessage(for: CancellationError()))
    }
}
