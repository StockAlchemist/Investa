import Foundation

/// Subset of `GET /api/settings` the MVP needs: currency options, account
/// groupings, and the user's saved defaults. Unused fields are ignored.
struct AppSettings: Codable, Sendable {
    let availableCurrencies: [String]?
    let accountGroups: [String: [String]]?
    let accountGroupOrder: [String]?
    let displayCurrency: String?
    let selectedAccounts: [String]?
    let benchmarks: [String]?
    var visibleItems: [String]? = nil
    let showClosed: Bool?
    let manualOverrides: [String: JSONValue]?
    let accountInterestRates: [String: Double]?
    /// bucket (quoteType/sector/country/symbol) → name → target %.
    let targetAllocation: [String: [String: Double]]?
    let valuationOverrides: [String: [String: Double]]?
    let accountClosureDates: [String: String]?
    let userSymbolMap: [String: String]?
    let userExcludedSymbols: [String]?
    let accountCurrencyMap: [String: String]?
    let accountCashModeMap: [String: String]?
    let interestFreeThresholds: [String: Double]?
    let ibkrToken: String?
    let ibkrQueryId: String?
    let geminiApiKey: String?
    let fmpApiKey: String?
    let secThApiKey: String?
    let botApiKey: String?
    let tiingoApiKey: String?
    /// Optional; unset, Claude reviews use the server's `ant auth login`.
    let anthropicApiKey: String?
    /// Which provider writes AI stock reviews: "gemini" (default) or "anthropic".
    let aiReviewProvider: String?

    enum CodingKeys: String, CodingKey {
        case availableCurrencies = "available_currencies"
        case accountGroups = "account_groups"
        case accountGroupOrder = "account_group_order"
        case displayCurrency = "display_currency"
        case selectedAccounts = "selected_accounts"
        case benchmarks
        case visibleItems = "visible_items"
        case showClosed = "show_closed"
        case manualOverrides = "manual_overrides"
        case accountInterestRates = "account_interest_rates"
        case targetAllocation = "target_allocation"
        case valuationOverrides = "valuation_overrides"
        case accountClosureDates = "account_closure_dates"
        case userSymbolMap = "user_symbol_map"
        case userExcludedSymbols = "user_excluded_symbols"
        case accountCurrencyMap = "account_currency_map"
        case accountCashModeMap = "account_cash_mode_map"
        case interestFreeThresholds = "interest_free_thresholds"
        case ibkrToken = "ibkr_token"
        case ibkrQueryId = "ibkr_query_id"
        case geminiApiKey = "gemini_api_key"
        case fmpApiKey = "fmp_api_key"
        case secThApiKey = "sec_th_api_key"
        case botApiKey = "bot_api_key"
        case tiingoApiKey = "tiingo_api_key"
        case anthropicApiKey = "anthropic_api_key"
        case aiReviewProvider = "ai_review_provider"
    }

    /// Manual price overrides flattened to symbol → price (handles both the bare
    /// number and the `{ price, ... }` object form the backend may return).
    var manualOverridePrices: [String: Double] {
        var out: [String: Double] = [:]
        for (symbol, value) in manualOverrides ?? [:] {
            if let p = value.doubleValue, p > 0 { out[symbol] = p }
            else if let p = value["price"]?.doubleValue, p > 0 { out[symbol] = p }
        }
        return out
    }

    /// Flattened, de-duplicated list of every account across all groups,
    /// ordered by `accountGroupOrder` when available.
    var allAccounts: [String] {
        guard let groups = accountGroups else { return [] }
        let orderedKeys = accountGroupOrder ?? Array(groups.keys).sorted()
        var seen = Set<String>()
        var result: [String] = []
        for key in orderedKeys {
            for account in groups[key] ?? [] where !seen.contains(account) {
                seen.insert(account)
                result.append(account)
            }
        }
        // Include any groups not named in the order array.
        for (key, accounts) in groups where !orderedKeys.contains(key) {
            for account in accounts where !seen.contains(account) {
                seen.insert(account)
                result.append(account)
            }
        }
        return result
    }
}
