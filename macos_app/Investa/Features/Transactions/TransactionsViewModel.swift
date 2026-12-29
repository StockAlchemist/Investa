import Foundation

@MainActor
final class TransactionsViewModel: ObservableObject {
    @Published var transactions: [Transaction] = [] {
        didSet { dripBuyKeysCache = nil }
    }
    @Published var pendingIbkr: [Transaction] = []
    @Published var pendingAccountSelections: [Int: String] = [:]
    @Published var isProcessingPending = false
    /// True while a `/sync/ibkr` round-trip is in flight, so the toolbar button
    /// can spin and refuse a second tap (the web toolbar does the same).
    @Published var isSyncingIbkr = false
    @Published var ibkrSyncStatus: SyncStatus?
    @Published var isLoading = false
    @Published var isImporting = false
    @Published var lockedDocument: LockedDocument?
    @Published private(set) var importBook: [Transaction] = []
    @Published private(set) var importBookUnread = false
    @Published var errorMessage: String?
    @Published var statusMessage: String?

    private let api: APIClient
    private var loadTask: Task<Void, Never>?
    private var loadedAccounts: [String]?
    private var dripBuyKeysCache: Set<String>?

    /// Date|symbol|qty|price key for DRIP matching. Rounding to 3dp stands in
    /// for the ±0.001 tolerance of a pairwise comparison; mirrors the web
    /// TransactionsTable dripBuyKeys memo.
    static func dripKey(_ tx: Transaction) -> String {
        "\(tx.date)|\(tx.symbol)|\(String(format: "%.3f", tx.quantity))|\(String(format: "%.3f", tx.pricePerShare))"
    }

    /// Keys of Buy/Reinvest rows, used to spot the cash leg of a DRIP
    /// (a dividend with an identical same-day buy). Cached per transactions load.
    var dripBuyKeys: Set<String> {
        if let cached = dripBuyKeysCache { return cached }
        var keys = Set<String>()
        for tx in transactions {
            let t = tx.type.lowercased().trimmingCharacters(in: .whitespaces)
            guard ["buy", "buy to cover", "reinvest"].contains(t) else { continue }
            guard tx.quantity != 0, tx.pricePerShare != 0 else { continue }
            keys.insert(Self.dripKey(tx))
        }
        dripBuyKeysCache = keys
        return keys
    }

    init(api: APIClient = .shared) {
        self.api = api
    }

    func reload(accounts: [String]?) {
        loadedAccounts = accounts
        loadTask?.cancel()
        loadTask = Task { [weak self] in
            await self?.load(accounts: accounts)
            await self?.loadPending()
        }
    }

    // MARK: - Document import + batch

    struct ParseResult: Decodable, Sendable {
        let transactions: [Transaction]?
        let count: Int?
        let message: String?
    }

    /// A PDF waiting for its password, and why it is asked for.
    struct LockedDocument: Sendable {
        let url: URL
        let message: String
    }

    /// Every account's transactions, for spotting rows an import already has.
    /// `transactions` holds only the accounts on screen.
    func loadImportBook() async {
        do {
            importBook = try await api.get("/transactions")
            importBookUnread = false
        } catch {
            importBook = transactions
            importBookUnread = true
        }
    }

    /// Parse a PDF/image document into draft transactions for review. A locked
    /// PDF sets `lockedDocument`; its password is sent once and never kept.
    func parseDocument(_ fileURL: URL, password: String? = nil) async -> [Transaction] {
        isImporting = true; errorMessage = nil; statusMessage = nil
        do {
            let result: ParseResult = try await api.postMultipart("/transactions/parse_document", fileURL: fileURL,
                                                                   fields: password.map { ["password": $0] } ?? [:])
            let txs = result.transactions ?? []
            isImporting = false
            if txs.isEmpty { statusMessage = result.message ?? "No transactions found in document." }
            return txs
        } catch let APIError.http(status, detail) where status == 423 {
            isImporting = false
            lockedDocument = LockedDocument(url: fileURL, message: detail ?? "This PDF is password-protected.")
            return []
        } catch let error as APIError {
            isImporting = false
            errorMessage = error.errorDescription; return []
        } catch { 
            isImporting = false
            errorMessage = error.localizedDescription; return [] 
        }
    }

    /// Commit reviewed transactions in one batch.
    func addBatch(_ txns: [Transaction], autoAddCash: Bool) async -> Bool {
        struct Body: Encodable { let transactions: [Transaction]; let auto_add_cash: Bool }
        statusMessage = nil
        do {
            let res: StatusResponse = try await api.send(method: "POST", path: "/transactions/batch",
                body: Body(transactions: txns, auto_add_cash: autoAddCash))
            statusMessage = "Imported \(res.id ?? txns.count) transactions."
            return true
        } catch let error as APIError { errorMessage = error.errorDescription; return false }
        catch { errorMessage = error.localizedDescription; return false }
    }

    // MARK: - IBKR

    /// One-line outcome of an IBKR sync, shown as a banner above the toolbar.
    struct SyncStatus: Identifiable, Sendable {
        let id = UUID()
        let message: String
        let isError: Bool
    }

    func syncIbkr() async {
        guard !isSyncingIbkr else { return }
        isSyncingIbkr = true
        ibkrSyncStatus = nil
        defer { isSyncingIbkr = false }
        do {
            let res: StatusResponse = try await api.send(method: "POST", path: "/sync/ibkr")
            await loadPending()
            let fallback = pendingIbkr.isEmpty
                ? "No new IBKR transactions."
                : "\(pendingIbkr.count) pending IBKR transactions."
            setSyncStatus(res.message ?? fallback, isError: false)
        } catch let error as APIError {
            setSyncStatus(error.errorDescription ?? "Failed to sync with IBKR", isError: true)
        } catch {
            setSyncStatus(error.localizedDescription, isError: true)
        }
    }

    /// Publish a banner and clear it again after a few seconds, unless a newer
    /// sync has replaced it in the meantime.
    private func setSyncStatus(_ message: String, isError: Bool) {
        let status = SyncStatus(message: message, isError: isError)
        ibkrSyncStatus = status
        let seconds: UInt64 = isError ? 8 : 6
        Task { [weak self] in
            try? await Task.sleep(nanoseconds: seconds * 1_000_000_000)
            guard let self, self.ibkrSyncStatus?.id == status.id else { return }
            self.ibkrSyncStatus = nil
        }
    }
    func loadPending() async {
        do {
            pendingIbkr = try await api.get("/sync/ibkr/pending")
            let ids = Set(pendingIbkr.compactMap { $0.id })
            pendingAccountSelections = pendingAccountSelections.filter { ids.contains($0.key) }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func pendingAccount(for transaction: Transaction) -> String {
        transaction.id.flatMap { pendingAccountSelections[$0] } ?? transaction.account
    }

    func approvePending(_ ids: [Int]) async {
        guard !ids.isEmpty, !isProcessingPending else { return }
        isProcessingPending = true
        errorMessage = nil
        defer { isProcessingPending = false }
        let accounts = Dictionary(uniqueKeysWithValues: ids.compactMap { id in
            pendingAccountSelections[id].map { (String(id), $0) }
        })
        do {
            let _: StatusResponse = try await api.send(method: "POST", path: "/sync/ibkr/approve",
                                                       body: IbkrApprovalInput(ids: ids, accounts: accounts))
            ids.forEach { pendingAccountSelections.removeValue(forKey: $0) }
            await loadPending()
            reload(accounts: loadedAccounts)
            NotificationCenter.default.post(name: .refreshRequested, object: nil)
        } catch {
            // Keep the account choices available for a failed approval retry.
            errorMessage = error.localizedDescription
        }
    }
    func rejectPending(_ ids: [Int]) async {
        guard !ids.isEmpty, !isProcessingPending else { return }
        isProcessingPending = true
        errorMessage = nil
        defer { isProcessingPending = false }
        do {
            let _: StatusResponse = try await api.send(method: "POST", path: "/sync/ibkr/reject", body: ids)
            await loadPending()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func load(accounts: [String]?) async {
        isLoading = true
        errorMessage = nil
        defer { isLoading = false }
        do {
            let items: [Transaction] = try await api.get(
                "/transactions", query: APIClient.arrayQuery("accounts", accounts)
            )
            if Task.isCancelled { return }
            transactions = items
        } catch is CancellationError {
            return
        } catch let error as APIError {
            if case .unauthorized = error { return }
            errorMessage = error.errorDescription
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    /// Add or update. When `tx.id` is set it's an update (PUT), else create (POST).
    /// Returns true on success.
    func save(_ tx: Transaction) async -> Bool {
        do {
            if let id = tx.id {
                let _: StatusResponse = try await api.send(
                    method: "PUT", path: "/transactions/\(id)", body: tx
                )
            } else {
                let _: StatusResponse = try await api.send(
                    method: "POST", path: "/transactions", body: tx
                )
            }
            return true
        } catch let error as APIError {
            errorMessage = error.errorDescription
            return false
        } catch {
            errorMessage = error.localizedDescription
            return false
        }
    }

    func delete(_ tx: Transaction) async {
        guard let id = tx.id else { return }
        do {
            let _: StatusResponse = try await api.send(
                method: "DELETE", path: "/transactions/\(id)"
            )
            transactions.removeAll { $0.id == id }
        } catch let error as APIError {
            errorMessage = error.errorDescription
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

/// Generic backend `{ "status": ..., "message"?: ..., "id"?: ... }` response.
struct StatusResponse: Codable, Sendable {
    let status: String?
    let message: String?
    let id: Int?
}

/// Mirrors the backend's per-row IBKR approval request.
struct IbkrApprovalInput: Encodable, Sendable {
    let ids: [Int]
    let accounts: [String: String]
}
