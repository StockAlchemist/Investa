import SwiftUI
import UniformTypeIdentifiers

enum TxDatePreset: String, CaseIterable, Identifiable {
    case all, mtd, ytd, d30, d90, y1, custom
    var id: String { rawValue }
    var label: String {
        switch self {
        case .all: return "All"; case .mtd: return "This month"; case .ytd: return "YTD"
        case .d30: return "30D"; case .d90: return "90D"; case .y1: return "1Y"; case .custom: return "Custom"
        }
    }
}

struct TransactionsView: View {
    @EnvironmentObject private var appState: AppState
    @StateObject private var viewModel = TransactionsViewModel()

    @State private var symbolFilter = ""
    @State private var accountFilter = ""
    @State private var filterTypes: Set<String> = []
    @State private var datePreset: TxDatePreset = .all
    @State private var customFrom = Date()
    @State private var customTo = Date()
    @State private var showFilters = false
    @State private var showDuplicatesOnly = false
    @State private var showInternalCash = false

    @State private var sortOrder = [KeyPathComparator(\Transaction.date, order: .reverse)]
    @State private var selection: Set<Int> = []
    @State private var editing: Transaction?
    @State private var showingAdd = false
    @State private var pendingDelete: Transaction?
    @State private var pendingBulkDelete = false
    // Import / IBKR
    @State private var reviewTransactions: [Transaction] = []
    /// The reader's choice per review row; nil leaves duplicates out.
    @State private var reviewIncluded: [Bool?] = []
    @State private var showingReview = false
    @State private var pdfPassword = ""
    @State private var importAccount = ""
    @State private var autoAddCash = true
    @State private var showImporter = false

    private var cur: String { appState.displayCurrency }
    private var isImportAccountAutoCash: Bool {
        !importAccount.isEmpty && (appState.accountCashModeMap[importAccount] ?? "Manual") == "Auto"
    }

    // MARK: - Derived data

    private func isInternalCash(_ tx: Transaction) -> Bool {
        let s = tx.symbol.uppercased()
        let cash = s == "$CASH" || s == "CASH" || s.hasPrefix("CASH (")
        return cash && (tx.note ?? "").lowercased().hasPrefix("auto-cash")
    }

    private func dupKey(_ tx: Transaction) -> String {
        "\(tx.symbol)|\(tx.date.prefix(10))|\(tx.type)|\(abs(tx.quantity))|\(tx.totalAmount)|\(tx.account)|\(tx.note ?? "")"
    }

    private func shouldHideQtyAndPrice(for tx: Transaction) -> Bool {
        if tx.shouldHideQtyAndPrice { return true }

        // A dividend with an identical same-day Buy/Reinvest is the cash leg
        // of a DRIP — hide its qty/price to avoid double-reading the shares.
        let t = tx.type.lowercased().trimmingCharacters(in: .whitespaces)
        if t == "dividend" && tx.quantity > 0 {
            return viewModel.dripBuyKeys.contains(TransactionsViewModel.dripKey(tx))
        }
        return false
    }

    private func displayQty(for tx: Transaction) -> String {
        shouldHideQtyAndPrice(for: tx) ? "-" : Fmt.shares(tx.quantity)
    }

    private func displayPrice(for tx: Transaction) -> String {
        shouldHideQtyAndPrice(for: tx) ? "-" : Fmt.number(tx.pricePerShare)
    }

    // MARK: - Filter logic

    /// Which review rows are already in the book.
    private var reviewDuplicates: [Bool] {
        ImportDuplicates.find(reviewTransactions, in: viewModel.importBook)
    }

    /// The rows Import saves: the reader's own choice, else all but duplicates.
    private func includedRows(_ duplicates: [Bool]) -> [Transaction] {
        reviewTransactions.indices.filter { reviewIncluded[$0] ?? !duplicates[$0] }.map { reviewTransactions[$0] }
    }

    private var duplicateKeys: Set<String> {
        var counts: [String: Int] = [:]
        for tx in viewModel.transactions where !isInternalCash(tx) { counts[dupKey(tx), default: 0] += 1 }
        return Set(counts.filter { $0.value > 1 }.keys)
    }
    private var duplicateCount: Int {
        let keys = duplicateKeys
        return viewModel.transactions.filter { !isInternalCash($0) && keys.contains(dupKey($0)) }.count
    }

    /// Presets start on the market's day, as on the web (`computeDateRange`),
    /// and stay open-ended so a SET trade dated ahead of New York still lists.
    private var dateRange: (from: String?, to: String?) {
        if datePreset == .all { return (nil, nil) }
        if datePreset == .custom {
            let iso = MarketTime.isoFormatter()
            return (iso.string(from: customFrom), iso.string(from: customTo))
        }
        // `today` is a calendar day at UTC midnight; reckon and print it in UTC.
        let utc = TimeZone(identifier: "UTC")!
        var cal = Calendar(identifier: .gregorian); cal.timeZone = utc
        guard let today = MarketTime.today(timeZone: nil) else { return (nil, nil) }
        let from: Date?
        switch datePreset {
        case .mtd: from = cal.date(from: cal.dateComponents([.year, .month], from: today))
        case .ytd: from = cal.date(from: cal.dateComponents([.year], from: today))
        case .d30: from = cal.date(byAdding: .day, value: -30, to: today)
        case .d90: from = cal.date(byAdding: .day, value: -90, to: today)
        case .y1: from = cal.date(byAdding: .year, value: -1, to: today)
        case .all, .custom: from = nil   // handled above
        }
        return (from.map { MarketTime.isoFormatter(timeZone: utc).string(from: $0) }, nil)
    }

    private var filtered: [Transaction] {
        let range = dateRange
        let types = Set(filterTypes.map { $0.lowercased() })
        return viewModel.transactions.filter { tx in
            let symOK = symbolFilter.isEmpty || tx.symbol.lowercased().contains(symbolFilter.lowercased())
            let accOK = accountFilter.isEmpty || tx.account.lowercased().contains(accountFilter.lowercased())
            let typeOK = types.isEmpty || types.contains(tx.type.lowercased())
            let d = String(tx.date.prefix(10))
            let dateOK = (range.from == nil || d >= range.from!) && (range.to == nil || d <= range.to!)
            let dupOK = !showDuplicatesOnly || duplicateKeys.contains(dupKey(tx))
            let cashOK = (showInternalCash || showDuplicatesOnly) || !isInternalCash(tx)
            return symOK && accOK && typeOK && dateOK && dupOK && cashOK
        }
    }
    private var sorted: [Transaction] { filtered.sorted(using: sortOrder) }
    private var existingTypes: [String] { Array(Set(viewModel.transactions.map { $0.type })).sorted() }
    private var existingSymbols: [String] {
        Array(Set(viewModel.transactions.map { $0.symbol }.filter { !$0.isEmpty })).sorted()
    }

    private static func typeColor(_ type: String) -> Color {
        switch type.uppercased() {
        case "BUY", "DEPOSIT", "BUY TO COVER": return .up
        case "SELL", "WITHDRAWAL", "SHORT SELL": return .down
        case "DIVIDEND", "INTEREST": return .brand
        case "FEES", "FEE", "TAX", "WITHHOLDING TAX": return .warn
        default: return .plum  // Split, Spin-off, Transfer — distinct from unselected grey
        }
    }

    /// Row title: the ticker for stock rows, a short "Cash" for cash-flow rows
    /// (whose raw symbol is a long "CASH (account)" string that truncates to "…"),
    /// and the type itself when there's no symbol at all.
    private static func rowTitle(_ tx: Transaction) -> String {
        if tx.symbol.isEmpty { return tx.type }
        let s = tx.symbol.trimmingCharacters(in: .whitespaces).uppercased()
        if s == "$CASH" || s == "CASH" || s.hasPrefix("CASH (") { return "Cash" }
        return tx.symbol
    }

    private func iconForType(_ type: String) -> String {
        switch type.uppercased() {
        case "BUY": return "bag.fill"
        case "SELL": return "tag.fill"
        case "DEPOSIT": return "arrow.down.circle.fill"
        case "WITHDRAWAL": return "arrow.up.circle.fill"
        case "DIVIDEND": return "dollarsign.circle.fill"
        case "INTEREST": return "percent"
        case "SHORT SELL": return "arrow.down.right.circle.fill"
        case "BUY TO COVER": return "arrow.up.left.circle.fill"
        default: return "doc.text.fill"
        }
    }

    private var header: some View {
        HStack {
            if viewModel.isLoading { ProgressView().controlSize(.small) }
            Spacer()
            Text("Showing \(sorted.count) of \(viewModel.transactions.count)")
                .appFont(.caption).foregroundStyle(.secondary)
        }
        .padding(.horizontal, 20).padding(.vertical, 12)
    }

    // MARK: - Body

    var body: some View {
        #if os(iOS)
        ScrollView {
            VStack(spacing: 0) {
                header
                Divider()
                if let error = viewModel.errorMessage { errorBanner(error) }
                if let status = viewModel.statusMessage { statusBanner(status) }
                VStack(spacing: 16) {
                    TxKpiStrip(transactions: sorted, preferredCurrency: cur)
                    if let status = viewModel.ibkrSyncStatus { ibkrSyncBanner(status) }
                    if !viewModel.pendingIbkr.isEmpty { ibkrPendingCard }
                    if duplicateCount > 0 { duplicateBanner }
                    toolbar
                    if showFilters { filterPanel }
                    table
                }
                .padding(20)
            }
        }
        .macMinSize(width: 820, height: 560)
        .task(id: accountSignature) { reload() }
        .onReceive(NotificationCenter.default.publisher(for: .refreshRequested)) { _ in reload() }
        .sheet(isPresented: $showingAdd) { TransactionEditView(existing: nil, onSave: handleSave, existingSymbols: existingSymbols).environmentObject(appState) }
        .sheet(item: $editing) { tx in TransactionEditView(existing: tx, onSave: handleSave, existingSymbols: existingSymbols).environmentObject(appState) }
        .sheet(isPresented: $showingReview) { reviewSheet }
        .alert("Password needed", isPresented: lockedBinding, presenting: viewModel.lockedDocument) { locked in
            SecureField("PDF password", text: $pdfPassword)
            Button("Open") {
                let password = pdfPassword
                pdfPassword = ""
                openImportFile(locked.url, password: password)
            }
            Button("Cancel", role: .cancel) { pdfPassword = "" }
        } message: { locked in
            Text("\(locked.message) Enter the password for \(locked.url.lastPathComponent). Investa uses it to open this file and doesn't save it.")
        }
        .alert("Delete transaction?", isPresented: deleteBinding, presenting: pendingDelete) { tx in
            Button("Delete", role: .destructive) { Task { await viewModel.delete(tx); reload() } }
            Button("Cancel", role: .cancel) {}
        } message: { tx in Text("\(tx.type) \(tx.symbol) on \(tx.displayDate) will be removed.") }
        .alert("Delete \(selection.count) transactions?", isPresented: $pendingBulkDelete) {
            Button("Delete", role: .destructive) { bulkDelete() }
            Button("Cancel", role: .cancel) {}
        }
        #else
        VStack(spacing: 0) {
            header
            Divider()
            if let error = viewModel.errorMessage { errorBanner(error) }
            if let status = viewModel.statusMessage { statusBanner(status) }
            contentBody
        }
        .macMinSize(width: 820, height: 560)
        .task(id: accountSignature) { reload() }
        .onReceive(NotificationCenter.default.publisher(for: .refreshRequested)) { _ in reload() }
        .sheet(isPresented: $showingAdd) { TransactionEditView(existing: nil, onSave: handleSave, existingSymbols: existingSymbols).environmentObject(appState) }
        .sheet(item: $editing) { tx in TransactionEditView(existing: tx, onSave: handleSave, existingSymbols: existingSymbols).environmentObject(appState) }
        .sheet(isPresented: $showingReview) { reviewSheet }
        .alert("Password needed", isPresented: lockedBinding, presenting: viewModel.lockedDocument) { locked in
            SecureField("PDF password", text: $pdfPassword)
            Button("Open") {
                let password = pdfPassword
                pdfPassword = ""
                openImportFile(locked.url, password: password)
            }
            Button("Cancel", role: .cancel) { pdfPassword = "" }
        } message: { locked in
            Text("\(locked.message) Enter the password for \(locked.url.lastPathComponent). Investa uses it to open this file and doesn't save it.")
        }
        .alert("Delete transaction?", isPresented: deleteBinding, presenting: pendingDelete) { tx in
            Button("Delete", role: .destructive) { Task { await viewModel.delete(tx); reload() } }
            Button("Cancel", role: .cancel) {}
        } message: { tx in Text("\(tx.type) \(tx.symbol) on \(tx.displayDate) will be removed.") }
        .alert("Delete \(selection.count) transactions?", isPresented: $pendingBulkDelete) {
            Button("Delete", role: .destructive) { bulkDelete() }
            Button("Cancel", role: .cancel) {}
        }
        #endif
    }

    #if os(macOS)
    // MARK: - Content

    /// macOS keeps the controls fixed at the top and lets the `Table` fill the
    /// remaining window height (the table scrolls internally).
    private var contentBody: some View {
        VStack(spacing: 16) {
            TxKpiStrip(transactions: sorted, preferredCurrency: cur)
            if let status = viewModel.ibkrSyncStatus { ibkrSyncBanner(status) }
            if !viewModel.pendingIbkr.isEmpty { ibkrPendingCard }
            if duplicateCount > 0 { duplicateBanner }
            toolbar
            if showFilters { filterPanel }
            table
        }
        .padding(20)
    }
    #endif

    // MARK: - Toolbar

    private var toolbar: some View {
        #if os(iOS)
        HStack(spacing: 12) {
            Button { showingAdd = true } label: { Image(systemName: "plus") }
                .buttonStyle(.borderedProminent)
            importControl
            Button { Task { await viewModel.syncIbkr() } } label: {
                if viewModel.isSyncingIbkr {
                    ProgressView().controlSize(.small)
                } else {
                    Image(systemName: "arrow.triangle.2.circlepath")
                }
            }
            .buttonStyle(.bordered)
            .disabled(viewModel.isSyncingIbkr)
            Spacer()
            Button { showFilters.toggle(); if !showFilters { resetFilters() } } label: {
                Image(systemName: "line.3.horizontal.decrease.circle")
            }
            .buttonStyle(.bordered).tint(showFilters ? .accentColor : nil)
            Button { exportCSV() } label: { Image(systemName: "square.and.arrow.up") }
                .buttonStyle(.bordered)
            if !selection.isEmpty {
                Button(role: .destructive) { pendingBulkDelete = true } label: {
                    Image(systemName: "trash")
                }.buttonStyle(.bordered)
            }
        }
        #else
        HStack {
            Button { showingAdd = true } label: { Label("Add", systemImage: "plus") }
                .buttonStyle(.borderedProminent)
            importControl
            Button { Task { await viewModel.syncIbkr() } } label: {
                if viewModel.isSyncingIbkr {
                    HStack(spacing: 6) {
                        ProgressView().controlSize(.small)
                        Text("Syncing…")
                    }
                } else {
                    Label("IBKR Sync", systemImage: "arrow.triangle.2.circlepath")
                }
            }
            .buttonStyle(.bordered)
            .disabled(viewModel.isSyncingIbkr)
            if !selection.isEmpty {
                Button(role: .destructive) { pendingBulkDelete = true } label: {
                    Label("Delete (\(selection.count))", systemImage: "trash")
                }.buttonStyle(.bordered)
            }
            Spacer()
            Button { showFilters.toggle(); if !showFilters { resetFilters() } } label: {
                Label("Filters", systemImage: "line.3.horizontal.decrease.circle")
            }
            .buttonStyle(.bordered).tint(showFilters ? .accentColor : nil)
            Button { exportCSV() } label: { Label("Export", systemImage: "square.and.arrow.up") }
                .buttonStyle(.bordered)
        }
        #endif
    }

    // MARK: - Import (PDF/IBKR document parsing)

    private var importControl: some View {
        PopoverMenu(minWidth: 220) {
            MenuSectionHeader("Import to account")
            MenuToggleRow(title: "Default", isOn: importAccount == "") { setImportAccount("") }
            ForEach(appState.allAccounts, id: \.self) { acc in
                MenuToggleRow(title: acc, isOn: importAccount == acc) { setImportAccount(acc) }
            }
            MenuDivider()
            MenuToggleRow(title: "Auto-add cash", isOn: autoAddCash) {
                if !isImportAccountAutoCash { autoAddCash.toggle() }
            }
            MenuDivider()
            MenuRow(title: "Choose PDF / Image…", systemImage: "doc") { showImporter = true }
        } label: {
            if viewModel.isImporting { ProgressView().controlSize(.small) }
            else { Label("Import", systemImage: "doc.badge.plus") }
        }
        .fixedSize()
        .fileImporter(isPresented: $showImporter, allowedContentTypes: [.pdf, .image]) { result in
            if case .success(let url) = result { openImportFile(url) }
        }
    }

    private func setImportAccount(_ acc: String) {
        importAccount = acc
        if isImportAccountAutoCash { autoAddCash = false }
    }

    private static let outflowTypes: Set<String> = [
        "buy", "withdrawal", "fees", "fee", "tax", "withholding tax",
        "split", "stock split", "buy to cover"
    ]

    private var lockedBinding: Binding<Bool> {
        Binding(get: { viewModel.lockedDocument != nil }, set: { if !$0 { viewModel.lockedDocument = nil } })
    }

    private func closeReview() {
        showingReview = false
        reviewTransactions = []
        reviewIncluded = []
    }

    private func openImportFile(_ url: URL, password: String? = nil) {
        Task { @MainActor in
            let access = url.startAccessingSecurityScopedResource()
            var parsed = await viewModel.parseDocument(url, password: password)
            if access { url.stopAccessingSecurityScopedResource() }
            parsed = parsed.map { tx in
                var t = tx
                // Mirror web: importAccount overrides parsed account; fall back to "Default" if both empty.
                t.account = importAccount.isEmpty ? (t.account.isEmpty ? "Default" : t.account) : importAccount
                // Apply sign convention: parsers emit positive values; outflows store negative.
                let absTotal = abs(t.totalAmount)
                if absTotal > 1e-9 {
                    let isOutflow = Self.outflowTypes.contains(t.type.lowercased().trimmingCharacters(in: .whitespaces))
                    t.totalAmount = isOutflow ? -absTotal : absTotal
                }
                return t
            }
            guard !parsed.isEmpty else { return }
            await viewModel.loadImportBook()
            reviewTransactions = parsed
            reviewIncluded = Array(repeating: nil, count: parsed.count)
            showingReview = true
        }
    }

    private func removeReviewRow(_ i: Int) {
        reviewTransactions.remove(at: i)
        reviewIncluded.remove(at: i)
    }

    /// The tick that decides whether a review row is imported.
    private func includeButton(_ i: Int, _ tx: Transaction, _ isDuplicate: Bool) -> some View {
        let isOn = reviewIncluded[i] ?? !isDuplicate
        return Button { reviewIncluded[i] = !isOn } label: {
            Image(systemName: isOn ? "checkmark.square.fill" : "square")
                .foregroundStyle(isOn ? Color.brand : Color.secondary)
        }
        .buttonStyle(.borderless)
        .accessibilityLabel("Import \(tx.type) \(tx.symbol)")
        .accessibilityAddTraits(isOn ? .isSelected : [])
    }

    private var reviewSheet: some View {
        let duplicates = reviewDuplicates
        let included = includedRows(duplicates)
        let duplicateCount = duplicates.filter { $0 }.count
        return VStack(spacing: 0) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Review Import (\(reviewTransactions.count))").appFont(.title2.bold())
                    if duplicateCount > 0 {
                        Label("\(duplicateCount) already in your book (left out unless ticked)", systemImage: "exclamationmark.triangle.fill")
                            .appFont(.caption).foregroundStyle(.warn)
                    }
                    if viewModel.importBookUnread {
                        Text("Couldn't check every account for records you already have.")
                            .appFont(.caption).foregroundStyle(.warn)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                Spacer()
                Toggle("Auto-add cash", isOn: $autoAddCash)
            }
            .padding(16)
            Divider()
            if reviewTransactions.isEmpty {
                ContentUnavailableView("Nothing to import", systemImage: "doc")
            } else {
                #if os(macOS)
                // Column headers
                HStack(spacing: 0) {
                    Text("Date").frame(width: 90, alignment: .leading).padding(.leading, 26)
                    Text("Type").frame(width: 88, alignment: .leading)
                    Text("Symbol").frame(width: 82, alignment: .leading)
                    Text("Qty").frame(width: 58, alignment: .trailing)
                    Text("Price").frame(width: 65, alignment: .trailing)
                    Text("Total").frame(width: 92, alignment: .trailing)
                    Text("Account").frame(width: 114, alignment: .leading).padding(.leading, 6)
                    Spacer()
                }
                .appFont(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 16).padding(.vertical, 6)
                Divider()
                #endif
                ScrollView {
                    VStack(spacing: 0) {
                        ForEach(Array(reviewTransactions.enumerated()), id: \.offset) { i, tx in
                            let isDuplicate = duplicates[i]
                            // Normalize stored type to the exact allTypes tag so the
                            // Picker shows it selected (blank otherwise). Tolerates
                            // case + hyphen/space variants (e.g. "Spin-Off").
                            let normalizedType = Transaction.canonicalType(tx.type)
                            #if os(iOS)
                            VStack(spacing: 6) {
                                // Row 1: Symbol (editable) + duplicate badge | Total (editable)
                                HStack {
                                    includeButton(i, tx, isDuplicate)
                                    TextField("Symbol", text: Binding(
                                        get: { reviewTransactions[i].symbol },
                                        set: { reviewTransactions[i].symbol = $0.uppercased() }))
                                        .fontWeight(.bold).textCase(.uppercase)
                                    if isDuplicate {
                                        Label("Duplicate", systemImage: "exclamationmark.triangle.fill")
                                            .appFont(.system(size: 10, weight: .bold))
                                            .foregroundStyle(.warn)
                                            .padding(.horizontal, 5).padding(.vertical, 2)
                                            .background(.warn.opacity(0.15), in: Capsule())
                                    }
                                    Spacer()
                                    TextField("Total", text: Binding(
                                        get: { reviewTransactions[i].totalAmount == 0 ? "" : String(reviewTransactions[i].totalAmount) },
                                        set: { if let v = Double($0) { reviewTransactions[i].totalAmount = v } }))
                                        .decimalKeyboard()
                                        .multilineTextAlignment(.trailing).monospacedDigit().frame(width: 90)
                                }
                                // Row 2: Type (Picker) | Qty (editable) | Price (editable)
                                HStack {
                                    Picker("", selection: Binding(
                                        get: { normalizedType },
                                        set: { reviewTransactions[i].type = $0 })) {
                                        ForEach(Transaction.allTypes, id: \.self) { Text($0).tag($0) }
                                    }
                                    .labelsHidden().pickerStyle(.menu)
                                    .appFont(.caption.weight(.bold))
                                    Spacer()
                                    TextField("Qty", text: Binding(
                                        get: { reviewTransactions[i].quantity == 0 ? "" : Fmt.number(reviewTransactions[i].quantity) },
                                        set: { if let v = Double($0) { reviewTransactions[i].quantity = v } }))
                                        .decimalKeyboard()
                                        .multilineTextAlignment(.trailing).monospacedDigit().appFont(.caption).frame(width: 70)
                                    Text("@").appFont(.caption2).foregroundStyle(.tertiary)
                                    TextField("Price", text: Binding(
                                        get: { reviewTransactions[i].pricePerShare == 0 ? "" : Fmt.number(reviewTransactions[i].pricePerShare) },
                                        set: { if let v = Double($0) { reviewTransactions[i].pricePerShare = v } }))
                                        .decimalKeyboard()
                                        .multilineTextAlignment(.trailing).monospacedDigit().appFont(.caption).frame(width: 70)
                                }
                                // Row 3: Date (editable) | Account (editable) | Delete
                                HStack {
                                    TextField("YYYY-MM-DD", text: Binding(
                                        get: { String(reviewTransactions[i].date.prefix(10)) },
                                        set: { reviewTransactions[i].date = $0 }))
                                        .appFont(.caption2).foregroundStyle(.secondary).frame(width: 90)
                                    Spacer()
                                    TextField("Account", text: Binding(
                                        get: { reviewTransactions[i].account },
                                        set: { reviewTransactions[i].account = $0 }))
                                        .textFieldStyle(.roundedBorder).frame(width: 130)
                                    Button(role: .destructive) { removeReviewRow(i) } label: { Image(systemName: "trash") }
                                        .buttonStyle(.borderless).foregroundStyle(.down)
                                }
                            }
                            .padding(.vertical, 12).padding(.horizontal, 16)
                            .background(isDuplicate ? Color.warn.opacity(0.08) : Color.clear)
                            Divider()
                            #else
                            HStack(spacing: 0) {
                                includeButton(i, tx, isDuplicate).frame(width: 26, alignment: .leading)
                                // Date
                                TextField("YYYY-MM-DD", text: Binding(
                                    get: { String(reviewTransactions[i].date.prefix(10)) },
                                    set: { reviewTransactions[i].date = $0 }))
                                    .foregroundStyle(.secondary).frame(width: 90, alignment: .leading)
                                // Type
                                Picker("", selection: Binding(
                                    get: { normalizedType },
                                    set: { reviewTransactions[i].type = $0 })) {
                                    ForEach(Transaction.allTypes, id: \.self) { Text($0).tag($0) }
                                }
                                .labelsHidden().pickerStyle(.menu).frame(width: 88, alignment: .leading)
                                // Symbol + duplicate badge
                                HStack(spacing: 4) {
                                    TextField("Symbol", text: Binding(
                                        get: { reviewTransactions[i].symbol },
                                        set: { reviewTransactions[i].symbol = $0.uppercased() }))
                                        .fontWeight(.medium).textCase(.uppercase)
                                    if isDuplicate {
                                        Image(systemName: "exclamationmark.triangle.fill")
                                            .appFont(.system(size: 10))
                                            .foregroundStyle(.warn)
                                            .help("This transaction already exists in your table")
                                    }
                                }
                                .frame(width: 82, alignment: .leading)
                                // Qty
                                TextField("Qty", text: Binding(
                                    get: { reviewTransactions[i].quantity == 0 ? "" : Fmt.number(reviewTransactions[i].quantity) },
                                    set: { if let v = Double($0) { reviewTransactions[i].quantity = v } }))
                                    .multilineTextAlignment(.trailing).monospacedDigit().frame(width: 58, alignment: .trailing)
                                // Price
                                TextField("Price", text: Binding(
                                    get: { reviewTransactions[i].pricePerShare == 0 ? "" : Fmt.number(reviewTransactions[i].pricePerShare) },
                                    set: { if let v = Double($0) { reviewTransactions[i].pricePerShare = v } }))
                                    .multilineTextAlignment(.trailing).monospacedDigit().frame(width: 65, alignment: .trailing)
                                // Total
                                TextField("Total", text: Binding(
                                    get: { reviewTransactions[i].totalAmount == 0 ? "" : String(reviewTransactions[i].totalAmount) },
                                    set: { if let v = Double($0) { reviewTransactions[i].totalAmount = v } }))
                                    .multilineTextAlignment(.trailing).monospacedDigit().frame(width: 92, alignment: .trailing)
                                // Account
                                TextField("Account", text: Binding(
                                    get: { reviewTransactions[i].account },
                                    set: { reviewTransactions[i].account = $0 }))
                                    .textFieldStyle(.roundedBorder).frame(width: 108)
                                    .padding(.leading, 6)
                                Spacer()
                                Button(role: .destructive) { removeReviewRow(i) } label: { Image(systemName: "trash") }
                                    .buttonStyle(.borderless).foregroundStyle(.down)
                            }
                            .appFont(.callout).padding(.vertical, 6).padding(.horizontal, 16)
                            .background(isDuplicate ? Color.warn.opacity(0.08) : Color.clear)
                            Divider()
                            #endif
                        }
                    }
                }
            }
            Divider()
            HStack {
                Spacer()
                Button("Cancel") { closeReview() }
                Button("Import \(included.count)") {
                    Task {
                        let ok = await viewModel.addBatch(included, autoAddCash: autoAddCash)
                        if ok { closeReview(); reload() }
                    }
                }
                .buttonStyle(.borderedProminent).disabled(included.isEmpty || viewModel.isImporting)
            }
            .padding(16)
        }
        #if os(macOS)
        .frame(width: 760, height: 560)
        #endif
    }

    // MARK: - IBKR pending

    private var ibkrPendingCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            #if os(iOS)
            VStack(alignment: .leading, spacing: 8) {
                Label("\(viewModel.pendingIbkr.count) pending IBKR", systemImage: "tray.full").appFont(.headline)
                HStack {
                    Button("Approve All") { Task { await viewModel.approvePending(viewModel.pendingIbkr.compactMap { $0.id }) } }
                        .buttonStyle(.borderedProminent).tint(.up)
                    Button("Reject All", role: .destructive) { Task { await viewModel.rejectPending(viewModel.pendingIbkr.compactMap { $0.id }) } }
                        .buttonStyle(.bordered)
                }
            }
            ForEach(viewModel.pendingIbkr) { tx in
                VStack(spacing: 8) {
                    HStack {
                        if !tx.symbol.isEmpty && !tx.symbol.uppercased().hasPrefix("CASH") && tx.symbol != "$CASH" {
                            Button {
                                appState.openStock(tx.symbol)
                            } label: {
                                Text(tx.symbol).appFont(.headline).fontWeight(.bold).foregroundStyle(.brand)
                            }
                            .buttonStyle(.plain)
                        } else {
                            Text(tx.symbol).appFont(.headline).fontWeight(.bold)
                        }
                        Spacer()
                        Text(Fmt.currency(tx.totalAmount, code: tx.localCurrency)).fontWeight(.bold).monospacedDigit()
                    }
                    HStack {
                        Text(tx.type).appFont(.caption2.weight(.bold)).padding(.horizontal, 6).padding(.vertical, 2).background(.quaternary, in: Capsule())
                        Spacer()
                        if tx.quantity != 0 {
                            Text(Fmt.shares(tx.quantity)).appFont(.caption).monospacedDigit().foregroundStyle(.secondary)
                        }
                    }
                    pendingAccountPicker(tx)
                    HStack {
                        Text(tx.displayDate).appFont(.caption2).foregroundStyle(.secondary)
                        Spacer()
                        if let id = tx.id {
                            Button { Task { await viewModel.approvePending([id]) } } label: { Image(systemName: "checkmark.circle.fill") }.buttonStyle(.borderless).foregroundStyle(.up).appFont(.title3)
                            Button { Task { await viewModel.rejectPending([id]) } } label: { Image(systemName: "xmark.circle.fill") }.buttonStyle(.borderless).foregroundStyle(.down).appFont(.title3)
                        }
                    }
                }
                .padding(12).background(.background, in: RoundedRectangle(cornerRadius: 10))
            }
            #else
            HStack {
                Label("\(viewModel.pendingIbkr.count) pending IBKR transactions", systemImage: "tray.full").appFont(.headline)
                Spacer()
                Button("Approve All") { Task { await viewModel.approvePending(viewModel.pendingIbkr.compactMap { $0.id }) } }
                    .buttonStyle(.borderedProminent).tint(.up)
                Button("Reject All", role: .destructive) { Task { await viewModel.rejectPending(viewModel.pendingIbkr.compactMap { $0.id }) } }
                    .buttonStyle(.bordered)
            }
            ForEach(viewModel.pendingIbkr) { tx in
                HStack {
                    Text(tx.displayDate).foregroundStyle(.secondary).frame(width: 90, alignment: .leading)
                    Text(tx.type).frame(width: 80, alignment: .leading)
                    if !tx.symbol.isEmpty && !tx.symbol.uppercased().hasPrefix("CASH") && tx.symbol != "$CASH" {
                        Button {
                            appState.openStock(tx.symbol)
                        } label: {
                            Text(tx.symbol).fontWeight(.bold).foregroundStyle(.brand)
                        }
                        .buttonStyle(.plain)
                        .frame(width: 70, alignment: .leading)
                    } else {
                        Text(tx.symbol).fontWeight(.medium).frame(width: 70, alignment: .leading)
                    }
                    Text(Fmt.shares(tx.quantity)).monospacedDigit().lineLimit(1).minimumScaleFactor(0.7).frame(width: 60, alignment: .trailing)
                    Text(Fmt.currency(tx.totalAmount, code: tx.localCurrency)).monospacedDigit().frame(width: 100, alignment: .trailing)
                    pendingAccountPicker(tx).frame(minWidth: 140, maxWidth: 220)
                    Spacer()
                    if let id = tx.id {
                        Button { Task { await viewModel.approvePending([id]) } } label: { Image(systemName: "checkmark.circle") }
                            .buttonStyle(.borderless).foregroundStyle(.up)
                        Button { Task { await viewModel.rejectPending([id]) } } label: { Image(systemName: "xmark.circle") }
                            .buttonStyle(.borderless).foregroundStyle(.down)
                    }
                }
                .appFont(.callout).padding(.vertical, 3)
                Divider()
            }
            #endif
        }
        .disabled(viewModel.isProcessingPending)
        .padding(16)
        .background(.dataTeal.opacity(0.08), in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.dataTeal.opacity(0.3), lineWidth: 1))
    }

    private func pendingAccountPicker(_ transaction: Transaction) -> some View {
        let selected = viewModel.pendingAccount(for: transaction)
        // One entry per account, compared case-insensitively, so a differently
        // cased spelling ("E*TRADE") never sits beside the name as typed. The
        // selection comes first so the picker always contains its own value.
        var seen = Set<String>()
        let options = ([selected] + viewModel.pendingIbkr.map(\.account) + appState.allAccounts)
            .filter { account in
                let key = account.trimmingCharacters(in: .whitespaces).uppercased()
                return !key.isEmpty && seen.insert(key).inserted
            }
            .sorted()
        return Picker("Account", selection: Binding(
            get: { viewModel.pendingAccount(for: transaction) },
            set: { account in
                if let id = transaction.id { viewModel.pendingAccountSelections[id] = account }
            }
        )) {
            ForEach(options, id: \.self) { Text($0).tag($0) }
        }
        .pickerStyle(.menu)
        .accessibilityLabel("Account for \(transaction.symbol) pending transaction \(transaction.id ?? 0)")
    }

    private var duplicateBanner: some View {
        Button { showDuplicatesOnly.toggle() } label: {
            HStack {
                Image(systemName: "exclamationmark.triangle.fill")
                Text("\(duplicateCount) potential duplicate \(duplicateCount == 1 ? "transaction" : "transactions") detected")
                    .appFont(.callout)
                Spacer()
                Text(showDuplicatesOnly ? "Showing — tap to clear" : "Review").appFont(.caption.bold())
            }
            .padding(12)
            .background(.warn.opacity(showDuplicatesOnly ? 0.2 : 0.1), in: RoundedRectangle(cornerRadius: 8))
            .foregroundStyle(.warn)
        }
        .buttonStyle(.plain)
    }

    private var filterPanel: some View {
        VStack(alignment: .leading, spacing: 12) {
            #if os(iOS)
            VStack(alignment: .leading, spacing: 12) {
                TextField("Filter symbol…", text: $symbolFilter).textFieldStyle(.roundedBorder)
                TextField("Filter account…", text: $accountFilter).textFieldStyle(.roundedBorder)
                Toggle("Internal cash", isOn: $showInternalCash)
            }
            #else
            HStack {
                TextField("Filter symbol…", text: $symbolFilter).textFieldStyle(.roundedBorder).frame(width: 160)
                TextField("Filter account…", text: $accountFilter).textFieldStyle(.roundedBorder).frame(width: 180)
                Toggle("Internal cash", isOn: $showInternalCash)
                Spacer()
            }
            #endif
            // Type chips
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(existingTypes, id: \.self) { type in
                        let on = filterTypes.contains(type)
                        Button {
                            if on { filterTypes.remove(type) } else { filterTypes.insert(type) }
                        } label: {
                            Text(type).appFont(.caption.weight(.medium))
                                .padding(.horizontal, 10).padding(.vertical, 4)
                                .background(on ? Self.typeColor(type).opacity(0.2) : Color.gray.opacity(0.15), in: Capsule())
                                .foregroundStyle(on ? Self.typeColor(type) : Color.gray)
                        }.buttonStyle(.plain)
                    }
                }
            }
            // Date presets
            #if os(iOS)
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(TxDatePreset.allCases) { p in
                        Button { datePreset = p } label: {
                            Text(p.label).appFont(.caption.weight(.medium))
                                .padding(.horizontal, 10).padding(.vertical, 4)
                                .background(datePreset == p ? Color.accentColor.opacity(0.2) : Color.gray.opacity(0.15), in: Capsule())
                                .foregroundStyle(datePreset == p ? Color.accentColor : Color.gray)
                        }.buttonStyle(.plain)
                    }
                }
            }
            if datePreset == .custom {
                VStack(alignment: .leading, spacing: 8) {
                    DatePicker("From", selection: $customFrom, displayedComponents: .date)
                        .gregorianCalendar()
                    DatePicker("To", selection: $customTo, displayedComponents: .date)
                        .gregorianCalendar()
                }
            }
            #else
            HStack(spacing: 6) {
                ForEach(TxDatePreset.allCases) { p in
                    Button { datePreset = p } label: {
                        Text(p.label).appFont(.caption.weight(.medium))
                            .padding(.horizontal, 10).padding(.vertical, 4)
                            .background(datePreset == p ? Color.accentColor.opacity(0.2) : Color.gray.opacity(0.15), in: Capsule())
                            .foregroundStyle(datePreset == p ? Color.accentColor : Color.gray)
                    }.buttonStyle(.plain)
                }
                if datePreset == .custom {
                    DatePicker("", selection: $customFrom, displayedComponents: .date).labelsHidden()
                        .gregorianCalendar()
                    Text("→").foregroundStyle(.secondary)
                    DatePicker("", selection: $customTo, displayedComponents: .date).labelsHidden()
                        .gregorianCalendar()
                }
            }
            #endif
        }
        .padding(16)
        .card(.standard)
    }

    // MARK: - Table

    private var table: some View {
        #if os(iOS)
        LazyVStack(spacing: 12) {
            ForEach(sorted) { tx in
                iosTransactionRow(tx)
            }
        }
        #else
        Table(sorted, selection: tableSelection, sortOrder: $sortOrder) {
            TableColumn("Date", value: \.date) { Text($0.displayDate).foregroundStyle(.secondary) }
                .width(min: 90, ideal: 110)
            TableColumn("Type", value: \.type) { tx in
                Text(tx.type.uppercased()).appFont(.caption2.weight(.bold))
                    .padding(.horizontal, 6).padding(.vertical, 2)
                    .background(Self.typeColor(tx.type).opacity(0.15), in: Capsule())
                    .foregroundStyle(Self.typeColor(tx.type))
            }
            .width(min: 80, ideal: 100)
            TableColumn("Symbol", value: \.symbol) { tx in
                if !tx.symbol.isEmpty && !tx.symbol.uppercased().hasPrefix("CASH") && tx.symbol != "$CASH" {
                    Button {
                        appState.openStock(tx.symbol)
                    } label: {
                        Text(tx.symbol)
                            .fontWeight(.bold)
                            .foregroundStyle(.brand)
                    }
                    .buttonStyle(.plain)
                } else {
                    Text(tx.symbol).fontWeight(.medium)
                }
            }
            .width(min: 70, ideal: 90)
            TableColumn("Qty", value: \.quantity) { tx in Text(displayQty(for: tx)).monospacedDigit() }
                .width(min: 60, ideal: 80)
            TableColumn("Price", value: \.pricePerShare) { tx in Text(displayPrice(for: tx)).monospacedDigit() }
                .width(min: 64, ideal: 84)
            TableColumn("Total", value: \.totalAmount) { tx in
                Text(Fmt.currency(tx.displayTotalAmount, code: tx.localCurrency)).fontWeight(.bold).monospacedDigit()
                    .foregroundStyle(tx.totalAmountColor)
            }
            .width(min: 90, ideal: 120)
            TableColumn("Account", value: \.account) { Text($0.account).appFont(.caption).foregroundStyle(.secondary) }
                .width(min: 90, ideal: 130)
            TableColumn("") { tx in
                HStack(spacing: 4) {
                    Button { editing = tx } label: { Image(systemName: "pencil") }.buttonStyle(.borderless)
                    Button { pendingDelete = tx } label: { Image(systemName: "trash") }.buttonStyle(.borderless).foregroundStyle(.down)
                }
            }
            .width(56)
        }
        .frame(maxHeight: .infinity)
        #endif
    }

    private func iosTransactionRow(_ tx: Transaction) -> some View {
        HStack(alignment: .center, spacing: 12) {
            // Icon
            if !tx.symbol.isEmpty && !tx.symbol.uppercased().hasPrefix("CASH") && tx.symbol != "$CASH" {
                Button {
                    appState.openStock(tx.symbol)
                } label: {
                    StockIcon(symbol: tx.symbol, size: 40)
                        .frame(width: 44, height: 44)
                }
                .buttonStyle(.plain)
            } else {
                StockIcon(symbol: tx.symbol.isEmpty ? "CASH" : tx.symbol, size: 40)
                    .frame(width: 44, height: 44)
            }

            VStack(spacing: 6) {
                // Row 1: Symbol & Total Amount
                HStack(alignment: .center, spacing: 6) {
                    if !tx.symbol.isEmpty && !tx.symbol.uppercased().hasPrefix("CASH") && tx.symbol != "$CASH" {
                        Button {
                            appState.openStock(tx.symbol)
                        } label: {
                            Text(Self.rowTitle(tx))
                                .appFont(.subheadline.weight(.bold))
                                .foregroundStyle(.brand)
                                .lineLimit(1).minimumScaleFactor(0.7)
                        }
                        .buttonStyle(.plain)
                    } else {
                        Text(Self.rowTitle(tx))
                            .appFont(.subheadline.weight(.bold))
                            .lineLimit(1).minimumScaleFactor(0.7)
                    }
                    Spacer(minLength: 4)
                    Text(Fmt.currency(tx.displayTotalAmount, code: tx.localCurrency))
                        .appFont(.subheadline.weight(.bold))
                        .monospacedDigit()
                        .foregroundStyle(tx.totalAmountColor)
                        .fixedSize(horizontal: true, vertical: false)
                }

                // Row 2: Type & Qty/Price
                HStack(alignment: .center, spacing: 6) {
                    if !tx.symbol.isEmpty {
                        Text(tx.type.uppercased())
                            .appFont(.system(size: 9, weight: .bold))
                            .padding(.horizontal, 4).padding(.vertical, 2)
                            .background(Self.typeColor(tx.type).opacity(0.15), in: Capsule())
                            .foregroundStyle(Self.typeColor(tx.type))
                            .lineLimit(1)
                            .fixedSize()
                    }
                    Spacer(minLength: 4)
                    // Show the qty/price detail for trades and corporate actions,
                    // but keep pure cash rows uncluttered. Dummy or inapplicable
                    // values (qty 0, broker qty=1 placeholders, DRIP cash legs)
                    // read "-"; only price-bearing rows append "@ price".
                    if tx.quantity != 0 || ["spin off", "split", "stock split"].contains(tx.type.lowercased()) {
                        let qDisp = displayQty(for: tx)
                        let pDisp = displayPrice(for: tx)
                        Text(tx.pricePerShare != 0 && pDisp != "-" ? "\(qDisp) @ \(pDisp)" : qDisp)
                            .appFont(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .fixedSize(horizontal: true, vertical: false)
                    }
                }

                // Row 3: Date, Account, Menu
                HStack(spacing: 8) {
                    Text(tx.displayDate)
                        .appFont(.caption2)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: true, vertical: false)
                    
                    Spacer(minLength: 4)
                    
                    Text(tx.account)
                        .appFont(.caption2)
                        .foregroundStyle(.tertiary)
                        .lineLimit(1).minimumScaleFactor(0.7)
                    
                    PopoverMenu(minWidth: 160) {
                        MenuRow(title: "Edit", systemImage: "pencil") { editing = tx }
                        MenuRow(title: "Delete", systemImage: "trash", role: .destructive) { pendingDelete = tx }
                    } label: {
                        Image(systemName: "ellipsis.circle.fill")
                            .appFont(.system(size: 18))
                            .foregroundStyle(.tertiary)
                    }
                }
            }
        }
        .padding(.vertical, 12)
        .padding(.horizontal, 16)
        .card(.standard)
    }

    /// Table selection works on the row id (`Int?`); bridge to a `Set<Int>`.
    private var tableSelection: Binding<Set<Int?>> {
        Binding(
            get: { Set(selection.map { Optional($0) }) },
            set: { selection = Set($0.compactMap { $0 }) }
        )
    }

    /// Outcome of the last IBKR sync — green on success, red on failure, with a
    /// dismiss button. Mirrors the web app's sync feedback banner.
    private func ibkrSyncBanner(_ status: TransactionsViewModel.SyncStatus) -> some View {
        let tint: Color = status.isError ? .down : .up
        return HStack(spacing: 10) {
            Image(systemName: status.isError ? "exclamationmark.circle.fill" : "checkmark.circle.fill")
            Text(status.message).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 8)
            Button { viewModel.ibkrSyncStatus = nil } label: { Image(systemName: "xmark") }
                .buttonStyle(.plain).foregroundStyle(.secondary)
        }
        .appFont(.callout).padding(12).foregroundStyle(tint)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(tint.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
    }

    private func errorBanner(_ message: String) -> some View {
        HStack { Image(systemName: "exclamationmark.triangle.fill"); Text(message); Spacer(); Button("Retry") { reload() } }
            .appFont(.callout).padding(12).foregroundStyle(.down)
            .background(.down.opacity(0.12), in: RoundedRectangle(cornerRadius: 8)).padding(.horizontal, 20).padding(.top, 12)
    }

    /// The outcome of an import ("Imported 12 transactions."). Neutral ink on
    /// the inset ground, not the loss colour: nothing went wrong.
    private func statusBanner(_ message: String) -> some View {
        HStack(spacing: 10) {
            Image(systemName: "info.circle")
            Text(message).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 8)
            Button { viewModel.statusMessage = nil } label: { Image(systemName: "xmark") }
                .buttonStyle(.plain).foregroundStyle(.secondary)
        }
        .appFont(.callout).padding(12).foregroundStyle(Color.ink2)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.inset, in: RoundedRectangle(cornerRadius: 8)).padding(.horizontal, 20).padding(.top, 12)
    }

    // MARK: - Actions

    private var accountSignature: String { appState.selectedAccounts.sorted().joined(separator: ",") }
    private var deleteBinding: Binding<Bool> { Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }) }
    private func reload() { viewModel.reload(accounts: appState.accountsQuery) }
    private func resetFilters() {
        symbolFilter = ""; accountFilter = ""; filterTypes = []; datePreset = .all; showInternalCash = false; showDuplicatesOnly = false
    }
    private func handleSave(_ tx: Transaction) async -> Bool {
        let ok = await viewModel.save(tx); if ok { reload() }; return ok
    }
    private func bulkDelete() {
        let toDelete = viewModel.transactions.filter { $0.id.map { selection.contains($0) } ?? false }
        selection = []
        Task { for tx in toDelete { await viewModel.delete(tx) }; reload() }
    }

    private func exportCSV() {
        let header = "Date,Type,Symbol,Quantity,Price/Share,Commission,Total Amount,Local Currency,Account,Note"
        func esc(_ s: String) -> String { "\"\(s.replacingOccurrences(of: "\"", with: "\"\""))\"" }
        let lines = sorted.map { tx in
            [tx.date, tx.type, tx.symbol, String(tx.quantity), String(tx.pricePerShare), String(tx.commission),
             String(tx.totalAmount), tx.localCurrency, tx.account, tx.note ?? ""].map(esc).joined(separator: ",")
        }
        exportText(([header] + lines).joined(separator: "\n"), filename: "transactions.csv")
    }
}
