import SwiftUI

/// Loads a company logo by trying several sources in order and caching the
/// result. Falls back to nil (→ monogram) only when every source fails.
@MainActor
@Observable
final class LogoLoader {
    var image: PlatformImage?
    var resolved = false

    @ObservationIgnored private static var cache: [String: PlatformImage] = [:]
    @ObservationIgnored private static var misses: Set<String> = []

    func load(symbol: String, sources: [URL]) async {
        if let cached = Self.cache[symbol] { image = cached; resolved = true; return }
        if Self.misses.contains(symbol) { resolved = true; return }
        for url in sources {
            guard let (data, response) = try? await URLSession.shared.data(from: url) else { continue }
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else { continue }
            // Reject tiny / empty placeholder responses.
            if let img = PlatformImage.decode(data), img.size.width >= 8, img.size.height >= 8 {
                Self.cache[symbol] = img
                image = img; resolved = true
                return
            }
        }
        Self.misses.insert(symbol)
        resolved = true
    }
}

/// Stock/company logo, mirroring the web `StockIcon`. Prefers Clearbit for the
/// (many) tickers FMP gets wrong, falling back to FMP, a favicon, then a
/// colored monogram of the first letter.
struct StockIcon: View {
    let symbol: String
    var size: CGFloat = 18
    /// Grows the tile with the reader's Dynamic Type setting. On for icons that
    /// sit beside body-sized text in a list row — at an accessibility size a
    /// fixed 20pt logo next to a 24pt ticker reads as a stray dot rather than as
    /// the company's mark. Off by default, because the icons drawn into a
    /// geometry-sized frame (donut ring labels, treemap tiles) must stay keyed
    /// to that frame and not to the type size.
    var scalesWithText: Bool = false
    @State private var loader = LogoLoader()
    @ScaledMetric(relativeTo: .body) private var typeScale: CGFloat = 1

    /// Capped: past about 1.8× the tile stops being an icon beside a row and
    /// starts being the row.
    private var side: CGFloat { scalesWithText ? size * min(typeScale, 1.8) : size }

    // Ticker → brand domain. Used both for Clearbit (accurate logos) and the
    // favicon fallback. Covers the large/mid caps FMP commonly mis-serves.
    private static let brandDomains: [String: String] = [
        "AAPL": "apple.com", "MSFT": "microsoft.com", "GOOG": "google.com", "GOOGL": "google.com",
        "AMZN": "amazon.com", "META": "meta.com", "NVDA": "nvidia.com", "TSLA": "tesla.com",
        "NFLX": "netflix.com", "AMD": "amd.com", "INTC": "intel.com", "IBM": "ibm.com",
        "ORCL": "oracle.com", "CRM": "salesforce.com", "ADBE": "adobe.com", "CSCO": "cisco.com",
        "QCOM": "qualcomm.com", "TXN": "ti.com", "AVGO": "broadcom.com", "AMAT": "appliedmaterials.com",
        "MU": "micron.com", "NOW": "servicenow.com", "UBER": "uber.com", "ABNB": "airbnb.com",
        "PYPL": "paypal.com", "SQ": "block.xyz", "SHOP": "shopify.com", "SNOW": "snowflake.com",
        "PLTR": "palantir.com", "DDOG": "datadoghq.com", "NET": "cloudflare.com", "CRWD": "crowdstrike.com",
        "ZM": "zoom.us", "DOCU": "docusign.com", "TWLO": "twilio.com", "ROKU": "roku.com",
        "SPOT": "spotify.com", "PINS": "pinterest.com", "SNAP": "snap.com", "DIS": "disney.com",
        "CMCSA": "comcast.com", "T": "att.com", "VZ": "verizon.com", "TMUS": "t-mobile.com",
        "KO": "coca-cola.com", "PEP": "pepsi.com", "MCD": "mcdonalds.com", "SBUX": "starbucks.com",
        "NKE": "nike.com", "WMT": "walmart.com", "COST": "costco.com", "TGT": "target.com",
        "HD": "homedepot.com", "LOW": "lowes.com", "JPM": "jpmorganchase.com", "BAC": "bankofamerica.com",
        "WFC": "wellsfargo.com", "GS": "goldmansachs.com", "MS": "morganstanley.com", "V": "visa.com",
        "MA": "mastercard.com", "AXP": "americanexpress.com", "BRK.B": "berkshirehathaway.com",
        "BRK.A": "berkshirehathaway.com", "JNJ": "jnj.com", "PFE": "pfizer.com", "MRK": "merck.com",
        "ABBV": "abbvie.com", "LLY": "lilly.com", "UNH": "unitedhealthgroup.com", "TMO": "thermofisher.com",
        "XOM": "exxonmobil.com", "CVX": "chevron.com", "BA": "boeing.com", "CAT": "caterpillar.com",
        "GE": "ge.com", "F": "ford.com", "GM": "gm.com", "PG": "pg.com", "UPS": "ups.com",
        "FDX": "fedex.com", "DE": "deere.com", "MMM": "3m.com", "HON": "honeywell.com",
        "LMT": "lockheedmartin.com", "RTX": "rtx.com", "SPGI": "spglobal.com", "BLK": "blackrock.com",
        "C": "citigroup.com", "SCHW": "schwab.com", "COIN": "coinbase.com", "HOOD": "robinhood.com",
        "ASML": "asml.com", "TSM": "tsmc.com", "SAP": "sap.com", "TM": "toyota.com",
    ]

    private var isCash: Bool {
        let u = symbol.uppercased()
        return u == "$CASH" || u.contains("CASH") || symbol.contains("฿")
    }

    private var sources: [URL] {
        let s = symbol.trimmingCharacters(in: .whitespaces)
        guard !s.isEmpty else { return [] }
        var urls: [URL] = []
        if let domain = Self.brandDomains[s.uppercased()] {
            // Clearbit logos are accurate for mapped tickers; try first.
            if let u = URL(string: "https://logo.clearbit.com/\(domain)") { urls.append(u) }
            if let u = URL(string: "https://financialmodelingprep.com/image-stock/\(s).png") { urls.append(u) }
            if let u = URL(string: "https://www.google.com/s2/favicons?domain=\(domain)&sz=128") { urls.append(u) }
        } else {
            if let u = URL(string: "https://financialmodelingprep.com/image-stock/\(s).png") { urls.append(u) }
        }
        return urls
    }

    var body: some View {
        Group {
            if isCash {
                cashMonogram
            } else if let localImg = PlatformImage(named: symbol.lowercased()) {
                logoTile(Image(platformImage: localImg))
            } else if symbol.uppercased().hasPrefix("ES-"), let localImg = PlatformImage(named: "es-logo") {
                logoTile(Image(platformImage: localImg), bgColor: Color(red: 237/255, green: 28/255, blue: 36/255))
            } else if FundHouse.isTalis(symbol), let localImg = PlatformImage(named: "talis-logo") {
                logoTile(Image(platformImage: localImg))
            } else if let asset = FundHouse.issuerLogo(symbol), let localImg = PlatformImage(named: asset) {
                logoTile(Image(platformImage: localImg))
            } else if let logo = loader.image {
                logoTile(Image(platformImage: logo))
            } else if loader.resolved {
                if symbol.uppercased().hasPrefix("SCB"), let localImg = PlatformImage(named: "scb-logo") {
                    logoTile(Image(platformImage: localImg), bgColor: Color(red: 78/255, green: 42/255, blue: 132/255))
                } else {
                    monogram
                }
            } else {
                RoundedRectangle(cornerRadius: side * 0.22).fill(.gray.opacity(0.15))
            }
        }
        .frame(width: side, height: side)
        .clipShape(RoundedRectangle(cornerRadius: side * 0.22))
        .task(id: symbol) {
            if !isCash && !FundHouse.isTalis(symbol) && FundHouse.issuerLogo(symbol) == nil && PlatformImage(named: symbol.lowercased()) == nil {
                await loader.load(symbol: symbol, sources: sources)
            }
        }
    }

    /// A logo on a white tile. The interior padding keeps full-bleed logos (e.g.
    /// the bundled Apple mark, which touches every edge) clear of the rounded
    /// corners, so they no longer look cropped. White fills the whole frame so
    /// the corners stay clean regardless of the logo's own margins.
    private func logoTile(_ image: Image, bgColor: Color = .white) -> some View {
        image
            .resizable()
            .aspectRatio(contentMode: .fit)
            .padding(side * 0.16)
            .frame(width: side, height: side)
            .background(bgColor)
    }

    private var monogram: some View {
        let palette: [Color] = [.down, .warn, .warn, .up, .dataTeal, .dataTeal, .dataTeal, .brand, .brand, .plum, .plum, .ochre]
        let color = palette[abs(hash(symbol)) % palette.count]
        return color.overlay(
            Text(symbol.prefix(1).uppercased())
                .appFont(.system(size: side * 0.5, weight: .bold)).foregroundStyle(Color.chartTileInk))
    }

    private var cashMonogram: some View {
        let sym = symbol.contains("฿") || symbol.uppercased().contains("THB") ? "฿" : "$"
        return Color.gray.opacity(0.2).overlay(
            Text(sym).appFont(.system(size: side * 0.55, weight: .bold)).foregroundStyle(.primary))
    }

    private func hash(_ s: String) -> Int {
        var h = 0
        for scalar in s.unicodeScalars { h = Int(scalar.value) &+ ((h &<< 5) &- h) }
        return h
    }
}

/// Which fund house a Thai mutual-fund code belongs to, for its logo. Mirrors
/// web_app/lib/fund_house.ts: Talis codes start with "TL", but so do US tickers
/// such as TLT, so a Talis code is one Investa reads Talis NAVs for
/// (src/fund_nav_sync.TALIS_FUND_CODES), or a long "TL" code ending in a Thai
/// tax-fund suffix (RMF, SSF, SSFX, ESG, ESGX).
enum FundHouse {
    static let talisFundCodes: Set<String> = ["TLUS500RMF"]

    static func isTalis(_ symbol: String) -> Bool {
        let code = symbol.trimmingCharacters(in: .whitespaces).uppercased()
        if talisFundCodes.contains(code) { return true }
        return code.range(of: "^TL[A-Z0-9]{2,}(RMF|SSFX|SSF|ESGX|ESG)$", options: .regularExpression) != nil
    }

    /// Exchange-listed funds FMP has no logo for, or the wrong one, mapped to
    /// the asset of their issuer's mark. Keyed by the exact symbol, since a
    /// prefix rule would catch unrelated tickers. Mirrors fundIssuerLogo in
    /// web_app/lib/fund_house.ts.
    static let issuerLogos: [String: String] = [
        "XNAS.L": "xtrackers-logo",  // Xtrackers NASDAQ 100 UCITS ETF 1C (DWS)
        "EQQS.L": "invesco-logo",    // Invesco NASDAQ-100 Swap UCITS ETF Acc
    ]

    static func issuerLogo(_ symbol: String) -> String? {
        issuerLogos[symbol.trimmingCharacters(in: .whitespaces).uppercased()]
    }
}
