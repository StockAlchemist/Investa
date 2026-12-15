/**
 * Which fund house a Thai mutual-fund code belongs to, for its logo.
 *
 * Talis Asset Management's codes start with "TL", but so do US tickers such
 * as TLT, so the prefix alone is not enough. A Talis code is one of the codes
 * Investa reads Talis NAVs for (src/fund_nav_sync.TALIS_FUND_CODES), or a
 * "TL" code long enough not to be a US ticker that ends in a Thai tax-fund
 * suffix (RMF, SSF, SSFX, ESG, ESGX), e.g. TLUSNDQRMF.
 */
const TALIS_FUND_CODES = new Set(['TLUS500RMF']);
const TALIS_TAX_FUND = /^TL[A-Z0-9]{2,}(RMF|SSFX|SSF|ESGX|ESG)$/;

export function isTalisFund(symbol: string): boolean {
    const code = symbol.trim().toUpperCase();
    return TALIS_FUND_CODES.has(code) || TALIS_TAX_FUND.test(code);
}

/**
 * Exchange-listed funds that FMP has no logo for, or the wrong one, mapped to
 * their issuer's mark. Keyed by the exact symbol: a prefix rule would catch
 * unrelated tickers. Mirrored by FundHouse.issuerLogos in
 * macos_app/Investa/Views/StockIcon.swift.
 */
export interface FundIssuerLogo {
    src: string;
    alt: string;
}

const FUND_ISSUER_LOGOS: Record<string, FundIssuerLogo> = {
    // Xtrackers NASDAQ 100 UCITS ETF 1C (DWS), LSE
    'XNAS.L': { src: '/xtrackers-logo.png', alt: 'Xtrackers' },
    // Invesco NASDAQ-100 Swap UCITS ETF Acc, LSE
    'EQQS.L': { src: '/invesco-logo.png', alt: 'Invesco' },
};

export function fundIssuerLogo(symbol: string): FundIssuerLogo | null {
    return FUND_ISSUER_LOGOS[symbol.trim().toUpperCase()] ?? null;
}
