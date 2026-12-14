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
