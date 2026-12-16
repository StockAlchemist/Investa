import { describe, expect, it } from 'vitest';
import { fundIssuerLogo, isTalisFund } from '@/lib/fund_house';

describe('isTalisFund', () => {
    it('matches the Talis funds Investa prices', () => {
        expect(isTalisFund('TLUS500RMF')).toBe(true);
        expect(isTalisFund('tlus500rmf')).toBe(true);
    });

    it('matches other Talis tax-saving fund codes', () => {
        expect(isTalisFund('TLUSNDQRMF')).toBe(true);
        expect(isTalisFund('TLGLOBALSSF')).toBe(true);
    });

    it('leaves US tickers that start with TL alone', () => {
        for (const ticker of ['TLT', 'TLRY', 'TLK', 'TLS', 'TLRMF']) {
            expect(isTalisFund(ticker)).toBe(false);
        }
    });

    it('leaves other fund houses alone', () => {
        for (const code of ['SCBRMS&P500', 'ES-GQG', 'SCBRM1']) {
            expect(isTalisFund(code)).toBe(false);
        }
    });
});

describe('fundIssuerLogo', () => {
    it('maps the LSE Nasdaq-100 ETFs to their issuers', () => {
        expect(fundIssuerLogo('XNAS.L')?.alt).toBe('Xtrackers');
        expect(fundIssuerLogo('eqqs.l')?.alt).toBe('Invesco');
    });

    it('leaves other symbols, including look-alikes, to the usual lookup', () => {
        for (const symbol of ['XNAS', 'EQQS', 'EQQQ.L', 'QQQ', 'XNAS.DE', '']) {
            expect(fundIssuerLogo(symbol)).toBeNull();
        }
    });
});
