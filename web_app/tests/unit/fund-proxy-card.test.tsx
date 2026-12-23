import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { ValuationTab } from '@/components/stock-detail/tabs/ValuationTab';

const iv = {
    current_price: 12,
    average_intrinsic_value: 11.8,
    margin_of_safety_pct: -1.7,
    range: { bear: 8.2, bull: 15.8 },
    valuation_status: 'index_model',
    models: {},
    fund_proxy: {
        fund_code: 'TLUSNDQRMF',
        fund_name: 'Talis US Nasdaq-100 RMF',
        etf_symbol: 'QQQM',
        etf_name: 'Invesco NASDAQ 100 ETF',
        etf_currency: 'USD',
        index_name: 'Nasdaq-100',
        etf_price: 275,
        etf_value: 245.7,
        etf_upside_pct: -10.7,
        forward_pe: 20.7,
        implied_return: 0.09,
        hedging: 'unhedged',
        hedging_note: 'Not hedged.',
        nav_date: '2026-12-18',
        assumptions_as_of: '2026-12-23',
        assumptions_stale: false,
        assumptions_source: 'Bull is analyst consensus.',
        scenarios: [
            { name: 'bear', next_year_eps: 12.03, growth: 0.07, terminal_growth: 0.04, required_return: 0.1, etf_value: 171.04 },
            { name: 'base', next_year_eps: 13.3, growth: 0.1, terminal_growth: 0.045, required_return: 0.095, etf_value: 245.7 },
        ],
    },
};

const renderTab = (extra: Record<string, unknown> = {}) =>
    render(<ValuationTab symbol="TLUSNDQRMF" intrinsicValue={{ ...iv, ...extra }} fundamentals={{}} currency="THB" fxRate={1} />);

describe('ValuationTab for a Thai feeder fund', () => {
    it('values the fund in baht and explains it through the ETF in dollars', () => {
        renderTab();
        expect(screen.getByText('Implied Fund Value')).toBeTruthy();
        expect(screen.getByText('฿11.80')).toBeTruthy();
        expect(screen.getByText('Valued through QQQM')).toBeTruthy();
        expect(screen.getByText('$275.00')).toBeTruthy();
        expect(screen.getByText('9.0% a year')).toBeTruthy();
        expect(screen.getByText('$171.04')).toBeTruthy();
        expect(screen.getByText(/18 Dec 2026/)).toBeTruthy();
    });

    it('leaves out the single-company models', () => {
        renderTab();
        expect(screen.queryByText(/Best-Fit/)).toBeNull();
    });

    it('shows why a value could not be produced', () => {
        renderTab({ average_intrinsic_value: null, margin_of_safety_pct: undefined, range: undefined, valuation_status: 'no_model', valuation_note: 'No published NAV is available.' });
        expect(screen.getByText('Not valued')).toBeTruthy();
        expect(screen.getByText('No published NAV is available.')).toBeTruthy();
    });
});
