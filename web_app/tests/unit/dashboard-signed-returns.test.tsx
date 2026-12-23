import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import Dashboard from '@/components/Dashboard';
import { formatHoldingValue } from '@/components/holdings/holdingsUtils';
import type { PortfolioSummary } from '@/lib/api';

/**
 * A gain, loss or return travels with its sign; a level does not.
 *
 * The Total TWR tile used to print the magnitude alone, so a loss read as
 * `12.30%` in red beside a hero strip that signed the same number.
 */
const summary = (metrics: Record<string, number | null>) =>
    ({ metrics } as unknown as PortfolioSummary);

function tile(title: string): HTMLElement {
    const card = screen.getByText(title, { selector: 'p' }).closest('.card-standard, .metric-card');
    if (!card) throw new Error(`no tile titled ${title}`);
    return card as HTMLElement;
}

describe('dashboard return tiles', () => {
    it('keeps the minus on a negative Total TWR and its annualised sub-value', () => {
        render(
            <Dashboard
                summary={summary({ cumulative_twr: -12.3, annualized_twr: -4.5, portfolio_mwr: 3.2, ytd_return: 1234.5 })}
                currency="USD"
                visibleItems={['annualTWR', 'mwr', 'ytdReturn']}
            />,
        );
        expect(tile('Total TWR')).toHaveTextContent('-12.30%');
        expect(tile('Total TWR')).toHaveTextContent('-4.50% p.a.');
        expect(tile('IRR (MWR)')).toHaveTextContent('+3.20%');
        expect(tile('YTD Return')).toHaveTextContent('+1,234.50%');
    });

    it('prints a dash, in neutral ink, for a return it does not have', () => {
        render(
            <Dashboard
                summary={summary({ cumulative_twr: null, portfolio_mwr: null })}
                currency="USD"
                visibleItems={['annualTWR', 'mwr']}
            />,
        );
        expect(tile('Total TWR')).toHaveTextContent('—');
        expect(tile('Total TWR').querySelector('.text-down')).toBeNull();
    });
});

describe('formatHoldingValue', () => {
    it('signs a change and leaves a level unsigned', () => {
        expect(formatHoldingValue(1.5, 'Day Chg %', 'USD')).toBe('+1.50%');
        expect(formatHoldingValue(-3, 'Total Ret %', 'USD')).toBe('-3.00%');
        expect(formatHoldingValue(7.25, 'IRR (%)', 'USD')).toBe('+7.25%');
        expect(formatHoldingValue(2.1, 'Yield (Mkt) %', 'USD')).toBe('2.10%');
        expect(formatHoldingValue(12.5, '% of Total', 'USD')).toBe('12.50%');
    });

    it('prints an em dash for a missing value', () => {
        expect(formatHoldingValue(null, 'Day Chg %', 'USD')).toBe('—');
    });
});
