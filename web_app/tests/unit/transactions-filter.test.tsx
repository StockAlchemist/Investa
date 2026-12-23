import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, renderHook } from '@testing-library/react';
import { useTransactionsFilter } from '@/components/transactions/hooks/useTransactionsFilter';
import type { Transaction } from '@/lib/api';

const tx = (over: Partial<Transaction>): Transaction => ({
    Date: '2026-08-05',
    Account: 'IBKR',
    Symbol: 'AAPL',
    Type: 'Buy',
    Quantity: 10,
    'Price/Share': 200,
    Commission: 1,
    'Total Amount': 2001,
    'Local Currency': 'USD',
    ...over,
});

const BOOK: Transaction[] = [
    tx({ id: 1 }),
    // The leg the backend writes beside the buy.
    tx({ id: 2, Symbol: '$CASH', Type: 'Withdrawal', Quantity: 2001, Note: 'Auto-cash for Buy AAPL' }),
    // A deposit the reader entered: cash, but not internal.
    tx({ id: 3, Symbol: '$CASH', Type: 'Deposit', Quantity: 5000, Note: 'Salary' }),
];

function stubViewport(phone: boolean) {
    vi.stubGlobal('matchMedia', (query: string) => ({
        matches: phone,
        media: query,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
    }));
}

afterEach(() => { vi.unstubAllGlobals(); });

describe('useTransactionsFilter', () => {
    it('hides auto-generated cash legs until "Internal cash" is on', () => {
        const { result } = renderHook(() => useTransactionsFilter({ transactions: BOOK }));
        expect(result.current.filteredTransactions.map(t => t.id)).toEqual([1, 3]);
        expect(result.current.hasActiveFilters).toBe(false);

        act(() => result.current.setShowInternalCash(true));
        expect(result.current.filteredTransactions.map(t => t.id)).toEqual([1, 2, 3]);
        expect(result.current.hasActiveFilters).toBe(true);

        act(() => result.current.resetFilters());
        expect(result.current.filteredTransactions.map(t => t.id)).toEqual([1, 3]);
    });

    it('opens in cards on a phone and in the table on a wider screen', () => {
        stubViewport(true);
        const phone = renderHook(() => useTransactionsFilter({ transactions: BOOK }));
        expect(phone.result.current.viewMode).toBe('cards');

        stubViewport(false);
        const desktop = renderHook(() => useTransactionsFilter({ transactions: BOOK }));
        expect(desktop.result.current.viewMode).toBe('table');
    });

    it('keeps the view the reader picked', () => {
        stubViewport(true);
        const { result } = renderHook(() => useTransactionsFilter({ transactions: BOOK }));
        act(() => result.current.setViewMode('table'));
        expect(result.current.viewMode).toBe('table');
    });
});
