import { describe, expect, it } from 'vitest';
import { summarizeTransactions } from '../../components/transactions/txSummary';
import type { Transaction } from '../../lib/api';

const tx = (Type: string, amount: number, currency = 'USD', Commission = 0) =>
    ({ Type, 'Total Amount': amount, 'Local Currency': currency, Commission }) as Transaction;

describe('summarizeTransactions', () => {
    it('groups every transaction, so the groups add up to the total', () => {
        const { counts } = summarizeTransactions([
            tx('Buy', -100), tx('Sell', 50), tx('Dividend', 5), tx('Interest', 1), tx('Deposit', 200),
            tx('Withdrawal', -20), tx('Tax', -1), tx('Fees', -2), tx('Transfer', 10), tx('Split', 0),
        ]);
        expect(counts.other).toBe(4);
        const { total, ...groups } = counts;
        expect(Object.values(groups).reduce((a, b) => a + b, 0)).toBe(total);
    });

    it('nets cash per currency, leaving trades and transfers out', () => {
        const { flows } = summarizeTransactions([
            tx('Deposit', 1000), tx('Buy', -900, 'USD', 3), tx('Tax', -10), tx('Fees', -5),
            tx('Transfer', 400, 'THB'), tx('Withdrawal', -70, 'THB'), tx('Buy', -5, 'EUR'),
        ], 'thb');
        expect(flows.map(f => f.currency)).toEqual(['THB', 'USD']);
        expect(flows[0]).toMatchObject({ inflow: 0, outflow: 70, net: -70 });
        expect(flows[1]).toMatchObject({ inflow: 1000, outflow: 15, net: 985, fees: 8, tax: 10 });
    });
});
