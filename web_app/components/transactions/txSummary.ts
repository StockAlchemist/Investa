import { Transaction } from '../../lib/api';

/** Cash moved in one currency. Currencies are never combined: a transaction carries no FX rate. */
export interface CurrencyFlow {
    currency: string;
    /** Every transaction in the currency, trades included; orders the currencies. */
    count: number;
    inflow: number;
    outflow: number;
    fees: number;
    tax: number;
    net: number;
}

export interface TxCounts {
    total: number;
    buy: number;
    sell: number;
    dividend: number;
    interest: number;
    deposit: number;
    withdrawal: number;
    /** Everything else (tax, fees, transfers, splits), so the groups add up to `total`. */
    other: number;
}

/**
 * The figures behind the Transactions summary card
 * (mirrors `TxSummary` in macos_app/Investa/Features/Transactions/TxKpiStrip.swift).
 */
export function summarizeTransactions(transactions: Transaction[], preferredCurrency?: string) {
    const counts: TxCounts = {
        total: 0, buy: 0, sell: 0, dividend: 0, interest: 0, deposit: 0, withdrawal: 0, other: 0,
    };
    const byCurrency = new Map<string, CurrencyFlow>();

    for (const tx of transactions) {
        counts.total += 1;
        const type = (tx.Type || '').toLowerCase();
        const currency = (tx['Local Currency'] || 'USD').toUpperCase();
        const amount = Math.abs(tx['Total Amount'] || 0);
        const commission = Math.abs(tx.Commission || 0);

        let flow = byCurrency.get(currency);
        if (!flow) {
            flow = { currency, count: 0, inflow: 0, outflow: 0, fees: 0, tax: 0, net: 0 };
            byCurrency.set(currency, flow);
        }
        flow.count += 1;

        // Cash flow counts only non-trade money movements; a buy or sell
        // cancels against its own cash leg.
        switch (type) {
            case 'buy': counts.buy += 1; break;
            case 'sell': counts.sell += 1; break;
            case 'dividend': counts.dividend += 1; flow.inflow += amount; break;
            case 'interest': counts.interest += 1; flow.inflow += amount; break;
            case 'deposit': counts.deposit += 1; flow.inflow += amount; break;
            case 'withdrawal': counts.withdrawal += 1; flow.outflow += amount; break;
            case 'tax': counts.other += 1; flow.tax += amount; flow.outflow += amount; break;
            case 'fees': counts.other += 1; flow.fees += amount; flow.outflow += amount; break;
            default: counts.other += 1;
        }
        if (type !== 'fees') flow.fees += commission;
    }

    const preferred = preferredCurrency?.toUpperCase();
    const flows = Array.from(byCurrency.values())
        .map(f => ({ ...f, net: f.inflow - f.outflow }))
        // A currency that only appears in trades has no cash flow to show.
        .filter(f => f.inflow > 0.001 || f.outflow > 0.001 || f.fees > 0.001 || f.tax > 0.001)
        .sort((a, b) =>
            Number(b.currency === preferred) - Number(a.currency === preferred) || b.count - a.count);

    return { counts, flows };
}
