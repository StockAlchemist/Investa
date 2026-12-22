'use client';
import React, { useMemo } from 'react';
import { Transaction } from '../../lib/api';
import { cn, CURRENCY_SYMBOLS } from '../../lib/utils';
import { CurrencyFlow, summarizeTransactions } from './txSummary';

interface TxKpiStripProps {
    transactions: Transaction[];
    /** The selected display currency. It only decides which currency comes first. */
    preferredCurrency?: string;
}

function formatAmount(value: number, currency: string): string {
    const abs = Math.abs(value);
    const symbol = CURRENCY_SYMBOLS[currency] ?? '';
    if (abs >= 1_000_000) return `${symbol}${(abs / 1_000_000).toFixed(2)}M`;
    if (abs >= 10_000)    return `${symbol}${(abs / 1_000).toFixed(1)}K`;
    return symbol + abs.toLocaleString('en-US', { maximumFractionDigits: abs >= 100 ? 0 : 2 });
}

/**
 * Transactions summary: what the cash did in each currency, then what the
 * transactions were (mirrors Features/Transactions/TxKpiStrip.swift).
 */
export default function TxKpiStrip({ transactions, preferredCurrency }: TxKpiStripProps) {
    const { counts, flows } = useMemo(
        () => summarizeTransactions(transactions, preferredCurrency),
        [transactions, preferredCurrency],
    );
    const n = (value: number) => value.toLocaleString('en-US');

    const groups = [
        { label: 'Trades', value: counts.buy + counts.sell, detail: `${n(counts.buy)} buys · ${n(counts.sell)} sells` },
        { label: 'Income', value: counts.dividend + counts.interest, detail: `${n(counts.dividend)} div · ${n(counts.interest)} int` },
        { label: 'Cash', value: counts.deposit + counts.withdrawal, detail: `${n(counts.deposit)} in · ${n(counts.withdrawal)} out` },
        { label: 'Other', value: counts.other, detail: 'Tax, fees, transfers' },
    ];

    return (
        <div className="metric-card p-4" data-testid="tx-summary">
            {flows.length > 0 && (
                <div className="grid gap-x-10 gap-y-4 sm:grid-cols-[repeat(auto-fit,minmax(17rem,1fr))] pb-4 mb-3 border-b border-border">
                    {flows.map(flow => <Flow key={flow.currency} flow={flow} />)}
                </div>
            )}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-x-6 sm:gap-x-10 gap-y-3">
                {groups.map(group => (
                    <div key={group.label} className="min-w-0 whitespace-nowrap">
                        <div className="flex items-baseline justify-between gap-2 text-sm">
                            <span className="text-ink-2">{group.label}</span>
                            <span className="font-semibold tabular-nums text-foreground">{n(group.value)}</span>
                        </div>
                        <div className="text-[11px] text-muted-foreground tabular-nums">{group.detail}</div>
                    </div>
                ))}
            </div>
        </div>
    );
}

/** One currency: the net, how in and out compare, and what fees and tax cost. */
function Flow({ flow }: { flow: CurrencyFlow }) {
    const { currency, inflow, outflow, net } = flow;
    const moved = inflow + outflow;
    const money = (value: number) => formatAmount(value, currency);

    return (
        <div className="min-w-0 max-w-2xl whitespace-nowrap" data-testid={`tx-flow-${currency}`}>
            <div className="flex items-baseline justify-between gap-3">
                <span className="text-sm text-ink-2">{currency} net cash flow</span>
                <span className={cn(
                    'text-xl font-semibold tabular-nums leading-none',
                    net >= 0 ? 'text-up' : 'text-down',
                )}>
                    {net >= 0 ? '+' : '−'}{money(net)}
                </span>
            </div>
            {moved > 0 && (
                <div className="flex gap-0.5 h-1.5 mt-2.5 mb-1.5" aria-hidden="true">
                    {inflow > 0 && <span className="rounded-full bg-up min-w-1" style={{ flex: inflow / moved }} />}
                    {outflow > 0 && <span className="rounded-full bg-muted-foreground/35 min-w-1" style={{ flex: outflow / moved }} />}
                </div>
            )}
            <Pair left={<Figure label="In" value={money(inflow)} />} right={<Figure label="Out" value={money(outflow)} />} />
            {(flow.fees > 0.001 || flow.tax > 0.001) && (
                <Pair
                    left={<Figure label="Fees" value={money(flow.fees)} />}
                    right={<Figure label="Tax" value={money(flow.tax)} />}
                />
            )}
        </div>
    );
}

function Pair({ left, right }: { left: React.ReactNode; right: React.ReactNode }) {
    return <div className="flex items-baseline justify-between gap-3 mt-1">{left}{right}</div>;
}

function Figure({ label, value }: { label: string; value: string }) {
    return (
        <span className="text-sm">
            <span className="text-muted-foreground">{label}</span>{' '}
            <span className="font-medium tabular-nums text-foreground">{value}</span>
        </span>
    );
}
