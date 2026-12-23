import React from 'react';
import type { FundProxyValuation } from '@/lib/api';
import { formatCalendarDate } from '@/lib/market_time';
import { cn, formatCurrency } from '../../lib/utils';

const CASE_LABEL: Record<string, string> = { bear: 'Bear', base: 'Base', bull: 'Bull' };

const pct = (fraction: number, digits = 1) => `${(fraction * 100).toFixed(digits)}%`;

const Fact: React.FC<{ label: string; value: string; tone?: string }> = ({ label, value, tone }) => (
    <div className="h-full rounded-xl bg-muted px-4 py-3">
        <p className="text-[11px] text-muted-foreground whitespace-nowrap">{label}</p>
        <p className={cn('mt-0.5 text-base font-semibold tabular-nums whitespace-nowrap', tone)}>{value}</p>
    </div>
);

/**
 * How a Thai feeder fund got its value: the ETF it holds, what that ETF is worth
 * in its own currency, and the assumptions behind the three cases.
 *
 * Mirrors `FundProxyCard` in
 * `macos_app/Investa/Features/StockDetail/StockValuationTabView.swift`.
 */
const FundProxyCard: React.FC<{ proxy: FundProxyValuation }> = ({ proxy }) => {
    const etfCurrency = proxy.etf_currency || 'USD';
    const upside = proxy.etf_upside_pct;

    return (
        <div data-testid="fund-proxy-card" className="rounded-2xl border border-border/70 bg-card shadow-xs p-5 sm:p-6 space-y-5">
            <div>
                <p className="section-label">Valued through {proxy.etf_symbol}</p>
                <p className="mt-1 text-lg font-semibold">{proxy.etf_name}</p>
                <p className="mt-1 text-sm text-muted-foreground">
                    This fund holds the ETF, so its value is worked out on the combined earnings of the{' '}
                    {proxy.index_name} companies and applied to the fund&apos;s latest NAV
                    {proxy.nav_date ? ` (${formatCalendarDate(proxy.nav_date)})` : ''}. {proxy.hedging_note}
                </p>
            </div>

            <div className="grid grid-cols-2 md:grid-cols-5 gap-3 items-stretch">
                <Fact label="ETF price" value={proxy.etf_price ? formatCurrency(proxy.etf_price, etfCurrency) : '-'} />
                <Fact label="ETF base value" value={formatCurrency(proxy.etf_value, etfCurrency)} />
                <Fact
                    label="Value vs price"
                    value={upside == null ? '-' : `${upside >= 0 ? '+' : ''}${upside.toFixed(1)}%`}
                    tone={upside == null ? undefined : upside >= 0 ? 'text-up' : 'text-down'}
                />
                <Fact label="Forward P/E" value={proxy.forward_pe ? `${proxy.forward_pe.toFixed(1)}x` : '-'} />
                <Fact label="Return at this price" value={proxy.implied_return == null ? '-' : `${pct(proxy.implied_return)} a year`} />
            </div>

            <div className="overflow-x-auto">
                <table className="w-full text-sm tabular-nums whitespace-nowrap">
                    <thead>
                        <tr className="text-xs text-muted-foreground border-b border-border/60">
                            <th className="py-2 pr-4 text-left font-medium">Case</th>
                            <th className="py-2 px-3 text-right font-medium">ETF value</th>
                            <th className="py-2 px-3 text-right font-medium">Next-year EPS</th>
                            <th className="py-2 px-3 text-right font-medium">Growth, yrs 2–5</th>
                            <th className="py-2 px-3 text-right font-medium">Long-run growth</th>
                            <th className="py-2 px-3 text-right font-medium">Required return</th>
                        </tr>
                    </thead>
                    <tbody>
                        {proxy.scenarios.map((s) => (
                            <tr key={s.name} className="border-b border-border/40 last:border-0">
                                <td className="py-2 pr-4 font-medium">{CASE_LABEL[s.name] ?? s.name}</td>
                                <td className="py-2 px-3 text-right font-semibold">{formatCurrency(s.etf_value, etfCurrency)}</td>
                                <td className="py-2 px-3 text-right">{formatCurrency(s.next_year_eps, etfCurrency)}</td>
                                <td className="py-2 px-3 text-right">{pct(s.growth)}</td>
                                <td className="py-2 px-3 text-right">{pct(s.terminal_growth)}</td>
                                <td className="py-2 px-3 text-right">{pct(s.required_return)}</td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>

            <p className="text-xs text-muted-foreground">
                Earnings forecasts from {formatCalendarDate(proxy.assumptions_as_of)}. {proxy.assumptions_source} One
                point more or less in the required return moves the value by about 14% to 27%. The Thai fund&apos;s own
                fee, hedging costs and future baht moves are not included.
            </p>
        </div>
    );
};

export default FundProxyCard;
