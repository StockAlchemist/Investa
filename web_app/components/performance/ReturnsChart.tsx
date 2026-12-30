'use client';
import React, { useState } from 'react';
import { Minus, Plus } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Cell } from 'recharts';
import { AssetChangeData } from '../../lib/api';
import { formatCurrency, cn } from '../../lib/utils';
import { formatCalendarDayMonth, formatCalendarMonthYear, returnPeriodTitle } from '../../lib/market_time';

interface ReturnsChartProps {
    data: AssetChangeData | null;
    currency: string;
}

type PeriodKey = 'Y' | 'M' | 'W' | 'D';
type ViewMode = 'percent' | 'value';

const PERIODS: { key: PeriodKey; label: string; defaultCount: number }[] = [
    { key: 'Y', label: 'Annual',  defaultCount: 10 },
    { key: 'M', label: 'Monthly', defaultCount: 12 },
    { key: 'W', label: 'Weekly',  defaultCount: 12 },
    { key: 'D', label: 'Daily',   defaultCount: 30 },
];

const getBarColor = (name: string, index: number) => {
    const palette = ["var(--chart-loss)", "var(--chart-teal)", "var(--chart-ochre)", "var(--chart-plum)", "var(--chart-loss)", "var(--chart-gain)"];
    const n = name.toLowerCase();
    if (n.includes('portfolio')) return "var(--chart-loss)";
    if (n.includes('s&p 500') || n.includes('500')) return "var(--chart-teal)";
    if (n.includes('dow')) return "var(--chart-ochre)";
    if (n.includes('nasdaq')) return "var(--chart-plum)";
    if (n.includes('russell')) return "var(--chart-loss)";
    return palette[index % palette.length];
};

export default function ReturnsChart({ data, currency }: ReturnsChartProps) {
    const [period, setPeriod] = useState<PeriodKey>('M');
    const [viewMode, setViewMode] = useState<ViewMode>('percent');
    const config = PERIODS.find(p => p.key === period)!;
    const [numPeriods, setNumPeriods] = useState<number>(config.defaultCount);

    // Reset numPeriods when switching period (keeps a sensible default per scale).
    const handlePeriodChange = (k: PeriodKey) => {
        setPeriod(k);
        const next = PERIODS.find(p => p.key === k)!;
        setNumPeriods(next.defaultCount);
    };

    const periodData = (data && data[period]) || [];
    const displayData = periodData.slice(-numPeriods);

    const dataKey = `${period}-Return`;
    const targetSuffix = viewMode === 'percent' ? dataKey : dataKey.replace('Return', 'Value');

    let keysToPlot: string[] = [];
    if (displayData.length > 0) {
        const sample = displayData[displayData.length - 1];
        Object.keys(sample).forEach(k => {
            if (k.endsWith(targetSuffix)) keysToPlot.push(k);
        });
    }
    if (viewMode === 'value') {
        keysToPlot = keysToPlot.filter(k => k.startsWith('Portfolio'));
    }
    keysToPlot.sort((a, b) => {
        if (a.startsWith('Portfolio')) return -1;
        if (b.startsWith('Portfolio')) return 1;
        return a.localeCompare(b);
    });

    const formatValue = (v: number) =>
        viewMode === 'percent' ? `${v.toFixed(2)}%` : formatCurrency(v, currency);

    return (
        <div className="metric-card p-5 relative overflow-hidden">

            <div className="flex items-center justify-between gap-2 mb-4 flex-wrap">
                <h3 className="section-label shrink-0">Returns</h3>

                <div className="flex items-center gap-1.5 flex-wrap">
                    {/* Period toggle */}
                    <div role="radiogroup" aria-label="Returns period" className="segmented h-8">
                        {PERIODS.map(p => (
                            <button
                                key={p.key}
                                type="button"
                                role="radio"
                                aria-checked={period === p.key}
                                onClick={() => handlePeriodChange(p.key)}
                                className="text-xs whitespace-nowrap"
                            >
                                <span className="sm:hidden">{p.key}</span>
                                <span className="hidden sm:inline">{p.label}</span>
                            </button>
                        ))}
                    </div>

                    {/* Period count stepper */}
                    <div className="inline-flex items-center rounded-lg bg-secondary p-0.5 gap-0">
                        <button
                            onClick={() => setNumPeriods(n => Math.max(1, n - 1))}
                            className="tap-target relative p-1 rounded-md text-muted-foreground hover:text-foreground hover:bg-background/60 transition-colors"
                            aria-label="Decrease periods"
                        >
                            <Minus className="w-3 h-3" />
                        </button>
                        <span className="w-7 text-center text-xs font-semibold tabular-nums text-foreground select-none">
                            {numPeriods}
                        </span>
                        <button
                            onClick={() => setNumPeriods(n => Math.min(200, n + 1))}
                            className="tap-target relative p-1 rounded-md text-muted-foreground hover:text-foreground hover:bg-background/60 transition-colors"
                            aria-label="Increase periods"
                        >
                            <Plus className="w-3 h-3" />
                        </button>
                    </div>

                    {/* View mode toggle */}
                    <div role="radiogroup" aria-label="Returns unit" className="segmented h-8">
                        <button
                            type="button"
                            role="radio"
                            aria-checked={viewMode === 'percent'}
                            onClick={() => setViewMode('percent')}
                            className="text-xs whitespace-nowrap"
                        >
                            %
                        </button>
                        <button
                            type="button"
                            role="radio"
                            aria-checked={viewMode === 'value'}
                            onClick={() => setViewMode('value')}
                            className="text-xs whitespace-nowrap"
                        >
                            {currency}
                        </button>
                    </div>
                </div>
            </div>

            <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                    <BarChart key={`${viewMode}-${period}`} data={displayData} margin={{ top: 5, right: 10, left: 10, bottom: 5 }}>
                        <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="hsl(var(--border))" />
                        <XAxis
                            dataKey="Date"
                            tick={{ fontSize: 10, fill: 'hsl(var(--muted-foreground))' }}
                            tickFormatter={(val) => {
                                if (!val || typeof val !== 'string') return '';
                                if (period === 'Y') return val.slice(0, 4);
                                if (period === 'M') return formatCalendarMonthYear(val);
                                return formatCalendarDayMonth(val);
                            }}
                            axisLine={{ stroke: 'hsl(var(--border))' }}
                        />
                        <YAxis
                            tickFormatter={(val) => {
                                if (viewMode !== 'percent') {
                                    return new Intl.NumberFormat('en-US', { notation: 'compact', compactDisplay: 'short' }).format(val);
                                }
                                const absVal = Math.abs(val);
                                if (absVal >= 1e9) return `${(val / 1e9).toFixed(1)}B%`;
                                if (absVal >= 1e6) return `${(val / 1e6).toFixed(1)}M%`;
                                if (absVal >= 1e3) return `${(val / 1e3).toFixed(1)}K%`;
                                return `${val.toFixed(0)}%`;
                            }}
                            domain={['auto', 'auto']}
                            tick={{ fill: 'hsl(var(--muted-foreground))', fontSize: 10 }}
                            axisLine={{ stroke: 'hsl(var(--border))' }}
                            width={35}
                        />
                        {keysToPlot.map((key, index) => {
                            const name = key.replace(` ${targetSuffix}`, '');
                            return (
                                <Bar
                                    key={key}
                                    dataKey={key}
                                    name={name}
                                    fill={viewMode === 'percent' ? getBarColor(name, index) : undefined}
                                    radius={[4, 4, 0, 0]}
                                    // Near-zero months (e.g. +0.1%) would otherwise render as
                                    // invisible 1px bars and read as missing data.
                                    minPointSize={3}
                                >
                                    {viewMode === 'value' && displayData.map((entry: { [k: string]: unknown }, i: number) => (
                                        <Cell
                                            key={`cell-${i}`}
                                            fill={((entry[key] as number) || 0) >= 0 ? 'var(--chart-gain)' : 'var(--chart-loss)'}
                                        />
                                    ))}
                                </Bar>
                            );
                        })}
                        <Tooltip
                            wrapperStyle={{ opacity: 1, zIndex: 1000 }}
                            contentStyle={{ backgroundColor: 'transparent', border: 'none', boxShadow: 'none' }}
                            content={({ active, payload, label }) => {
                                if (!active || !payload || !payload.length) return null;
                                return (
                                    <div className="bg-background/98 backdrop-blur-2xl p-3 rounded-xl border border-border/60 shadow-2xl">
                                        <p className="font-medium text-foreground mb-1 text-sm">
                                            {typeof label === 'string'
                                                ? returnPeriodTitle(label, period)
                                                : label}
                                        </p>
                                        <div className="space-y-1">
                                            {payload.map((entry, idx) => (
                                                <div key={idx} className="flex items-center gap-2 text-xs">
                                                    <span className="w-2 h-2 rounded-full" style={{ backgroundColor: entry.color }} />
                                                    <span className="text-muted-foreground">{entry.name}:</span>
                                                    <span className={cn(
                                                        'font-medium',
                                                        Number(entry.value) >= 0 ? 'text-up' : 'text-down',
                                                    )}>
                                                        {formatValue(Number(entry.value))}
                                                    </span>
                                                </div>
                                            ))}
                                            {viewMode === 'value' && payload[0]?.payload && (() => {
                                                const record = payload[0].payload as Record<string, number | undefined>;
                                                const netFlowKey = `Portfolio ${period}-NetFlow`;
                                                const netFlow = record[netFlowKey];
                                                if (netFlow !== undefined && Math.abs(netFlow) > 0.01) {
                                                    const portfolioEntry = payload.find(p => p.name === 'Portfolio');
                                                    const portfolioValue = portfolioEntry ? Number(portfolioEntry.value) : 0;
                                                    const totalChange = portfolioValue + netFlow;
                                                    return (
                                                        <>
                                                            <div className="flex items-center gap-2 text-xs mt-1 pt-2 border-t border-border/40">
                                                                <span className="w-2 h-2 rounded-full bg-cyan-500" />
                                                                <span className="text-muted-foreground">Net Flow:</span>
                                                                <span className={cn(
                                                                    'font-medium',
                                                                    netFlow >= 0 ? 'text-up' : 'text-down',
                                                                )}>
                                                                    {formatValue(netFlow)}
                                                                </span>
                                                            </div>
                                                            {!isNaN(totalChange) && (
                                                                <div className="flex items-center gap-2 text-xs">
                                                                    <span className="w-2 h-2 rounded-full bg-transparent" />
                                                                    <span className="text-muted-foreground">Total Change:</span>
                                                                    <span className={cn(
                                                                        'font-medium',
                                                                        totalChange >= 0 ? 'text-up' : 'text-down',
                                                                    )}>
                                                                        {formatValue(totalChange)}
                                                                    </span>
                                                                </div>
                                                            )}
                                                        </>
                                                    );
                                                }
                                                return null;
                                            })()}
                                        </div>
                                    </div>
                                );
                            }}
                            cursor={{ fill: 'var(--glass-hover)' }}
                        />
                        {viewMode === 'percent' && (
                            <Legend
                                verticalAlign="top"
                                wrapperStyle={{ fontSize: 10, paddingBottom: 10 }}
                                iconSize={8}
                                iconType="circle"
                            />
                        )}
                    </BarChart>
                </ResponsiveContainer>
            </div>
        </div>
    );
}
