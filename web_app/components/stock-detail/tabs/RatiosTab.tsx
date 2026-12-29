import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { fetchRatios, fetchTrackRecord, type FinancialRatio } from '../../../lib/api';
import { StatementPeriod, StatementRange, periodsInRange } from '../../../lib/statement_chart';
import { cn } from '../../../lib/utils';
import { Skeleton } from '../../ui/skeleton';
import { RatioChart } from '../components/RatioChart';
import { TrackRecordPanel } from '../components/TrackRecordPanel';

interface RatiosTabProps {
    symbol: string;
    isOpen: boolean;
}

interface ChartItem {
    group: 'Valuation' | 'Profitability' | 'Balance Sheet' | 'Earnings & Sales';
    dataKey: string;
    title: string;
    color: string;
    suffix?: string;
    compact?: boolean;
}

const ALL_RATIO_CHARTS: ChartItem[] = [
    // 1. Valuation
    { group: 'Valuation', dataKey: 'P/E Ratio', title: 'Price to Earnings (P/E)', color: 'var(--chart-gain)' },
    { group: 'Valuation', dataKey: 'P/S Ratio', title: 'Price to Sales (P/S)', color: 'var(--chart-teal)' },
    { group: 'Valuation', dataKey: 'P/B Ratio', title: 'Price to Book (P/B)', color: 'var(--chart-plum)' },
    { group: 'Valuation', dataKey: 'EV/EBITDA', title: 'EV / EBITDA', color: 'var(--chart-ochre)' },
    { group: 'Valuation', dataKey: 'EV/Sales', title: 'EV / Sales', color: 'var(--chart-pink)' },
    { group: 'Valuation', dataKey: 'P/FCF Ratio', title: 'Price to Free Cash Flow (P/FCF)', color: 'var(--chart-teal)' },
    { group: 'Valuation', dataKey: 'Dividend Yield (%)', title: 'Dividend Yield', color: 'var(--chart-gain)', suffix: '%' },

    // 2. Profitability
    { group: 'Profitability', dataKey: 'Return on Invested Capital (ROIC) (%)', title: 'Return on Invested Capital (ROIC)', color: 'var(--chart-pink)', suffix: '%' },
    { group: 'Profitability', dataKey: 'Return on Equity (ROE) (%)', title: 'Return on Equity (ROE)', color: 'var(--chart-gain)', suffix: '%' },
    { group: 'Profitability', dataKey: 'Return on Assets (ROA) (%)', title: 'Return on Assets (ROA)', color: 'var(--chart-teal)', suffix: '%' },
    { group: 'Profitability', dataKey: 'Gross Profit Margin (%)', title: 'Gross Margin', color: 'var(--chart-plum)', suffix: '%' },
    { group: 'Profitability', dataKey: 'Net Profit Margin (%)', title: 'Net Margin', color: 'var(--chart-ochre)', suffix: '%' },
    { group: 'Profitability', dataKey: 'Free Cash Flow Margin (%)', title: 'Free Cash Flow Margin', color: 'var(--chart-teal)', suffix: '%' },

    // 3. Balance Sheet & Solvency
    { group: 'Balance Sheet', dataKey: 'Current Ratio', title: 'Current Ratio', color: 'var(--chart-gain)' },
    { group: 'Balance Sheet', dataKey: 'Quick Ratio', title: 'Quick Ratio', color: 'var(--chart-teal)' },
    { group: 'Balance Sheet', dataKey: 'Debt-to-Equity Ratio', title: 'Debt to Equity', color: 'var(--chart-ochre)' },
    { group: 'Balance Sheet', dataKey: 'Long-Term Debt to Equity', title: 'LT Debt to Equity', color: 'var(--chart-plum)' },
    { group: 'Balance Sheet', dataKey: 'Interest Coverage Ratio', title: 'Interest Coverage Ratio', color: 'var(--chart-pink)' },
    { group: 'Balance Sheet', dataKey: 'Asset Turnover', title: 'Asset Turnover', color: 'var(--chart-teal)' },
    { group: 'Balance Sheet', dataKey: 'Diluted Shares Outstanding', title: 'Diluted Shares Outstanding', color: 'var(--chart-slate)', compact: true },

    // 4. Earnings & Sales
    { group: 'Earnings & Sales', dataKey: 'Diluted EPS', title: 'Diluted EPS ($)', color: 'var(--chart-gain)' },
    { group: 'Earnings & Sales', dataKey: 'Total Revenue', title: 'Total Revenue (Sales)', color: 'var(--chart-teal)', compact: true },
    { group: 'Earnings & Sales', dataKey: 'Revenue Growth YoY (%)', title: 'Revenue Growth YoY', color: 'var(--chart-plum)', suffix: '%' },
    { group: 'Earnings & Sales', dataKey: 'EPS Growth YoY (%)', title: 'EPS Growth YoY', color: 'var(--chart-pink)', suffix: '%' },
    { group: 'Earnings & Sales', dataKey: 'Operating Margin (%)', title: 'Operating Margin', color: 'var(--chart-ochre)', suffix: '%' },
];

export const RatiosTab: React.FC<RatiosTabProps> = ({ symbol, isOpen }) => {
    const [ratioPeriod, setRatioPeriod] = useState<StatementPeriod>('quarterly');
    const [ratioRange, setRatioRange] = useState<StatementRange>('5y');
    const [selectedCategory, setSelectedCategory] = useState<string>('All');

    const ratiosQuery = useQuery({
        queryKey: ['stock-ratios', symbol, ratioPeriod],
        queryFn: () => fetchRatios(symbol, ratioPeriod),
        enabled: isOpen && !!symbol,
        staleTime: 30 * 60 * 1000,
    });
    const ratios = ratiosQuery.data ?? null;

    const trackRecordQuery = useQuery({
        queryKey: ['stock-track-record', symbol],
        queryFn: () => fetchTrackRecord(symbol),
        enabled: isOpen && !!symbol,
        staleTime: 60 * 60 * 1000,
    });
    const trackRecord = trackRecordQuery.data ?? null;

    if (ratiosQuery.isPending) {
        return (
            <div className="space-y-6 animate-in fade-in duration-500">
                {trackRecord && <TrackRecordPanel record={trackRecord} />}
                <div className="flex items-center justify-between gap-3">
                    <Skeleton className="h-8 w-64 rounded-lg" />
                    <Skeleton className="h-8 w-48 rounded-full" />
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    {[0, 1, 2, 3].map(i => <Skeleton key={i} className="h-64 rounded-2xl" />)}
                </div>
            </div>
        );
    }

    if (!ratios || !ratios.historical.length) {
        return (
            <div className="space-y-6 animate-in fade-in duration-500">
                {trackRecord && <TrackRecordPanel record={trackRecord} />}
                <div className="text-center py-20 text-muted-foreground bg-muted/20 rounded-2xl">
                    No historical ratio data available.
                </div>
            </div>
        );
    }

    const allPoints: FinancialRatio[] = [...ratios.historical].reverse();
    const rangeCount = periodsInRange(ratioRange, ratioPeriod);
    const chartData: FinancialRatio[] = allPoints.slice(-rangeCount);

    const categories = ['All', 'Valuation', 'Profitability', 'Balance Sheet', 'Earnings & Sales'];
    const filteredCharts = selectedCategory === 'All'
        ? ALL_RATIO_CHARTS
        : ALL_RATIO_CHARTS.filter(c => c.group === selectedCategory);

    return (
        <div className="space-y-6 animate-in fade-in slide-in-from-bottom-4 duration-500">
            {/* 1. Track Record Panel at Top */}
            {trackRecord && <TrackRecordPanel record={trackRecord} />}

            {/* 2. Graphs Section: Category Filter Pills + Period Controls Toolbar */}
            <div className="space-y-3">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    {/* Category Filter Pills */}
                    <div className="flex items-center gap-1.5 overflow-x-auto pb-1 sm:pb-0">
                        {categories.map(cat => (
                            <button
                                key={cat}
                                type="button"
                                onClick={() => setSelectedCategory(cat)}
                                className={cn(
                                    "px-3.5 py-1.5 rounded-lg text-xs font-semibold whitespace-nowrap transition-all cursor-pointer",
                                    selectedCategory === cat
                                        ? "bg-muted text-foreground border border-border shadow-sm font-bold"
                                        : "text-muted-foreground hover:text-foreground hover:bg-muted/50"
                                )}
                            >
                                {cat}
                            </button>
                        ))}
                    </div>

                    {/* Period & Range Controls */}
                    <div className="flex items-center gap-2 flex-wrap shrink-0">
                        {/* 5Y / 10Y / ALL Range Selector */}
                        <div className="flex items-center p-0.5 rounded-full bg-muted/70 border border-border/50">
                            {(['5y', '10y', 'max'] as const).map(opt => (
                                <button
                                    key={opt}
                                    type="button"
                                    onClick={() => setRatioRange(opt)}
                                    aria-pressed={ratioRange === opt}
                                    className={cn(
                                        "px-2.5 py-1 rounded-full text-[11px] sm:text-xs font-semibold uppercase transition-all cursor-pointer tracking-[0.06em]",
                                        ratioRange === opt
                                            ? "bg-card text-foreground font-semibold shadow-[0_1px_2px_rgb(22_23_27/0.08)] dark:bg-input dark:shadow-none"
                                            : "text-muted-foreground hover:text-foreground"
                                    )}
                                >
                                    {opt === 'max' ? 'ALL' : opt.toUpperCase()}
                                </button>
                            ))}
                        </div>

                        {/* Quarterly / Annual Period Switcher */}
                        <div className="flex items-center p-0.5 rounded-full bg-muted/70 border border-border/50">
                            {([
                                { id: 'quarterly', label: 'Quarterly' },
                                { id: 'annual', label: 'Annual' }
                            ] as const).map(opt => (
                                <button
                                    key={opt.id}
                                    type="button"
                                    onClick={() => setRatioPeriod(opt.id)}
                                    aria-pressed={ratioPeriod === opt.id}
                                    className={cn(
                                        "px-3 py-1 rounded-full text-[10px] sm:text-xs font-bold transition-all whitespace-nowrap cursor-pointer",
                                        ratioPeriod === opt.id
                                            ? "bg-card text-foreground font-semibold shadow-[0_1px_2px_rgb(22_23_27/0.08)] dark:bg-input dark:shadow-none"
                                            : "text-muted-foreground hover:text-foreground"
                                    )}
                                >
                                    {opt.label}
                                </button>
                            ))}
                        </div>
                    </div>
                </div>

                <p className="text-[11px] text-muted-foreground">
                    {ratioPeriod === 'quarterly'
                        ? 'Measured on the trailing twelve months at each quarter end, sampled four times as often.'
                        : 'Measured on each filed fiscal year.'}
                </p>
            </div>

            {/* 3. Charts Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {filteredCharts.map(item => (
                    <RatioChart
                        key={item.dataKey}
                        periodType={ratioPeriod}
                        data={chartData}
                        dataKey={item.dataKey}
                        title={item.title}
                        color={item.color}
                        suffix={item.suffix}
                        compact={item.compact}
                    />
                ))}
            </div>
        </div>
    );
};
