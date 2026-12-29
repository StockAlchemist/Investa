'use client';

import React from 'react';



import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid } from 'recharts';
import { ProjectedIncome } from '../lib/api';
import { Skeleton } from "@/components/ui/skeleton";
import { formatCurrency } from '../lib/utils';

interface IncomeProjectorProps {
    data: ProjectedIncome[] | null;
    isLoading: boolean;
    currency: string;
}

export function IncomeProjector({ data, isLoading, currency }: IncomeProjectorProps) {
    // Generate unique colors for each symbol dynamically
    const colors = [
        "var(--chart-teal)", "var(--chart-cobalt)", "var(--chart-plum)", "var(--chart-pink)", "var(--chart-loss)",
        "var(--chart-ochre)", "var(--chart-gain)", "var(--chart-cobalt)", "var(--chart-teal)", "var(--chart-orange)"
    ];

    // Memoize keys to prevent re-renders and ensure consistent order
    const stackedKeys = React.useMemo(() => {
        if (!data) return [];
        const keys = new Set<string>();
        data.forEach(item => {
            Object.keys(item).forEach(k => {
                if (k !== 'month' && k !== 'value' && k !== 'year_month') {
                    keys.add(k);
                }
            });
        });
        return Array.from(keys).sort(); // Sort for consistent color assignment
    }, [data]);

    if (isLoading) {
        return <Skeleton className="h-[300px] w-full rounded-xl mb-6 bg-muted/10" />;
    }

    if (!data || data.length === 0) {
        return null;
    }


    return (
        <div className="metric-card card-shine mb-6 relative overflow-hidden">

            <div className="flex flex-row items-center justify-between p-6 pb-2 space-y-0">
                <div>
                    <h3 className="section-label">
                        Projected 12M Income
                    </h3>
                </div>
            </div>
            <div className="h-[300px] w-full pl-0 pb-5">
                <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={data} margin={{ top: 20, right: 30, left: 10, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(128,128,128,0.1)" />
                        <XAxis
                            dataKey="month"
                            tick={{ fontSize: 11, fill: 'var(--muted-foreground)' }}
                            axisLine={false}
                            tickLine={false}
                            dy={10}
                        />
                        <YAxis
                            tickFormatter={(val) => new Intl.NumberFormat('en-US', { notation: "compact", compactDisplay: "short" }).format(val)}
                            tick={{ fontSize: 11, fill: 'var(--muted-foreground)' }}
                            axisLine={false}
                            tickLine={false}
                            width={40}
                        />
                        <Tooltip
                            wrapperStyle={{ opacity: 1, zIndex: 1000 }}
                            cursor={{ fill: 'var(--muted)', opacity: 0.1 }}
                            contentStyle={{
                                backgroundColor: 'transparent',
                                border: 'none',
                                borderRadius: '12px',
                                boxShadow: 'none'
                            }}
                            content={({ active, payload, label }) => {
                                if (active && payload && payload.length) {
                                    // Sort payload by value desc for better reading in tooltip
                                    const sortedPayload = [...payload].sort((a, b) => (b.value as number) - (a.value as number));
                                    return (
                                        <div className="bg-background/95 backdrop-blur-xl p-3 rounded-xl text-xs min-w-[180px] border border-border/50 shadow-2xl">
                                            <p className="font-semibold mb-2 text-foreground">{label}</p>
                                            {sortedPayload.map((entry, idx) => (
                                                <div key={`tooltip-${idx}`} className="flex items-center gap-3 mb-1 last:mb-0">
                                                    <div className="w-2 h-2 rounded-full" style={{ backgroundColor: entry.color }}></div>
                                                    <span className="text-muted-foreground">{entry.name}:</span>
                                                    <span className="font-mono text-up font-bold ml-auto">
                                                        {formatCurrency(entry.value as number, currency)}
                                                    </span>
                                                </div>
                                            ))}
                                            <div className="mt-2 pt-2 flex justify-between font-bold">
                                                <span>Total</span>
                                                <span>{formatCurrency(payload.reduce((s, p) => s + (p.value as number), 0), currency)}</span>
                                            </div>
                                        </div>
                                    );
                                }
                                return null;
                            }}
                        />
                        {stackedKeys.map((key, index) => (
                            <Bar
                                key={key}
                                dataKey={key}
                                stackId="a"
                                fill={colors[index % colors.length]}
                                stroke="none"
                                radius={[index === stackedKeys.length - 1 ? 6 : 0, index === stackedKeys.length - 1 ? 6 : 0, 0, 0]}
                                isAnimationActive={false} // Disable animation to prevent initial black flicker
                                name={key}
                            />
                        ))}
                    </BarChart>
                </ResponsiveContainer>
            </div>
        </div>
    );
}
