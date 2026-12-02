import { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { History } from 'lucide-react';

import { cn } from '@/lib/utils';
import { formatCalendarDate } from '@/lib/market_time';
import type { StockAnalysisHistoryEntry, StockAnalysisResponse } from '@/lib/api';
import { AIReviewProvenance } from './AIReviewProvenance';

type Review = Pick<StockAnalysisResponse, 'scorecard' | 'sentiment'>;

/** The rows compared, in the order the review's own score grid uses. */
const ROWS: { label: string; pick: (r: Review) => number | null | undefined; digits: number }[] = [
    { label: 'Moat', pick: r => r.scorecard?.moat, digits: 1 },
    { label: 'Financial strength', pick: r => r.scorecard?.financial_strength, digits: 1 },
    { label: 'Predictability', pick: r => r.scorecard?.predictability, digits: 1 },
    { label: 'Growth', pick: r => r.scorecard?.growth, digits: 1 },
    { label: 'Sentiment', pick: r => r.sentiment, digits: 0 },
];

const num = (v: number | null | undefined): v is number => typeof v === 'number' && !isNaN(v);

/** `9.5` / `9` — a score keeps a decimal only when it has one. */
function formatScore(v: number | null | undefined, digits: number): string {
    if (!num(v)) return '—';
    return digits === 0 ? v.toFixed(0) : String(Math.round(v * 10) / 10);
}

function formatChange(now: number | null | undefined, then: number | null | undefined, digits: number) {
    if (!num(now) || !num(then)) return { text: '—', tone: 'text-muted-foreground' };
    const d = Math.round((now - then) * 10 ** digits) / 10 ** digits;
    if (d === 0) return { text: '0', tone: 'text-muted-foreground' };
    return {
        // Same notation as the scores beside it: `−1`, not `−1.0`.
        text: `${d > 0 ? '+' : '−'}${Math.abs(d)}`,
        tone: d > 0 ? 'text-up' : 'text-down',
    };
}

/** "18 May 2026 · Gemini 3.1 Flash-Lite Preview" for the picker. */
function optionLabel(h: StockAnalysisHistoryEntry): string {
    const date = h.generated_at ? formatCalendarDate(h.generated_at) : 'Undated';
    return `${date} · ${h.model_label ?? 'Model not recorded'}`;
}

/**
 * The current AI review side by side with an earlier one of the same stock:
 * each score now and then, the change, and the earlier verdict and write-ups.
 *
 * Earlier reviews exist only from the day Investa started keeping them; a
 * review is archived when a newer one replaces it.
 */
export function AIReviewComparison({
    current,
    history,
}: {
    current: StockAnalysisResponse;
    history: StockAnalysisHistoryEntry[];
}) {
    const [selectedId, setSelectedId] = useState<number | null>(null);
    const earlier = history.find(h => h.id === selectedId) ?? history[0];

    return (
        <section className="p-6 rounded-[2rem] bg-card border border-border" aria-labelledby="ai-review-compare-title">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
                <div className="flex items-center gap-2">
                    <History className="w-4 h-4 text-muted-foreground" aria-hidden />
                    <h4 id="ai-review-compare-title" className="section-label">Compare with an earlier review</h4>
                </div>
                {history.length > 1 && (
                    <select
                        value={earlier.id}
                        onChange={e => setSelectedId(Number(e.target.value))}
                        className="select-trigger text-xs"
                        aria-label="Earlier review to compare with"
                    >
                        {history.map(h => (
                            <option key={h.id} value={h.id}>{optionLabel(h)}</option>
                        ))}
                    </select>
                )}
            </div>

            {!earlier ? (
                <p className="text-sm text-muted-foreground">
                    No earlier reviews yet. When you regenerate this review, the current one is kept here so you can compare the two.
                </p>
            ) : (
                <>
                    <div className="grid gap-2 sm:grid-cols-2 mb-5">
                        <div className="space-y-1.5">
                            <div className="section-label">Now</div>
                            <AIReviewProvenance review={current} />
                        </div>
                        <div className="space-y-1.5">
                            <div className="section-label">Then</div>
                            <AIReviewProvenance review={earlier} />
                        </div>
                    </div>

                    <table className="w-full text-sm tabular-nums" data-testid="ai-review-compare-table">
                        <thead>
                            <tr className="text-xs text-muted-foreground">
                                <th scope="col" className="text-left font-medium py-1.5">Score</th>
                                <th scope="col" className="text-right font-medium py-1.5">Now</th>
                                <th scope="col" className="text-right font-medium py-1.5">Then</th>
                                <th scope="col" className="text-right font-medium py-1.5">Change</th>
                            </tr>
                        </thead>
                        <tbody>
                            {ROWS.map(row => {
                                const now = row.pick(current);
                                const then = row.pick(earlier);
                                const change = formatChange(now, then, row.digits);
                                return (
                                    <tr key={row.label} className="border-t border-border whitespace-nowrap">
                                        <th scope="row" className="text-left font-normal text-ink-2 py-2">{row.label}</th>
                                        <td className="text-right font-semibold py-2">{formatScore(now, row.digits)}</td>
                                        <td className="text-right py-2 text-ink-2">{formatScore(then, row.digits)}</td>
                                        <td className={cn('text-right font-semibold py-2', change.tone)}>{change.text}</td>
                                    </tr>
                                );
                            })}
                        </tbody>
                    </table>

                    {earlier.summary && (
                        <div className="mt-5">
                            <div className="section-label mb-1.5">Earlier verdict</div>
                            <div className="text-sm text-muted-foreground leading-relaxed markdown-content bg-transparent p-0 border-none shadow-none">
                                <ReactMarkdown remarkPlugins={[remarkGfm]}>{earlier.summary}</ReactMarkdown>
                            </div>
                        </div>
                    )}

                    {earlier.analysis && (
                        <details className="mt-4 group">
                            <summary className="cursor-pointer text-sm font-medium text-primary select-none">
                                Earlier write-ups
                            </summary>
                            <div className="mt-3 grid gap-4 md:grid-cols-2">
                                {([
                                    ['Moat & Edge', earlier.analysis.moat],
                                    ['Financial Strength', earlier.analysis.financial_strength],
                                    ['Predictability', earlier.analysis.predictability],
                                    ['Growth Perspective', earlier.analysis.growth_perspective],
                                ] as const).map(([title, text]) => (
                                    <div key={title}>
                                        <div className="font-semibold text-sm mb-1">{title}</div>
                                        <div className="text-sm text-muted-foreground leading-relaxed markdown-content bg-transparent p-0 border-none shadow-none">
                                            <ReactMarkdown remarkPlugins={[remarkGfm]}>{text || 'Not written.'}</ReactMarkdown>
                                        </div>
                                    </div>
                                ))}
                            </div>
                        </details>
                    )}
                </>
            )}
        </section>
    );
}
