import type { QueryClient } from '@tanstack/react-query';
import type { Holding, StockAnalysisResponse } from './api';

/** The one number the tables show for a review: the mean of its scorecard. */
export function reviewScore(review: StockAnalysisResponse | null | undefined): number | null {
    const scores = Object.values(review?.scorecard ?? {}).filter(
        (v): v is number => typeof v === 'number' && Number.isFinite(v),
    );
    return scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : null;
}

/**
 * Reload the holdings table when a review has changed a holding's AI score.
 *
 * Opening a stock can write a new review, and the server stores its score at
 * once, but the cached table keeps the old one: it only polls while the market
 * is trading. Holdings are costly to compute, so an unchanged score reloads
 * nothing.
 */
export function refreshHoldingsAfterReview(
    queryClient: QueryClient,
    symbol: string,
    review: StockAnalysisResponse | null | undefined,
): void {
    const score = reviewScore(review);
    if (score === null) return;
    void queryClient.invalidateQueries({
        queryKey: ['holdings'],
        predicate: (query) => {
            const rows = query.state.data as Holding[] | undefined;
            return Array.isArray(rows) && rows.some(
                (row) => row.Symbol === symbol &&
                    (typeof row.ai_score !== 'number' || Math.abs(row.ai_score - score) > 0.001),
            );
        },
    });
}
