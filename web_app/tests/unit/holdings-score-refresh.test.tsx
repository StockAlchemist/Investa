import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AnalysisTab } from '@/components/stock-detail/tabs/AnalysisTab';
import { refreshHoldingsAfterReview, reviewScore } from '@/lib/ai_score';
import type { StockAnalysisResponse } from '@/lib/api';

const review = {
    ai_review: '',
    summary: 'A review.',
    scorecard: { moat: 8.4, financial_strength: 8.7, predictability: 6.3, growth: 8 },
} as StockAnalysisResponse;

const fetchStockAnalysis = vi.hoisted(() => vi.fn());
vi.mock('@/lib/api', async (original) => ({
    ...(await original<typeof import('@/lib/api')>()),
    fetchStockAnalysis,
    fetchStockAnalysisHistory: vi.fn().mockResolvedValue([]),
}));

const KEY = ['holdings', 'kit', 'USD'];
const clientWith = (rows: object[]) => {
    const client = new QueryClient();
    client.setQueryData(KEY, rows);
    return client;
};
const reloads = (client: QueryClient) => client.getQueryState(KEY)?.isInvalidated;

describe('holdings AI score after a review', () => {
    beforeEach(() => fetchStockAnalysis.mockReset().mockResolvedValue(review));

    it('averages the scorecard, and has no score without one', () => {
        expect(reviewScore(review)).toBeCloseTo(7.85);
        expect(reviewScore({ ai_review: '' })).toBeNull();
    });

    it('reloads when the holding had no score or a different one', () => {
        for (const old of [{}, { ai_score: null }, { ai_score: 2.75 }]) {
            const client = clientWith([{ Symbol: 'FUND', ...old }]);
            refreshHoldingsAfterReview(client, 'FUND', review);
            expect(reloads(client)).toBe(true);
        }
    });

    it('leaves the table alone when the score is the same or the stock is not held', () => {
        const same = clientWith([{ Symbol: 'FUND', ai_score: 7.85 }]);
        refreshHoldingsAfterReview(same, 'FUND', review);
        expect(reloads(same)).toBe(false);
        const other = clientWith([{ Symbol: 'AAPL' }]);
        refreshHoldingsAfterReview(other, 'FUND', review);
        expect(reloads(other)).toBe(false);
    });

    it('reloads when the review tab loads a new review', async () => {
        const client = clientWith([{ Symbol: 'FUND' }]);
        render(
            <QueryClientProvider client={client}>
                <AnalysisTab symbol="FUND" isOpen />
            </QueryClientProvider>,
        );
        await waitFor(() => expect(reloads(client)).toBe(true));
    });
});
