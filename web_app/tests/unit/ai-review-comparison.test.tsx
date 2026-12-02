import { describe, expect, it } from 'vitest';
import { fireEvent, render, screen, within } from '@testing-library/react';
import { AIReviewComparison } from '@/components/stock-detail/AIReviewComparison';
import type { StockAnalysisHistoryEntry, StockAnalysisResponse } from '@/lib/api';

const current = {
    scorecard: { moat: 9.0, financial_strength: 8.0, predictability: 7.5, growth: 8.0 },
    sentiment: 58,
    summary: 'A capital-hungry cloud utility now.',
    model: 'gemini-4-neon',
    model_label: 'Gemini 4 Neon',
    search_grounded: true,
    generated_at: '2026-12-02T09:15:00-05:00',
} as StockAnalysisResponse;

const may: StockAnalysisHistoryEntry = {
    id: 1,
    scorecard: { moat: 9.5, financial_strength: 9.0, predictability: 9.0, growth: 8.5 },
    sentiment: 62,
    summary: 'A rare compounding machine.',
    analysis: { moat: 'Insurmountable.', financial_strength: 'Fortress.', predictability: 'High.', growth_perspective: 'Long runway.' },
    model: 'gemini-3.1-flash-lite-preview',
    model_label: 'Gemini 3.1 Flash-Lite Preview',
    search_grounded: false,
    generated_at: '2026-05-18T19:11:33',
    archived_at: '2026-12-02T09:15:00-05:00',
};

const march: StockAnalysisHistoryEntry = {
    ...may,
    id: 2,
    scorecard: { moat: 8.0, financial_strength: 8.0, predictability: 7.0, growth: 9.0 },
    summary: 'The March view.',
    model_label: 'Gemini 2.5 Flash',
    generated_at: '2026-03-01T09:00:00-05:00',
};

function row(label: string) {
    const table = screen.getByTestId('ai-review-compare-table');
    return within(table).getByRole('row', { name: new RegExp(`^${label}`) });
}

describe('AIReviewComparison', () => {
    it('compares each score now and then, with the change', () => {
        render(<AIReviewComparison current={current} history={[may]} />);
        expect(within(row('Moat')).getAllByRole('cell').map(c => c.textContent)).toEqual(['9', '9.5', '−0.5']);
        expect(within(row('Growth')).getAllByRole('cell').map(c => c.textContent)).toEqual(['8', '8.5', '−0.5']);
        expect(within(row('Sentiment')).getAllByRole('cell').map(c => c.textContent)).toEqual(['58', '62', '−4']);
        // A fall reads as a loss, in the Ledger loss colour.
        expect(within(row('Moat')).getAllByRole('cell')[2]).toHaveClass('text-down');
    });

    it('names both models and dates, and shows the earlier verdict', () => {
        render(<AIReviewComparison current={current} history={[may]} />);
        expect(screen.getByText('Gemini 4 Neon')).toBeInTheDocument();
        expect(screen.getByText('Gemini 3.1 Flash-Lite Preview')).toBeInTheDocument();
        expect(screen.getByText('18 May 2026')).toBeInTheDocument();
        expect(screen.getByText('A rare compounding machine.')).toBeInTheDocument();
        expect(screen.getByText('Insurmountable.')).toBeInTheDocument();
    });

    it('lets you pick which earlier review to compare with', () => {
        render(<AIReviewComparison current={current} history={[may, march]} />);
        const picker = screen.getByLabelText('Earlier review to compare with');
        expect(within(picker).getByText('01 Mar 2026 · Gemini 2.5 Flash')).toBeInTheDocument();
        fireEvent.change(picker, { target: { value: '2' } });
        expect(within(row('Growth')).getAllByRole('cell').map(c => c.textContent)).toEqual(['8', '9', '−1']);
        expect(screen.getByText('The March view.')).toBeInTheDocument();
    });

    it('explains how earlier reviews appear when there are none yet', () => {
        render(<AIReviewComparison current={current} history={[]} />);
        expect(screen.getByText(/No earlier reviews yet/)).toBeInTheDocument();
        expect(screen.queryByTestId('ai-review-compare-table')).not.toBeInTheDocument();
    });
});
