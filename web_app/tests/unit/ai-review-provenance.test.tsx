import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { AIReviewProvenance } from '@/components/stock-detail/AIReviewProvenance';

describe('AIReviewProvenance', () => {
    it('names the model, the web search and the market date', () => {
        render(
            <AIReviewProvenance
                review={{
                    model: 'gemini-4-neon',
                    model_label: 'Gemini 4 Neon',
                    search_grounded: true,
                    generated_at: '2026-12-02T09:15:00-05:00',
                }}
            />,
        );
        expect(screen.getByText('Gemini 4 Neon')).toBeInTheDocument();
        expect(screen.getByText('Gemini 4 Neon').closest('[title]')).toHaveAttribute('title', 'Model ID: gemini-4-neon');
        expect(screen.getByText('Web search')).toBeInTheDocument();
        // DD MMM YYYY, never the ISO string the API ships.
        expect(screen.getByText('02 Dec 2026')).toBeInTheDocument();
        expect(screen.queryByText(/2026-12-02/)).not.toBeInTheDocument();
    });

    it('says when a review did not search', () => {
        render(<AIReviewProvenance review={{ model: 'gemini-3.1-flash-lite-preview', model_label: 'Gemini 3.1 Flash-Lite Preview', search_grounded: false, generated_at: '2026-05-18T19:11:33' }} />);
        expect(screen.getByText('No web search')).toBeInTheDocument();
        expect(screen.getByText('18 May 2026')).toBeInTheDocument();
    });

    it('says the model was not recorded instead of guessing', () => {
        render(<AIReviewProvenance review={{ model: null, model_label: null, search_grounded: null, generated_at: null }} />);
        expect(screen.getByText('Model not recorded')).toBeInTheDocument();
        expect(screen.queryByText(/web search/i)).not.toBeInTheDocument();
    });
});
