import { beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import React, { useState } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { ImportReviewModal } from '@/components/transactions/ImportReviewModal';
import { PdfPasswordDialog } from '@/components/transactions/PdfPasswordDialog';
import { ReviewTransaction, findDuplicates } from '@/components/transactions/importDuplicates';
import * as api from '@/lib/api';
import type { Transaction } from '@/lib/api';

vi.mock('@/lib/api', async (importOriginal) => ({
    ...await importOriginal<typeof api>(),
    fetchTransactions: vi.fn(),
    addTransactionsBatch: vi.fn().mockResolvedValue({ status: 'success', count: 1 }),
}));

const tx = (over: Partial<Transaction> = {}): Transaction => ({
    Date: '2026-03-10', Type: 'Buy', Symbol: 'AAPL', Quantity: 1.2345678, 'Price/Share': 200,
    'Total Amount': -246.91, Commission: 0, Account: 'Dime', 'Local Currency': 'USD', ...over,
} as Transaction);

describe('findDuplicates', () => {
    const cases: [string, Transaction[], Transaction[], boolean[]][] = [
        ['the same trade', [tx()], [tx({ Date: '2026-03-10 00:00:00' })], [true]],
        ['shares rounded differently', [tx()], [tx({ Quantity: 1.23457 })], [true]],
        ['shares typed to two decimals', [tx({ Quantity: 1.2347 })], [tx({ Quantity: 1.23, 'Total Amount': 246.95 })], [true]],
        ['nearly the same shares for different money', [tx({ Quantity: 1.2347 })], [tx({ Quantity: 1.23, 'Total Amount': -240 })], [false]],
        ['a different number of shares', [tx()], [tx({ Quantity: 1.3 })], [false]],
        ['the other side of a trade', [tx()], [tx({ Type: 'Sell' })], [false]],
        ['two alike with one recorded', [tx(), tx()], [tx()], [true, false]],
        ['another known account', [tx()], [tx({ Account: 'Webull' }), tx({ Symbol: 'MSFT' })], [false]],
        ['an account name the book has not seen', [tx({ Account: 'TH1234' })], [tx()], [true]],
        ['a dividend recorded without shares',
            [tx({ Type: 'Dividend' })], [tx({ Type: 'Dividend', Quantity: 0 })], [true]],
        ['cash rows of different amounts',
            [tx({ Symbol: '$CASH', Type: 'Deposit', Quantity: 0, 'Total Amount': 100 })],
            [tx({ Symbol: '$CASH', Type: 'Deposit', Quantity: 0, 'Total Amount': 250 })], [false]],
        ['the same cash row kept as a quantity',
            [tx({ Symbol: '$CASH', Type: 'Deposit', Quantity: 0, 'Total Amount': 100 })],
            [tx({ Symbol: '$CASH', Type: 'Deposit', Quantity: 100, 'Total Amount': 0 })], [true]],
        ['two spellings of a tax row',
            [tx({ Type: 'Withholding Tax' })], [tx({ Type: 'Tax' })], [true]],
    ];
    it.each(cases)('%s', (_, review, book, expected) => {
        expect(findDuplicates(review, book)).toEqual(expected);
    });
});

function Review({ rows }: { rows: ReviewTransaction[] }) {
    const [review, setReview] = useState(rows);
    return (
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
            <ImportReviewModal isReviewing setIsReviewing={vi.fn()} reviewTransactions={review}
                setReviewTransactions={setReview} importAccount="Dime" transactions={[]} />
        </QueryClientProvider>
    );
}

describe('ImportReviewModal', () => {
    beforeEach(() => {
        vi.mocked(api.addTransactionsBatch).mockClear();
        vi.stubGlobal('alert', vi.fn());
    });

    it('leaves out a row already in the book', async () => {
        vi.mocked(api.fetchTransactions).mockResolvedValue([tx()]);
        const fresh = tx({ Symbol: 'MSFT' });
        render(<Review rows={[tx(), fresh]} />);
        fireEvent.click(await screen.findByRole('button', { name: 'Import 1' }));
        await waitFor(() => expect(api.addTransactionsBatch).toHaveBeenCalledWith([fresh], true));
    });

    it('imports it when it is ticked, without the tick itself', async () => {
        vi.mocked(api.fetchTransactions).mockResolvedValue([tx()]);
        render(<Review rows={[tx()]} />);
        expect(await screen.findByRole('button', { name: 'Import 0' })).toBeDisabled();
        fireEvent.click(screen.getByRole('checkbox', { name: 'Import Buy AAPL' }));
        fireEvent.click(screen.getByRole('button', { name: 'Import 1' }));
        await waitFor(() => expect(api.addTransactionsBatch).toHaveBeenCalledWith([tx()], true));
    });

    it('says so when the book could not be read', async () => {
        vi.mocked(api.fetchTransactions).mockRejectedValue(new Error('offline'));
        render(<Review rows={[tx()]} />);
        expect(await screen.findByText(/Couldn.t check every account/)).toBeInTheDocument();
    });
});

describe('PdfPasswordDialog', () => {
    it('hands over the typed password once there is one', () => {
        const onSubmit = vi.fn();
        render(<PdfPasswordDialog fileName="dime.pdf" message="This PDF is password-protected."
            isOpening={false} onSubmit={onSubmit} onCancel={vi.fn()} />);
        expect(screen.getByRole('button', { name: 'Open' })).toBeDisabled();
        fireEvent.change(screen.getByLabelText('PDF password'), { target: { value: '01012000' } });
        fireEvent.click(screen.getByRole('button', { name: 'Open' }));
        expect(onSubmit).toHaveBeenCalledWith('01012000');
    });
});
