import { Transaction } from '../../lib/api';
import { isCashSymbol } from './transactionsUtils';

/** A row in the import review. `include` is the reader's own choice; unset, a
 *  row already in the book is left out and every other row is imported. */
export type ReviewTransaction = Transaction & { include?: boolean };

/** The transaction to save, without the review's own field. */
export function withoutChoice(row: ReviewTransaction): Transaction {
    const tx = { ...row };
    delete tx.include;
    return tx;
}

// The same table is in macos_app/Investa/Models/ImportDuplicates.swift. A rule
// changed here is changed there, and both have the same test cases.
const SAME_TYPE: Record<string, string> = { fee: 'fees', 'withholding tax': 'tax' };

const day = (tx: Transaction) => (tx.Date || '').slice(0, 10);
const symbol = (tx: Transaction) => (tx.Symbol || '').trim().toUpperCase();
const account = (tx: Transaction) => (tx.Account || '').trim().toLowerCase();
const kind = (tx: Transaction) => {
    const type = String(tx.Type || '').trim().toLowerCase();
    return SAME_TYPE[type] ?? type;
};
const amount = (tx: Transaction) =>
    Math.abs(Number(tx['Total Amount']) || 0) || Math.abs(Number(tx.Quantity) || 0);

function sameSize(a: Transaction, b: Transaction): boolean {
    if (isCashSymbol(a.Symbol)) return Math.abs(amount(a) - amount(b)) < 0.01;
    // A dividend or its tax is often recorded without a share count.
    if (['dividend', 'tax'].includes(kind(a))) return true;
    const [qa, qb] = [a, b].map(tx => Math.abs(Number(tx.Quantity) || 0));
    const apart = Math.abs(qa - qb);
    if (apart <= Math.max(1e-6, 1e-4 * Math.max(qa, qb))) return true;
    // Fractional shares typed in to two decimals: the money must agree instead.
    const [ma, mb] = [a, b].map(tx => Math.abs(Number(tx['Total Amount']) || 0));
    return apart <= 0.0051 && ma > 0 && Math.abs(ma - mb) <= 0.05;
}

/** Which review rows are already in the book.
 *
 *  Each book row answers for one review row, so two identical purchases with
 *  one of them recorded are one duplicate and one new purchase. A row whose
 *  account the book knows is compared within that account; a parsed account
 *  name the book has never seen is compared with every account. */
export function findDuplicates(review: Transaction[], book: Transaction[]): boolean[] {
    const known = new Set(book.map(account));
    const byKey = new Map<string, Transaction[]>();
    const key = (tx: Transaction) => `${symbol(tx)}|${day(tx)}|${kind(tx)}`;
    for (const tx of book) {
        const rows = byKey.get(key(tx));
        if (rows) rows.push(tx);
        else byKey.set(key(tx), [tx]);
    }
    return review.map(tx => {
        const rows = byKey.get(key(tx)) ?? [];
        const match = rows.findIndex(row =>
            (!known.has(account(tx)) || account(row) === account(tx)) && sameSize(tx, row));
        if (match < 0) return false;
        rows.splice(match, 1);
        return true;
    });
}
