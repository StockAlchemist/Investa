/**
 * The windows the income tiles measure: this year to date, the same stretch of
 * last year, and the trailing twelve months.
 *
 * Reckoned on the market's clock and compared as `YYYY-MM-DD` day strings. The
 * device clock is up to a day ahead of New York, and `new Date('2026-01-01')`
 * read through local getters is 31 Dec for a viewer west of UTC, which put a
 * New Year's Day dividend in the wrong year. The SwiftUI twin is `IncomeDayWindow`
 * in `Models/Dividend.swift`.
 */
import { marketToday } from './market_time';

export interface IncomeDayWindow {
    /** Paid in the current market year. */
    isYtd(day: string): boolean;
    /** Paid last year, no later than today's date in it: the fair comparison
     *  for a year still running. */
    isPriorYtd(day: string): boolean;
    /** Paid after today's date last year. */
    isTrailing12m(day: string): boolean;
}

/** `today` is a `YYYY-MM-DD` market day; it is a parameter for tests. */
export function incomeWindow(today: string = marketToday()): IncomeDayWindow {
    const year = today.slice(0, 4);
    const priorYear = String(Number(year) - 1);
    // Today's month and day in the prior year. On 29 Feb this names a day that
    // does not exist, which still sorts where it should between its neighbours.
    const yearAgo = `${priorYear}${today.slice(4)}`;
    return {
        isYtd: (day) => day.slice(0, 4) === year,
        isPriorYtd: (day) => day.slice(0, 4) === priorYear && day <= yearAgo,
        isTrailing12m: (day) => day > yearAgo,
    };
}

/** The `YYYY-MM-DD` day of a dividend's `Date`, or null if it carries none. */
export function incomeDay(date: unknown): string | null {
    if (typeof date !== 'string') return null;
    const day = date.slice(0, 10);
    return /^\d{4}-\d{2}-\d{2}$/.test(day) ? day : null;
}
