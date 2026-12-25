// The US market's session, as `/api/market_status` reports it.
//
// Yahoo quotes the extended session around the regular one: pre-market from
// 04:00 New York time to the open, after-hours from the close to 20:00. Prices
// move through all three, so the clients keep polling through all three. The
// exchanges' overnight session (20:00/21:00 to 04:00) has no Yahoo prices yet
// and reads as closed.

export type MarketSession = 'pre' | 'regular' | 'post' | 'closed';

export interface MarketStatus {
    /** The regular session (09:30-16:00 New York time). */
    is_open: boolean;
    /** Absent from a backend older than the extended-hours change. */
    session?: MarketSession;
    /** Prices are moving: any session but "closed". */
    is_trading?: boolean;
    /** The last seven trading days' windows, oldest first; the last is the day
     *  the 1D chart shows. Absent from an older backend. */
    windows?: SessionWindow[];
}

/** One trading day on New York's clock, as ISO instants with their offset. */
export interface SessionWindow {
    date: string;            // yyyy-MM-dd, New York
    session_start: string;   // 04:00
    regular_open: string;    // 09:30
    regular_close: string;   // 16:00 (13:00 on an early close)
    session_end: string;     // close + 4h
}

/** A window as epoch milliseconds. */
export interface SessionBounds {
    date: string;
    start: number;
    open: number;
    close: number;
    end: number;
}

const SESSIONS: readonly MarketSession[] = ['pre', 'regular', 'post', 'closed'];

/** The session a status describes, read the old way when `session` is missing. */
export function marketSessionOf(status: MarketStatus | null | undefined): MarketSession | undefined {
    if (!status) return undefined;
    if (status.session && SESSIONS.includes(status.session)) return status.session;
    return status.is_open ? 'regular' : 'closed';
}

/** True while prices move: pre-market, regular and after-hours. */
export function isTradingSession(session: MarketSession | undefined): boolean {
    return session !== undefined && session !== 'closed';
}

/** The header badge's word for each session. */
export function marketSessionLabel(session: MarketSession): string {
    switch (session) {
        case 'regular': return 'Live';
        case 'pre': return 'Pre-market';
        case 'post': return 'After hours';
        default: return 'Closed';
    }
}

/** What a screen reader hears for the compact status dot. */
export function marketSessionA11y(session: MarketSession): string {
    switch (session) {
        case 'regular': return 'Market open';
        case 'pre': return 'Pre-market trading';
        case 'post': return 'After-hours trading';
        default: return 'Market closed';
    }
}

const NY = 'America/New_York';
const HOUR = 60 * 60 * 1000;

/** New York's calendar day of an instant, `yyyy-MM-dd`. */
export function nyDate(ts: number): string {
    // en-CA formats as yyyy-MM-dd; Gregorian pinned for Buddhist-calendar locales.
    return new Date(ts).toLocaleDateString('en-CA', { calendar: 'gregory', timeZone: NY });
}

/** Minutes New York is behind UTC at an instant (300 in winter, 240 in summer). */
function nyOffsetMinutes(ts: number): number {
    const parts = new Intl.DateTimeFormat('en-US', {
        calendar: 'gregory', timeZone: NY, hourCycle: 'h23',
        year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit',
    }).formatToParts(new Date(ts));
    const get = (t: string) => Number(parts.find(p => p.type === t)?.value);
    const asUtc = Date.UTC(get('year'), get('month') - 1, get('day'), get('hour'), get('minute'));
    return Math.round((Math.floor(ts / 60000) * 60000 - asUtc) / 60000);
}

/** A New York wall-clock time on `day` as an instant. */
function nyInstant(day: string, hour: number, minute: number): number {
    const [y, m, d] = day.split('-').map(Number);
    const guess = Date.UTC(y, m - 1, d, hour, minute);
    return guess + nyOffsetMinutes(guess + 5 * HOUR) * 60000;
}

/** The standard window for a New York day, for a backend that sends none.
 *  Early closes are not known here; the backend's windows carry them. */
export function defaultBounds(day: string): SessionBounds {
    return {
        date: day,
        start: nyInstant(day, 4, 0),
        open: nyInstant(day, 9, 30),
        close: nyInstant(day, 16, 0),
        end: nyInstant(day, 20, 0),
    };
}

export function boundsOf(w: SessionWindow): SessionBounds {
    return {
        date: w.date,
        start: Date.parse(w.session_start),
        open: Date.parse(w.regular_open),
        close: Date.parse(w.regular_close),
        end: Date.parse(w.session_end),
    };
}

/** The window of the New York day an instant falls on: the backend's when it
 *  sent one for that day, else the standard 04:00-20:00. */
export function boundsForInstant(ts: number, windows?: SessionWindow[]): SessionBounds {
    const day = nyDate(ts);
    const w = windows?.find(x => x.date === day);
    return w ? boundsOf(w) : defaultBounds(day);
}

/** Axis ticks for a 1D chart: every two hours from the pre-market, plus the
 *  regular open and close, which the eye reads the day by. */
export function sessionTicks(b: SessionBounds): number[] {
    const ticks = new Set<number>();
    for (let t = b.start; t <= b.end; t += 2 * HOUR) ticks.add(t);
    ticks.add(b.open);
    ticks.add(b.close);
    ticks.add(b.end);
    // Drop a two-hour tick crowding the open or the close (10:00 beside 09:30).
    const keep = [...ticks].filter(t => t === b.open || t === b.close
        || (Math.abs(t - b.open) > 45 * 60000 && Math.abs(t - b.close) > 45 * 60000));
    return keep.sort((a, c) => a - c);
}

/** True when an instant is outside its day's regular session: pre-market or after hours. */
export function isExtendedInstant(ts: number, windows?: SessionWindow[]): boolean {
    const b = boundsForInstant(ts, windows);
    return ts < b.open || ts > b.close;
}

/** Runs of consecutive points outside the regular session, as [first, last]
 *  timestamps. A category axis (5D) shades each run; one point alone is no band. */
export function extendedRuns(timestamps: number[], windows?: SessionWindow[]): Array<[number, number]> {
    const runs: Array<[number, number]> = [];
    let first: number | null = null;
    let last: number | null = null;
    for (const ts of timestamps) {
        if (isExtendedInstant(ts, windows)) {
            if (first === null) first = ts;
            last = ts;
        } else if (first !== null && last !== null) {
            if (last > first) runs.push([first, last]);
            first = last = null;
        }
    }
    if (first !== null && last !== null && last > first) runs.push([first, last]);
    return runs;
}

/** The last New York day of an intraday series, oldest first: what a 1D chart
 *  draws out of a multi-day fetch. The day is New York's, never the viewer's:
 *  device midnight falls mid-session for a reader in Bangkok. */
export function lastSessionPoints<T extends { timestamp: number }>(points: T[]): T[] {
    if (points.length === 0) return points;
    const lastDay = nyDate(points[points.length - 1].timestamp);
    // Walk back from the end so only one day's bars are formatted.
    let start = points.length - 1;
    while (start > 0 && nyDate(points[start - 1].timestamp) === lastDay) start--;
    return points.slice(start);
}

/** A bare `YYYY-MM-DD`, or that day at UTC midnight. */
const DAY_STAMP = /^\d{4}-\d{2}-\d{2}(?:[T ]00:00:00(?:\.0+)?(?:Z|[+-]00:00)?)?$/;

/** Whether a point's stamp can be a daily one: a bare day, that day at UTC
 *  midnight, or its 16:00 New York close, which is how /history stamps a daily
 *  point (`2026-12-07T21:00:00+00:00`). An intraday bar can fall on 16:00 too:
 *  ask `isIntradaySeries` about the series first. */
function isDailyStamp(date: string): boolean {
    if (DAY_STAMP.test(date)) return true;
    if (!/(?:Z|[+-]\d{2}:\d{2})$/.test(date)) return false;
    const t = Date.parse(date);
    return !isNaN(t) && t === nyInstant(nyDate(t), 16, 0);
}

/** Whether a performance series steps through the day: some two neighbouring
 *  points fall on one New York day. Read off the data, not the period, because
 *  the 1M, 3M and 6M graphs show their daily points until the finer ones land.
 *  The first few points settle it. */
export function isIntradaySeries(points: Array<{ date: string }>): boolean {
    let previous: string | null = null;
    for (const p of points.slice(0, 20)) {
        const day = p.date.length <= 10 ? p.date : nyDate(Date.parse(p.date));
        if (day === previous) return true;
        previous = day;
    }
    return false;
}

/** The first point of each New York day, as axis ticks for a graph of months
 *  drawn in hours: a date label belongs at the start of its day. */
export function dayStartTicks(timestamps: number[]): number[] {
    let previous: string | null = null;
    return timestamps.filter(ts => {
        const day = nyDate(ts);
        const first = day !== previous;
        previous = day;
        return first;
    });
}

/** The drawdown at the live value. It runs from the all-time peak, which may be
 *  before the window: `from`, the point the live value is measured from, says how
 *  far below the peak it was. */
function liveDrawdown(from: { drawdown?: number }, ratio: number): { drawdown?: number } {
    if (from.drawdown === undefined) return {};
    return { drawdown: Math.min(0, ((1 + from.drawdown / 100) * ratio - 1) * 100) };
}

/** The gain and cost the tooltip prints, moved on by the live value: no money is
 *  taken to have come in or gone out since the last point. */
function liveMoney(last: { value: number; abs_gain?: number; cum_flow?: number }, liveValue: number) {
    return {
        ...(last.abs_gain !== undefined ? { abs_gain: last.abs_gain + liveValue - last.value } : {}),
        ...(last.cum_flow !== undefined ? { cum_flow: last.cum_flow } : {}),
    };
}

/** A series with the live portfolio value at its end: a new point at `now` for
 *  one that steps through the day, else `withLiveDailyPoint`. The same guards
 *  apply to both. */
export function withLivePoint<T extends { date: string; value: number; twr: number; drawdown?: number; abs_gain?: number; cum_flow?: number }>(
    series: T[],
    liveValue: number | null | undefined,
    today: string,
    now: Date = new Date(),
): T[] {
    if (!isIntradaySeries(series)) return withLiveDailyPoint(series, liveValue, today);
    if (liveValue == null || !Number.isFinite(liveValue) || liveValue <= 0) return series;
    const last = series[series.length - 1];
    if (!(last.value > 0) || Date.parse(last.date) >= now.getTime()) return series;
    const ratio = liveValue / last.value;
    if (Math.abs(ratio - 1) > 0.25) return series;
    const factor = (1 + last.twr / 100) * ratio;
    const point = {
        date: now.toISOString(),
        value: liveValue,
        twr: (factor - 1) * 100,
        ...liveDrawdown(last, ratio),
        ...liveMoney(last, liveValue),
    } as T;
    return [...series, point];
}

/** A daily performance series with the live portfolio value at its end.
 *
 * Daily points are official closes, so in pre-market the series stops at the
 * previous session and in after hours today's point is the 16:00 close, while
 * the headline already quotes the extended-hours value. This puts that value
 * at the end: it replaces today's point if the series has one, else becomes a
 * new point dated `today` (a `YYYY-MM-DD` market day). The time-weighted return
 * moves with the value (no cash flows between the last valuation and now);
 * benchmark columns are left off the new point rather than invented.
 *
 * Returns the series unchanged when the live value is missing, the series is
 * empty, its last point is an intraday one, or the live value is implausibly
 * far from the last point (more than 25%): a sign the two are not the same
 * portfolio, and a wrong last point is worse than a stale one. */
export function withLiveDailyPoint<T extends { date: string; value: number; twr: number; drawdown?: number; abs_gain?: number; cum_flow?: number }>(
    series: T[],
    liveValue: number | null | undefined,
    today: string,
): T[] {
    if (series.length === 0 || liveValue == null || !Number.isFinite(liveValue) || liveValue <= 0) return series;
    const last = series[series.length - 1];
    if (!isDailyStamp(last.date) || !(last.value > 0)) return series;
    const lastDay = last.date.slice(0, 10);
    if (lastDay > today) return series;
    const sameDay = lastDay === today;
    // The point the live value is measured from: the previous close if
    // today's point is being replaced, else the last close.
    const ref = sameDay ? series[series.length - 2] : last;
    if (!ref || !(ref.value > 0)) return series;
    const ratio = liveValue / ref.value;
    if (Math.abs(liveValue / last.value - 1) > 0.25) return series;
    const twrFactor = (1 + ref.twr / 100) * ratio;
    const twr = (twrFactor - 1) * 100;
    const head = sameDay ? series.slice(0, -1) : series;
    const point = {
        ...(sameDay ? last : {}),
        date: sameDay ? last.date : today,
        value: liveValue,
        twr,
        ...liveDrawdown(ref, ratio),
        ...liveMoney(last, liveValue),
    } as T;
    return [...head, point];
}
