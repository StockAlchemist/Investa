import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
    boundsForInstant,
    boundsOf,
    defaultBounds,
    extendedRuns,
    isExtendedInstant,
    lastSessionPoints,
    nyDate,
    sessionTicks,
    dayStartTicks,
    isIntradaySeries,
    withLivePoint,
    withLiveDailyPoint,
    type SessionWindow,
} from '../../lib/market_session';

const DAY: SessionWindow = {
    date: '2026-12-08',
    session_start: '2026-12-08T04:00:00-05:00',
    regular_open: '2026-12-08T09:30:00-05:00',
    regular_close: '2026-12-08T16:00:00-05:00',
    session_end: '2026-12-08T20:00:00-05:00',
};
// The day after Thanksgiving: closes at 13:00, after hours to 17:00.
const EARLY: SessionWindow = {
    date: '2026-11-27',
    session_start: '2026-11-27T04:00:00-05:00',
    regular_open: '2026-11-27T09:30:00-05:00',
    regular_close: '2026-11-27T13:00:00-05:00',
    session_end: '2026-11-27T17:00:00-05:00',
};
const at = (iso: string) => new Date(iso).getTime();

describe('session windows', () => {
    it('reads the market date in New York, not UTC', () => {
        // 19:30 New York is already the next day in UTC.
        expect(nyDate(at('2026-12-08T19:30:00-05:00'))).toBe('2026-12-08');
    });

    it('defaults to 04:00-20:00 New York in winter and summer', () => {
        const winter = defaultBounds('2026-12-08');
        expect(winter.start).toBe(at('2026-12-08T04:00:00-05:00'));
        expect(winter.end).toBe(at('2026-12-08T20:00:00-05:00'));
        const summer = defaultBounds('2026-07-08');
        expect(summer.open).toBe(at('2026-07-08T09:30:00-04:00'));
        expect(summer.close).toBe(at('2026-07-08T16:00:00-04:00'));
    });

    it("takes the backend's window, early closes included", () => {
        const b = boundsForInstant(at('2026-11-27T12:00:00-05:00'), [DAY, EARLY]);
        expect(b).toEqual(boundsOf(EARLY));
        expect(b.end).toBe(at('2026-11-27T17:00:00-05:00'));
    });

    it('ticks every two hours plus the open and close, without crowding', () => {
        const ticks = sessionTicks(boundsOf(DAY)).map(t => new Date(t).toISOString().slice(11, 16));
        // 14:30Z = 09:30 ET, 21:00Z = 16:00 ET; 10:00 and 16:00 ET are dropped
        // as too close to the open and the close.
        expect(ticks).toEqual(['09:00', '11:00', '13:00', '14:30', '17:00', '19:00', '21:00', '23:00', '01:00']);
    });

    it('marks pre-market and after hours as extended', () => {
        expect(isExtendedInstant(at('2026-12-08T08:00:00-05:00'), [DAY])).toBe(true);
        expect(isExtendedInstant(at('2026-12-08T12:00:00-05:00'), [DAY])).toBe(false);
        expect(isExtendedInstant(at('2026-12-08T18:00:00-05:00'), [DAY])).toBe(true);
    });

    it('groups consecutive extended bars into runs', () => {
        const ts = ['07:00', '08:00', '09:00', '10:00', '15:00', '17:00', '18:00'].map(t => at(`2026-12-08T${t}:00-05:00`));
        expect(extendedRuns(ts, [DAY])).toEqual([[ts[0], ts[2]], [ts[5], ts[6]]]);
    });
});

describe('withLiveDailyPoint', () => {
    const series = [
        { date: '2026-12-04', value: 100, twr: 0, drawdown: 0 },
        { date: '2026-12-07', value: 110, twr: 10, drawdown: 0 },
    ];

    it('adds today in pre-market, the return moving with the value', () => {
        const out = withLiveDailyPoint(series, 121, '2026-12-08');
        expect(out).toHaveLength(3);
        expect(out[2].date).toBe('2026-12-08');
        expect(out[2].value).toBe(121);
        expect(out[2].twr).toBeCloseTo(21, 10);
    });

    it("replaces today's close with the after-hours value", () => {
        const withToday = [...series, { date: '2026-12-08', value: 121, twr: 21, drawdown: 0 }];
        const out = withLiveDailyPoint(withToday, 99, '2026-12-08');
        expect(out).toHaveLength(3);
        expect(out[2].value).toBe(99);
        expect(out[2].twr).toBeCloseTo(-1, 10);
        expect(out[2].drawdown).toBeCloseTo((0.99 / 1.1 - 1) * 100, 10);
    });

    it('leaves the series alone without a plausible live value', () => {
        expect(withLiveDailyPoint(series, null, '2026-12-08')).toBe(series);
        expect(withLiveDailyPoint(series, 0, '2026-12-08')).toBe(series);
        expect(withLiveDailyPoint(series, 500, '2026-12-08')).toBe(series);
        expect(withLiveDailyPoint([], 100, '2026-12-08')).toEqual([]);
    });
});

// /history stamps a daily point at UTC midnight, so the stamp always carries a
// clock time. The bare dates above are not what the API sends.
describe('withLiveDailyPoint on the /history payload shape', () => {
    const series = [
        { date: '2026-12-04T00:00:00+00:00', value: 100, twr: 0, drawdown: 0 },
        { date: '2026-12-07T00:00:00+00:00', value: 110, twr: 10, drawdown: 0 },
    ];

    it('adds today in pre-market', () => {
        const out = withLiveDailyPoint(series, 121, '2026-12-08');
        expect(out).toHaveLength(3);
        expect(out[2].date).toBe('2026-12-08');
        expect(out[2].value).toBe(121);
        expect(out[2].twr).toBeCloseTo(21, 10);
    });

    it("replaces today's close after hours, keeping its stamp", () => {
        const withToday = [...series, { date: '2026-12-08T00:00:00+00:00', value: 121, twr: 21, drawdown: 0 }];
        const out = withLiveDailyPoint(withToday, 99, '2026-12-08');
        expect(out).toHaveLength(3);
        expect(out[2].date).toBe('2026-12-08T00:00:00+00:00');
        expect(out[2].value).toBe(99);
        expect(out[2].twr).toBeCloseTo(-1, 10);
    });

    it('still leaves an intraday series alone', () => {
        for (const stamp of ['2026-12-08T15:30:00-05:00', '2026-12-08T20:30:00+00:00', '2026-12-08 20:30:00']) {
            const intraday = [...series, { date: stamp, value: 112, twr: 12, drawdown: 0 }];
            expect(withLiveDailyPoint(intraday, 121, '2026-12-08')).toBe(intraday);
        }
    });
});

// What /history sends today: a daily point at its 16:00 New York close.
describe('withLivePoint', () => {
    const daily = [
        { date: '2026-12-04T21:00:00+00:00', value: 100, twr: 0, drawdown: 0 },
        { date: '2026-12-07T21:00:00+00:00', value: 110, twr: 10, drawdown: 0 },
    ];
    const fine = [
        { date: '2026-12-07T21:00:00+00:00', value: 100, twr: 0, drawdown: -2 },
        { date: '2026-12-08T14:30:00+00:00', value: 108, twr: 8, drawdown: 0 },
        { date: '2026-12-08T15:30:00+00:00', value: 110, twr: 10, drawdown: -1 },
    ];
    const now = new Date('2026-12-08T15:50:00Z');

    it('ends a daily series on today', () => {
        const out = withLivePoint(daily, 121, '2026-12-08', now);
        expect(out).toHaveLength(3);
        expect(out[2].date).toBe('2026-12-08');
        expect(out[2].twr).toBeCloseTo(21, 10);
    });

    it('ends a series in hours on this moment', () => {
        const out = withLivePoint(fine, 99, '2026-12-08', now);
        expect(out).toHaveLength(4);
        expect(out[3].date).toBe('2026-12-08T15:50:00.000Z');
        expect(out[3].value).toBe(99);
        expect(out[3].twr).toBeCloseTo(-1, 10);
        expect(out[3].drawdown).toBeCloseTo(-10.9, 10);
    });

    it('moves the gain on and keeps the cost, for the tooltip', () => {
        for (const series of [daily, fine]) {
            const out = withLivePoint(series.map(p => ({ ...p, abs_gain: 5, cum_flow: 90 })), 112, '2026-12-08', now);
            expect(out[out.length - 1].abs_gain).toBeCloseTo(7, 10);
            expect(out[out.length - 1].cum_flow).toBe(90);
        }
    });

    it('leaves a series in hours alone without a plausible live value', () => {
        expect(withLivePoint(fine, null, '2026-12-08', now)).toBe(fine);
        expect(withLivePoint(fine, 500, '2026-12-08', now)).toBe(fine);
        expect(withLivePoint(fine, 111, '2026-12-08', new Date('2026-12-08T15:00:00Z'))).toBe(fine);
    });

    it('tells hours from days by the data', () => {
        expect(isIntradaySeries(fine)).toBe(true);
        expect(isIntradaySeries(daily)).toBe(false);
        expect(isIntradaySeries([{ date: '2026-12-04' }, { date: '2026-12-07' }])).toBe(false);
        expect(isIntradaySeries([])).toBe(false);
    });

    it('puts one tick at the start of each New York day', () => {
        // 19:30 in New York is already the next day in UTC.
        const stamps = ['2026-12-07T21:00:00Z', '2026-12-08T00:30:00Z', '2026-12-08T14:30:00Z', '2026-12-08T15:30:00Z', '2026-12-09T14:30:00Z'].map(Date.parse);
        expect(dayStartTicks(stamps)).toEqual([stamps[0], stamps[2], stamps[4]]);
    });
});

describe('lastSessionPoints', () => {
    // Investa's own clock: device midnight is noon in New York (winter), which
    // is where the 1D chart used to start.
    const originalTz = process.env.TZ;
    beforeAll(() => { process.env.TZ = 'Asia/Bangkok'; });
    afterAll(() => { process.env.TZ = originalTz; });

    // Half-hour bars, 09:30 to 15:30 New York time.
    const bars = (day: string) => {
        const out: { timestamp: number }[] = [];
        for (let t = at(`${day}T09:30:00-05:00`); t <= at(`${day}T15:30:00-05:00`); t += 30 * 60000) out.push({ timestamp: t });
        return out;
    };

    it('keeps the whole last New York session after the close', () => {
        const out = lastSessionPoints([...bars('2026-12-07'), ...bars('2026-12-08')]);
        expect(out).toHaveLength(13);
        expect(out[0].timestamp).toBe(at('2026-12-08T09:30:00-05:00'));
        expect(out[out.length - 1].timestamp).toBe(at('2026-12-08T15:30:00-05:00'));
    });

    it('does not draw yesterday afternoon during the New York morning', () => {
        // Last bar 10:00 New York = 22:00 Bangkok, the same Bangkok day as
        // yesterday's New York afternoon.
        const morning = bars('2026-12-08').slice(0, 2);
        const out = lastSessionPoints([...bars('2026-12-07'), ...morning]);
        expect(out).toEqual(morning);
    });

    it('returns a single session, and nothing, as they are', () => {
        const one = bars('2026-12-08');
        expect(lastSessionPoints(one)).toEqual(one);
        expect(lastSessionPoints([])).toEqual([]);
    });
});
