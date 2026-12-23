import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { incomeDay, incomeWindow } from '../../lib/income_window';

// West of UTC is where a date-only string read through local getters slides
// back a day: `new Date('2026-01-01').getFullYear()` is 2025 in Los Angeles.
const originalTz = process.env.TZ;
beforeAll(() => { process.env.TZ = 'America/Los_Angeles'; });
afterAll(() => { process.env.TZ = originalTz; });

describe('incomeDay', () => {
    it('reads the day off every shape a dividend date arrives in', () => {
        expect(incomeDay('2026-01-01')).toBe('2026-01-01');
        expect(incomeDay('2026-01-01 00:00:00')).toBe('2026-01-01');
        expect(incomeDay('2026-01-01T00:00:00+00:00')).toBe('2026-01-01');
    });

    it('has no day for anything else', () => {
        expect(incomeDay('')).toBeNull();
        expect(incomeDay('NaT')).toBeNull();
        expect(incomeDay(undefined)).toBeNull();
    });
});

describe('incomeWindow', () => {
    const win = incomeWindow('2026-12-23');

    it("counts a New Year's Day dividend in its own year", () => {
        expect(win.isYtd('2026-01-01')).toBe(true);
        expect(win.isPriorYtd('2026-01-01')).toBe(false);
        expect(win.isYtd('2025-12-31')).toBe(false);
    });

    it('stops the prior year at the same point in it', () => {
        expect(win.isPriorYtd('2025-01-01')).toBe(true);
        expect(win.isPriorYtd('2025-12-23')).toBe(true);
        expect(win.isPriorYtd('2025-12-24')).toBe(false);
        expect(win.isPriorYtd('2024-06-30')).toBe(false);
    });

    it('starts the trailing twelve months the day after a year ago', () => {
        expect(win.isTrailing12m('2025-12-23')).toBe(false);
        expect(win.isTrailing12m('2025-12-24')).toBe(true);
        expect(win.isTrailing12m('2026-12-23')).toBe(true);
    });

    it('follows the market year, not the device year, across New Year', () => {
        // 1 Jan in Bangkok while New York is still on 31 Dec: the market's
        // today is what is passed in, and the year follows it.
        const eve = incomeWindow('2026-12-31');
        expect(eve.isYtd('2026-03-10')).toBe(true);
        expect(eve.isYtd('2027-01-01')).toBe(false);
    });

    it('survives 29 February', () => {
        const leap = incomeWindow('2028-02-29');
        expect(leap.isPriorYtd('2027-02-28')).toBe(true);
        expect(leap.isPriorYtd('2027-03-01')).toBe(false);
        expect(leap.isTrailing12m('2027-02-28')).toBe(false);
        expect(leap.isTrailing12m('2027-03-01')).toBe(true);
    });
});
