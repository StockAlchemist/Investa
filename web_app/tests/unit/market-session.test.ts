import { describe, expect, it } from 'vitest';
import {
    isTradingSession,
    marketSessionA11y,
    marketSessionLabel,
    marketSessionOf,
} from '../../lib/market_session';

describe('marketSessionOf', () => {
    it('reads the session the backend reports', () => {
        expect(marketSessionOf({ is_open: false, session: 'pre', is_trading: true })).toBe('pre');
        expect(marketSessionOf({ is_open: false, session: 'post', is_trading: true })).toBe('post');
        expect(marketSessionOf({ is_open: true, session: 'regular', is_trading: true })).toBe('regular');
        expect(marketSessionOf({ is_open: false, session: 'closed', is_trading: false })).toBe('closed');
    });

    it('falls back to is_open for a backend that predates sessions', () => {
        expect(marketSessionOf({ is_open: true })).toBe('regular');
        expect(marketSessionOf({ is_open: false })).toBe('closed');
    });

    it('is unknown until the status has loaded', () => {
        expect(marketSessionOf(undefined)).toBeUndefined();
    });
});

describe('isTradingSession', () => {
    it('keeps polling through pre-market and after-hours', () => {
        expect(isTradingSession('pre')).toBe(true);
        expect(isTradingSession('regular')).toBe(true);
        expect(isTradingSession('post')).toBe(true);
        expect(isTradingSession('closed')).toBe(false);
        expect(isTradingSession(undefined)).toBe(false);
    });
});

describe('labels', () => {
    it('names each session in the header and to a screen reader', () => {
        expect(marketSessionLabel('regular')).toBe('Live');
        expect(marketSessionLabel('pre')).toBe('Pre-market');
        expect(marketSessionLabel('post')).toBe('After hours');
        expect(marketSessionLabel('closed')).toBe('Closed');
        expect(marketSessionA11y('pre')).toBe('Pre-market trading');
        expect(marketSessionA11y('closed')).toBe('Market closed');
    });
});
