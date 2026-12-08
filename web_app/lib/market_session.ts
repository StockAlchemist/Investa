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
