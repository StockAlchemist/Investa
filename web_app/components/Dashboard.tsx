import { memo, lazy, Suspense, useState, useEffect, useRef, useMemo } from 'react';
import { PortfolioSummary, PerformanceData, DividendEvent, EarningsEvent } from '../lib/api';
import { formatCurrency, cn } from '../lib/utils';
import { MetricCard } from './MetricCard';
import { COMPLEX_METRIC_IDS, DEFAULT_ITEMS, TOP_SECTION_IDS } from '../lib/dashboard_constants';
import {
    TrendingUp, TrendingDown, DollarSign, Percent,
    Activity, PiggyBank, Receipt, PieChart, Loader2, Zap,
    ArrowUpRight, ArrowDownRight,
} from 'lucide-react';
import { AreaChart, Area, ResponsiveContainer, XAxis, YAxis, Tooltip, ReferenceArea } from 'recharts';
import { boundsForInstant, extendedRuns, type SessionBounds, type SessionWindow } from '@/lib/market_session';
import { Holding } from '@/lib/api';
import { Skeleton } from '@/components/ui/skeleton';
import TodayStrip from './dashboard/TodayStrip';
import DashboardEvents from './dashboard/DashboardEvents';
import DashboardInsights from './dashboard/DashboardInsights';
import MarketTrendPanel from './dashboard/MarketTrendPanel';
import { marketToday, DEFAULT_MARKET_TIMEZONE, formatMarketTime, formatCalendarDate, chartDay } from '@/lib/market_time';

const RiskMetrics       = lazy(() => import('./RiskMetrics'));
const PortfolioDonut    = lazy(() => import('./PortfolioDonut'));
const SectorAttribution = lazy(() => import('./AttributionChart').then(m => ({ default: m.SectorAttribution })));
const TopContributors   = lazy(() => import('./AttributionChart').then(m => ({ default: m.TopContributors })));

const AnalyticsFallback = () => (
    <div className="h-full rounded-xl bg-muted/30 animate-pulse flex items-center justify-center min-h-[200px]">
        <Loader2 className="w-5 h-5 animate-spin text-muted-foreground/40" />
    </div>
);

interface DashboardProps {
    summary: PortfolioSummary;
    currency: string;
    history?: PerformanceData[];
    historyLoading?: boolean;
    isMarketOpen?: boolean;
    isTrading?: boolean;
    sessionWindows?: SessionWindow[];
    valuationTime?: number;
    wtdHistory?: PerformanceData[];
    /** Half-hourly history of the market month, for the hero's MTD window. */
    mtdHistory?: PerformanceData[];
    /** MTD was chosen: its history is fetched only then. */
    onOpenMTD?: () => void;
    isLoading?: boolean;
    isRefreshing?: boolean;
    isError?: boolean;
    onRetry?: () => void;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    riskMetrics?: any;
    riskMetricsLoading?: boolean;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    portfolioHealth?: any;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    attributionData?: any;
    attributionLoading?: boolean;
    holdings?: Holding[];
    visibleItems: string[];
    accounts?: string[];
    themeColor?: string;
    showClosed?: boolean;
    /** Complex widget IDs to exclude from the Analytics grid — useful when the
     *  parent wants to render them in a specific position (e.g. risk metrics
     *  rendered after the performance graph on the dashboard tab). */
    excludeFromAnalytics?: string[];
    /** Upcoming dividend events surfaced in the Events panel. */
    dividendEvents?: DividendEvent[];
    /** Earnings dates — scheduled and just-reported — shown beside dividends in the Events panel. */
    earningsEvents?: EarningsEvent[];
    /** Longer (1y/daily) history used by the hero period selector. */
    longHistory?: PerformanceData[];
    /** Header index quotes, fetched separately from /summary. Falls back to
     *  summary.metrics.indices when not provided. */
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    indices?: Record<string, any>;
}

// ── Animated number hook ─────────────────────────────────────────────────────
function useAnimatedNumber(target: number, duration = 600): number {
    const [current, setCurrent] = useState(target);
    const prevRef = useRef(target);
    const rafRef  = useRef<number>(0);
    const startRef = useRef<number>(0);

    useEffect(() => {
        const from = prevRef.current;
        if (from === target) return;
        prevRef.current = target;
        const startTime = performance.now();
        startRef.current = startTime;

        const tick = (now: number) => {
            const elapsed = now - startTime;
            const t = Math.min(elapsed / duration, 1);
            const ease = 1 - Math.pow(1 - t, 3); // ease-out-cubic
            setCurrent(from + (target - from) * ease);
            if (t < 1) rafRef.current = requestAnimationFrame(tick);
        };
        cancelAnimationFrame(rafRef.current);
        rafRef.current = requestAnimationFrame(tick);
        return () => cancelAnimationFrame(rafRef.current);
    }, [target, duration]);

    return current;
}

// ── Portfolio hero card ───────────────────────────────────────────────────────
interface HeroCardProps {
    marketValue: number | null | undefined;
    dayGL: number | null;
    dayGLPct: number | null;
    cumTWR: number | null | undefined;
    annTWR: number | null | undefined;
    irr: number | null | undefined;
    currency: string;
    isLoading: boolean;
    isRefreshing: boolean;
    themeColor: string;
    history?: PerformanceData[];      // intraday (1d / 5m)
    historyLoading?: boolean;
    isMarketOpen?: boolean;
    /** Any session is trading (pre-market, regular or after hours): the live
     *  value is appended to the chart's end. */
    isTrading?: boolean;
    /** Trading-day windows from `/market_status`, for the 1D axis and bands. */
    sessionWindows?: SessionWindow[];
    valuationTime?: number;
    wtdHistory?: PerformanceData[];   // intraday (5d / 15m)
    mtdHistory?: PerformanceData[];   // intraday (mtd / 30m)
    onOpenMTD?: () => void;
    longHistory?: PerformanceData[];  // 1y / daily
}

type HeroPeriod = 'day' | 'wtd' | 'mtd' | 'ytd' | '1y';

const HERO_PERIODS: { key: HeroPeriod; label: string }[] = [
    { key: 'day', label: '1D' },
    { key: 'wtd', label: 'WTD' },
    { key: 'mtd', label: 'MTD' },
    { key: 'ytd', label: 'YTD' },
    { key: '1y', label: '1Y' },
];

// Cutoff date (UTC midnight) for a given period in market-local time — anything on/after this counts.
function periodCutoff(period: HeroPeriod): Date {
    const todayStr = marketToday(DEFAULT_MARKET_TIMEZONE);
    const [y, m, d] = todayStr.split('-').map(Number);
    const dateUtc = new Date(Date.UTC(y, m - 1, d));
    if (period === 'wtd') {
        // Monday-anchored week.
        const dow = (dateUtc.getUTCDay() + 6) % 7; // 0..6, Monday = 0
        dateUtc.setUTCDate(dateUtc.getUTCDate() - dow);
    } else if (period === 'mtd') {
        dateUtc.setUTCDate(1);
    } else if (period === 'ytd') {
        dateUtc.setUTCMonth(0, 1);
    } else if (period === '1y') {
        dateUtc.setUTCFullYear(dateUtc.getUTCFullYear() - 1);
    } // 'day' handled by caller (uses intraday history)
    return dateUtc;
}

/** The half-hourly month, started from the daily history's last close before it.
 *  Half-hour bars miss the closing auction, which sets the official close and
 *  moves prices most at a month's end. */
function monthFromDailyClose(month: PerformanceData[], daily: PerformanceData[] | undefined, cutoffMs: number): PerformanceData[] {
    const close = (daily ?? []).filter(d => typeof d.value === 'number' && new Date(d.date).getTime() < cutoffMs).pop();
    return close ? [close, ...month.filter(d => new Date(d.date).getTime() >= cutoffMs)] : month;
}

interface HeroPoint { date: string; value: number }

/** An intraday point carries a clock time; a daily one is a bare calendar day. */
const hasClockTime = (date: string) => /\d{2}:\d{2}/.test(date);

/** A hero point's moment in the app's notation: `Wed, 05 Aug 10:30 AM` on the
 *  market's clock for an intraday point, `05 Aug 2026` for a daily one. */
function heroPointLabel(date: string, { weekday = true } = {}): string {
    return hasClockTime(date)
        ? formatMarketTime(date, { weekday })
        : formatCalendarDate(chartDay(date));
}

/** Hover card for the hero chart: when, the value then, and the move since
 *  the start of the selected window — signed, in the gain/loss colour. */
function HeroTooltip({ active, payload, start, currency }: {
    active?: boolean;
    payload?: { payload: HeroPoint }[];
    start: HeroPoint;
    currency: string;
}) {
    if (!active || !payload?.length) return null;
    const point = payload[0].payload;
    const change = point.value - start.value;
    const pct = start.value !== 0 ? (change / start.value) * 100 : null;
    const up = change >= 0;
    const sign = up ? '+' : '-';
    return (
        <div className="min-w-[200px] rounded-inset border border-border bg-popover px-3 py-2.5 shadow-[0_12px_32px_rgb(22_23_27/0.12)] dark:shadow-[0_12px_32px_rgb(0_0_0/0.5)]">
            <p className="text-xs leading-4 text-muted-foreground whitespace-nowrap">{heroPointLabel(point.date)}</p>
            <p className="mt-1 text-[15px] leading-5 font-semibold tabular-nums text-foreground whitespace-nowrap">
                {formatCurrency(point.value, currency)}
            </p>
            <p className={cn('mt-0.5 text-xs leading-4 font-semibold tabular-nums whitespace-nowrap', up ? 'text-up' : 'text-down')}>
                {sign}{formatCurrency(Math.abs(change), currency)}
                {pct != null && <> · {sign}{Math.abs(pct).toFixed(2)}%</>}
            </p>
            <p className="text-xs leading-4 text-muted-foreground whitespace-nowrap">
                since {heroPointLabel(start.date, { weekday: false })}
            </p>
        </div>
    );
}

// The hero chart: the portfolio's path over the selected window. Ledger draws
// it in the accent whatever the sign — the figure beside it already says gain
// or loss, with its sign — over a flat 6% tint, not a gradient. Hovering shows
// the value at that moment and the move since the window began. Returns null
// if there isn't enough variation to draw a meaningful line.
//
// 1D runs on a time axis over the day's whole trading session (04:00-20:00 New
// York, `bounds`), so the line fills it as the day goes on; the other windows
// space their points evenly. Pre-market and after hours sit on a faint neutral
// band either way.
function HeroSparkline({ history, currency, bounds, windows, showExtended = true }: {
    history: HeroPoint[];
    currency: string;
    bounds?: SessionBounds | null;
    windows?: SessionWindow[];
    /** Off for a month, where a pair of bands a day would stripe the chart. */
    showExtended?: boolean;
}) {
    const series = history
        .filter(d => typeof d.value === 'number' && d.value > 0 && !!d.date)
        .map(d => ({ ...d, t: new Date(d.date).getTime() }));
    if (series.length < 2) return null;
    const values = series.map(s => s.value);
    const max = Math.max(...values);
    if (max <= 0) return null;

    let bands: Array<[number | string, number | string]> = [];
    if (bounds) {
        bands = [[bounds.start, bounds.open]];
        if (bounds.end > bounds.close) bands.push([bounds.close, bounds.end]);
    } else if (showExtended && series.every(d => hasClockTime(d.date))) {
        const byTs = new Map(series.map(d => [d.t, d.date]));
        bands = extendedRuns(series.map(d => d.t), windows)
            .map(([a, b]) => [byTs.get(a) ?? a, byTs.get(b) ?? b]);
    }

    return (
        <div className="h-36 lg:h-44 w-full">
            <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={series} margin={{ top: 4, right: 0, bottom: 0, left: 0 }}>
                    {bounds ? (
                        <XAxis hide dataKey="t" type="number" scale="time" domain={[bounds.start, bounds.end]} allowDataOverflow />
                    ) : (
                        <XAxis hide dataKey="date" type="category" />
                    )}
                    <YAxis hide domain={[(d: number) => d * 0.999, (d: number) => d * 1.001]} />
                    {bands.map(([x1, x2]) => (
                        <ReferenceArea
                            key={`ext-${x1}`}
                            x1={x1}
                            x2={x2}
                            ifOverflow="hidden"
                            fill="hsl(var(--muted-foreground))"
                            fillOpacity={0.07}
                            strokeOpacity={0}
                            data-testid="hero-extended-hours-band"
                        />
                    ))}
                    <Tooltip
                        content={<HeroTooltip start={series[0]} currency={currency} />}
                        cursor={{ stroke: 'hsl(var(--muted-foreground))', strokeWidth: 1, strokeDasharray: '3 3' }}
                        isAnimationActive={false}
                        allowEscapeViewBox={{ x: false, y: true }}
                        wrapperStyle={{ outline: 'none', zIndex: 20 }}
                    />
                    <Area
                        type="monotone"
                        dataKey="value"
                        stroke="hsl(var(--primary))"
                        strokeWidth={2}
                        fill="hsl(var(--primary))"
                        fillOpacity={0.06}
                        dot={false}
                        activeDot={{ r: 4, fill: 'hsl(var(--primary))', stroke: 'hsl(var(--card))', strokeWidth: 2 }}
                        isAnimationActive={false}
                    />
                </AreaChart>
            </ResponsiveContainer>
        </div>
    );
}

/** The series with the live value at its end: replacing the last point when it
 *  is the same moment (or, for daily points, the same market day), else
 *  appended. So the chart ends where the headline figure does, in pre-market
 *  and after hours as in the regular session. */
function withLivePoint(series: HeroPoint[], value: number, nowMs: number): HeroPoint[] {
    if (series.length === 0) return series;
    const out = series.slice();
    const last = out[out.length - 1];
    if (!hasClockTime(last.date)) {
        const today = marketToday(DEFAULT_MARKET_TIMEZONE);
        if (last.date.slice(0, 10) === today) {
            out[out.length - 1] = { date: last.date, value };
        } else if (last.date.slice(0, 10) < today) {
            out.push({ date: today, value });
        }
        return out;
    }
    const lastMs = new Date(last.date).getTime();
    if (out.length === 1 || (Number.isFinite(lastMs) && nowMs - lastMs > 30 * 1000)) {
        out.push({ date: new Date(nowMs).toISOString(), value });
    } else {
        out[out.length - 1] = { date: last.date, value };
    }
    return out;
}

function StatPill({
    label, value, sub, isLoading,
}: {
    label: string;
    value: number | null | undefined;
    sub?: string;
    isLoading: boolean;
}) {
    if (value == null) return null;
    const positive = value >= 0;
    return (
        <div className="flex flex-col gap-0.5 min-w-0">
            <p className="text-xs leading-4 text-muted-foreground whitespace-nowrap">{label}</p>
            {isLoading ? (
                <Skeleton className="h-6 w-16 rounded" />
            ) : (
                <p className={cn(
                    'text-[17px] leading-6 font-semibold tabular-nums whitespace-nowrap',
                    positive ? 'text-up' : 'text-down',
                )}>
                    {positive ? '+' : '-'}{Math.abs(value).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%
                </p>
            )}
            <p className="text-xs leading-4 text-ink-2 tabular-nums">{sub && !isLoading ? sub : '\u00a0'}</p>
        </div>
    );
}

function PortfolioHeroCard({
    marketValue, dayGL, dayGLPct, cumTWR, annTWR, irr,
    currency, isLoading, isRefreshing, themeColor, history, historyLoading = false, isTrading = false, sessionWindows, valuationTime, wtdHistory, mtdHistory, onOpenMTD, longHistory,
}: HeroCardProps) {
    const animatedValue  = useAnimatedNumber(marketValue ?? 0);
    const animatedDayGL  = useAnimatedNumber(dayGL ?? 0);
    const animatedDayPct = useAnimatedNumber(dayGLPct ?? 0);
    const positive = (dayGL ?? 0) >= 0;
    const hasPerf = cumTWR != null || irr != null;
    void themeColor;

    const [heroPeriod, setHeroPeriod] = useState<HeroPeriod>('day');

    // Derive the series + period return for the currently-selected window.
    const liveValue = isTrading && valuationTime && typeof marketValue === 'number' && marketValue > 0 ? marketValue : null;
    const liveAt = liveValue != null ? valuationTime ?? null : null;
    const periodView = useMemo(() => {
        if (heroPeriod === 'day') {
            let series = (history ?? []).filter(d => typeof d.value === 'number' && (d.value as number) > 0).map(d => ({ date: d.date, value: d.value as number }));
            if (liveValue != null && liveAt != null && series.length >= 1) series = withLivePoint(series, liveValue, liveAt);
            return { series, pct: dayGLPct ?? null, abs: dayGL ?? null };
        }
        const cutoff = periodCutoff(heroPeriod);
        const cutoffMs = cutoff.getTime();
        // MTD draws the daily closes until its half-hourly history arrives.
        const historyToUse = heroPeriod === 'wtd' ? wtdHistory
            : heroPeriod === 'mtd' && mtdHistory?.length ? monthFromDailyClose(mtdHistory, longHistory, cutoffMs)
            : longHistory;
        const longRows = (historyToUse ?? []).filter(d => typeof d.value === 'number' && d.date);
        if (longRows.length === 0) return { series: [], pct: null, abs: null };
        const sliced = longRows.filter(d => new Date(d.date).getTime() >= cutoffMs);
        // Anchor the period to the last point before the cutoff so the first
        // delta represents the move INTO the period (avoids a misleading flat
        // baseline if the cutoff falls between data points).
        const beforeIdx = longRows.findIndex(d => new Date(d.date).getTime() >= cutoffMs);
        const anchor = beforeIdx > 0 ? longRows[beforeIdx - 1] : (sliced[0] ?? longRows[0]);
        const tail = sliced.length > 0 ? sliced : longRows.slice(-1);
        let series = [anchor, ...tail].map(d => ({ date: d.date, value: d.value as number }));
        if (liveValue != null && liveAt != null) series = withLivePoint(series, liveValue, liveAt);
        const startVal = series[0]?.value;
        const endVal = series[series.length - 1]?.value;
        if (!startVal || !endVal) return { series, pct: null, abs: null };
        const abs = endVal - startVal;
        const pct = (abs / startVal) * 100;
        return { series, pct, abs };
    }, [heroPeriod, history, liveValue, liveAt, longHistory, wtdHistory, mtdHistory, dayGL, dayGLPct]);

    // 1D's axis: the chart day's trading session, from the backend's window.
    const dayBounds = useMemo(() => {
        if (heroPeriod !== 'day') return null;
        const pts = periodView.series.filter(d => hasClockTime(d.date));
        if (pts.length === 0) return null;
        return boundsForInstant(new Date(pts[pts.length - 1].date).getTime(), sessionWindows);
    }, [heroPeriod, periodView.series, sessionWindows]);

    const periodPositive = (periodView.pct ?? 0) >= 0;
    // The figure is shown in full, on one line, whatever its size: it steps
    // down as the string grows ($1,961,734.79 is 13 characters) rather than
    // ellipsising or spilling into the chart beside it. Set in the interface
    // sans with fixed-width digits, not the display serif: a condensed serif
    // "1" is barely wider than the comma beside it, and this is the figure
    // read most often.
    const heroFigure = formatCurrency(animatedValue, currency);
    const heroFigureSize =
        heroFigure.length > 15 ? 'text-3xl sm:text-4xl' :
        heroFigure.length > 12 ? 'text-[34px] sm:text-[44px]' :
        'text-4xl sm:text-5xl';
    const signed = (v: number) => (v >= 0 ? '+' : '-') + formatCurrency(Math.abs(v), currency);

    return (
        <section aria-label="Portfolio value" className="card-hero p-5 sm:p-7">
            <div className="grid gap-6 lg:gap-9 lg:grid-cols-[minmax(300px,auto)_minmax(0,1fr)]">

                {/* Left: the figure, today's move, and the three returns. */}
                <div className="flex flex-col gap-3.5 min-w-0">
                    <div className="flex items-center gap-2">
                        <span className="section-label">Portfolio value</span>
                        {isRefreshing && !isLoading && (
                            <Loader2 className="w-3 h-3 animate-spin text-muted-foreground" />
                        )}
                    </div>

                    {isLoading ? (
                        <div className="space-y-3">
                            <Skeleton className="h-14 w-64 rounded-lg" />
                            <Skeleton className="h-6 w-40 rounded-md" />
                        </div>
                    ) : (
                        <>
                            <span className={cn('hero-figure font-semibold leading-none tracking-[-0.02em] tabular-nums text-foreground whitespace-nowrap', heroFigureSize)}>
                                {heroFigure}
                            </span>
                            {dayGL !== null && (
                                <div className="flex items-center gap-2 whitespace-nowrap">
                                    <span className={cn(
                                        'inline-flex items-center gap-1 h-[26px] px-2 rounded-md text-[13px] font-semibold tabular-nums',
                                        positive ? 'bg-up-tint text-up' : 'bg-down-tint text-down',
                                    )}>
                                        {positive
                                            ? <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
                                            : <ArrowDownRight className="w-3.5 h-3.5" aria-hidden="true" />}
                                        {signed(animatedDayGL)}
                                        {dayGLPct !== null && <> · {animatedDayPct >= 0 ? '+' : '-'}{Math.abs(animatedDayPct).toFixed(2)}%</>}
                                    </span>
                                    <span className="text-[13px] text-muted-foreground">today</span>
                                </div>
                            )}
                        </>
                    )}

                    {hasPerf && (
                        <div className="mt-auto grid grid-cols-3 gap-3 pt-4 border-t border-border">
                            <StatPill label="Total TWR" value={cumTWR} sub="since start" isLoading={isLoading} />
                            <StatPill label="Ann. TWR" value={annTWR} sub="p.a." isLoading={isLoading} />
                            <StatPill label="IRR (MWR)" value={irr} sub="p.a." isLoading={isLoading} />
                        </div>
                    )}
                </div>

                {/* Right: the period picker, the window's return, the chart. */}
                {!isLoading && (
                    <div className="flex flex-col gap-3 min-w-0">
                        <div className="flex flex-wrap items-center justify-between gap-3">
                            {periodView.pct != null && periodView.abs != null && heroPeriod !== 'day' ? (
                                <div className="inline-flex items-baseline gap-2 tabular-nums whitespace-nowrap">
                                    <span className={cn('text-sm font-semibold', periodPositive ? 'text-up' : 'text-down')}>
                                        {periodPositive ? '+' : '-'}{Math.abs(periodView.pct).toFixed(2)}%
                                    </span>
                                    <span className="text-[13px] text-ink-2">{signed(periodView.abs)}</span>
                                    <span className="text-xs text-muted-foreground">
                                        {HERO_PERIODS.find(p => p.key === heroPeriod)?.label}
                                    </span>
                                </div>
                            ) : <span className="text-[13px] text-muted-foreground">Intraday</span>}
                            <div role="radiogroup" aria-label="Chart period" className="segmented h-8">
                                {HERO_PERIODS.map(p => (
                                    <button
                                        key={p.key}
                                        type="button"
                                        role="radio"
                                        aria-checked={heroPeriod === p.key}
                                        onClick={() => {
                                            setHeroPeriod(p.key);
                                            if (p.key === 'mtd') onOpenMTD?.();
                                        }}
                                        className="text-xs min-w-9"
                                    >
                                        {p.label}
                                    </button>
                                ))}
                            </div>
                        </div>
                        {periodView.series.length > 1 ? (
                            <HeroSparkline history={periodView.series} currency={currency} bounds={dayBounds} windows={sessionWindows} showExtended={heroPeriod !== 'mtd'} />
                        ) : heroPeriod === 'day' && (historyLoading || isRefreshing) ? (
                            <Skeleton className="h-36 lg:h-44 w-full rounded-lg" />
                        ) : heroPeriod !== 'day' ? (
                            <p className="text-[13px] text-muted-foreground mt-2">
                                Not enough history yet to chart this period.
                            </p>
                        ) : null}
                    </div>
                )}
            </div>
        </section>
    );
}

// ── Main dashboard component ──────────────────────────────────────────────────
function DashboardInner({
    summary,
    currency,
    history = [],
    historyLoading = false,
    isMarketOpen = false,
    isTrading = isMarketOpen,
    sessionWindows,
    valuationTime,
    wtdHistory = [],
    mtdHistory = [],
    onOpenMTD,
    isLoading = false,
    isRefreshing = false,
    isError = false,
    onRetry,
    riskMetrics = {},
    riskMetricsLoading = false,
    portfolioHealth = null,
    attributionData = null,
    attributionLoading = false,
    holdings = [],
    visibleItems,
    accounts,
    themeColor = 'indigo-500',
    showClosed = false,
    excludeFromAnalytics = [],
    dividendEvents = [],
    earningsEvents = [],
    longHistory = [],
    indices,
}: DashboardProps) {
    const m  = summary?.metrics;

    if (isError && !isLoading && !m) {
        return (
            <div className="flex flex-col items-center justify-center p-12 gap-4">
                <p className="text-muted-foreground text-sm">Failed to load portfolio data.</p>
                {onRetry && (
                    <button
                        onClick={onRetry}
                        className="px-4 py-2 rounded-lg bg-primary text-primary-foreground text-sm hover:opacity-90 transition-opacity"
                    >
                        Retry
                    </button>
                )}
            </div>
        );
    }

    if (!m && !isLoading) {
        return (
            <div className="flex items-center justify-center p-12">
                <div className="animate-pulse flex flex-col items-center gap-3">
                    <div className="h-4 w-32 bg-muted rounded" />
                    <div className="h-8 w-48 bg-muted rounded" />
                </div>
            </div>
        );
    }

    const cashBalance    = m?.cash_balance ?? null;
    const dayGL          = m?.day_change_display ?? null;
    const dayGLPct       = m?.day_change_percent ?? null;
    const unrealizedGL   = m?.unrealized_gain ?? null;
    const fxGL           = m?.fx_gain_loss_display ?? null;
    const fxGLPct        = m?.fx_gain_loss_pct ?? null;
    const totalGain      = m?.total_gain ?? null;
    const realizedGain   = m?.realized_gain ?? null;

    // When every account in the current selection has a closure date <= today,
    // the backend gates rate-of-return metrics to null. The cards listed in
    // GATED_WHEN_CLOSED render "Closed" instead of "-" so the user understands
    // why the number is missing (vs. a transient calculation error).
    const allSelectedClosed = m?.all_selected_closed === true;
    const closedAccounts    = m?.closed_accounts ?? [];
    const GATED_WHEN_CLOSED = new Set(['totalReturn', 'annualTWR', 'mwr', 'ytdReturn', 'dividendYield']);

    let unrealizedGLPct: number | null = null;
    const costBasisHeld = m?.['cost_basis_held'] as number | undefined;
    if (m && m.unrealized_gain != null && costBasisHeld && costBasisHeld !== 0)
        unrealizedGLPct = (m.unrealized_gain / costBasisHeld) * 100;
    else if (m && m.unrealized_gain != null)
        unrealizedGLPct = 0;

    // Zero and missing are neutral; only a real gain or loss takes a colour.
    const pos = (v: number | null) => v == null || v === 0 ? 'text-muted-foreground' : v > 0 ? 'text-up' : 'text-down';
    // A return always travels with its sign, the way the hero strip prints it.
    const signedPct = (v: number) => `${v >= 0 ? '+' : '-'}${Math.abs(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%`;
    const subBadge = (v: number | null | undefined) =>
        v != null && v >= 0
            ? 'bg-up/12 text-up border-up/25'
            : 'bg-down/12 text-down border-down/25';

    const renderContent = (id: string, variant: 'card' | 'seamless' = 'card') => {
        if (allSelectedClosed && GATED_WHEN_CLOSED.has(id)) {
            const titleMap: Record<string, string> = {
                totalReturn: 'Total Return',
                annualTWR: 'Total TWR',
                mwr: 'IRR (MWR)',
                ytdReturn: 'YTD Return',
                dividendYield: 'Dividend Yield',
            };
            return (
                <MetricCard
                    title={titleMap[id]}
                    value="Closed"
                    isCurrency={false}
                    colorClass="text-muted-foreground"
                    isLoading={isLoading}
                    isRefreshing={isRefreshing}
                    accentColor={themeColor}
                    variant={variant}
                />
            );
        }
        switch (id) {
            case 'portfolioValue':
            case 'dayGL':
                return null; // handled by hero card
            case 'totalReturn':
                return <MetricCard title="Total Return" value={totalGain} subValue={m?.total_return_pct} colorClass={pos(totalGain)} valueClassName="text-[22px]" containerClassName="h-full" isHero currency={currency} isLoading={isLoading} isRefreshing={isRefreshing} icon={Activity} accentColor={themeColor} variant={variant} />;
            case 'annualTWR':
                return <MetricCard title="Total TWR" value={m?.cumulative_twr != null ? signedPct(m.cumulative_twr) : '—'} subValue={m?.annualized_twr != null ? `${signedPct(m.annualized_twr)} p.a.` : undefined} subValueClassName={subBadge(m?.annualized_twr)} isCurrency={false} colorClass={pos(m?.cumulative_twr ?? null)} isLoading={isLoading} isRefreshing={isRefreshing} icon={Percent} accentColor={themeColor} variant={variant} />;
            case 'mwr':
                return <MetricCard title="IRR (MWR)" value={m?.portfolio_mwr != null ? signedPct(m.portfolio_mwr) : '—'} subValue="p.a." subValueClassName={subBadge(m?.portfolio_mwr)} isCurrency={false} colorClass={pos(m?.portfolio_mwr ?? null)} isLoading={isLoading} isRefreshing={isRefreshing} icon={Activity} accentColor={themeColor} variant={variant} />;
            case 'unrealizedGL':
                return <MetricCard title="Unrealized G/L" value={unrealizedGL} subValue={unrealizedGLPct} colorClass={pos(unrealizedGL)} valueClassName="text-[22px]" containerClassName="h-full" isHero currency={currency} isLoading={isLoading} isRefreshing={isRefreshing} icon={TrendingUp} accentColor={themeColor} variant={variant} />;
            case 'fxGL':
                return <MetricCard title="FX Gain/Loss" value={fxGL} subValue={fxGLPct} colorClass={pos(fxGL)} containerClassName="h-full" isHero currency={currency} isLoading={isLoading} isRefreshing={isRefreshing} icon={DollarSign} accentColor={themeColor} variant={variant} />;
            case 'realizedGain':
                return <MetricCard title="Realized Gain" value={realizedGain} colorClass={pos(realizedGain)} valueClassName="text-[22px]" containerClassName="h-full" isHero currency={currency} isLoading={isLoading} isRefreshing={isRefreshing} icon={PiggyBank} accentColor={themeColor} variant={variant} />;
            case 'cashBalance':
                return <MetricCard title="Cash Balance" value={cashBalance} currency={currency} isLoading={isLoading} isRefreshing={isRefreshing} icon={DollarSign} valueClassName="text-[22px]" accentColor={themeColor} variant={variant} />;
            case 'ytdDividends':
                return <MetricCard title="Total Dividends" value={m?.dividends ?? 0} valueClassName="text-[22px]" containerClassName="h-full" isHero currency={currency} isLoading={isLoading} isRefreshing={isRefreshing} icon={DollarSign} accentColor={themeColor} variant={variant} />;
            case 'dividendYield':
                return <MetricCard title="Dividend Yield" value={m?.dividend_return_cumulative != null ? `${Math.abs(m.dividend_return_cumulative).toFixed(2)}%` : '—'} subValue={m?.dividend_return_annualized != null ? `${Math.abs(m.dividend_return_annualized).toFixed(2)}% p.a.` : undefined} subValueClassName={subBadge(m?.dividend_return_annualized)} isCurrency={false} colorClass={pos(m?.dividend_return_cumulative ?? null)} isLoading={isLoading} isRefreshing={isRefreshing} icon={Percent} accentColor={themeColor} variant={variant} />;
            case 'ytdReturn': {
                // The summary's YTD TWR (percent). Risk metrics carry the same
                // figure, from the same helper, as a fraction.
                const riskYtd = riskMetrics?.['YTD Return'];
                const ytd: number | null = m?.ytd_return ?? (riskYtd != null ? riskYtd * 100 : null);
                return <MetricCard title="YTD Return" value={ytd != null ? signedPct(ytd) : '—'} isCurrency={false} colorClass={pos(ytd)} isLoading={isLoading || (ytd == null && riskMetricsLoading)} isRefreshing={isRefreshing} icon={TrendingUp} accentColor={themeColor} variant={variant} />;
            }
            case 'maxDrawdown': {
                const maxDD = riskMetrics?.['Max Drawdown'] != null ? riskMetrics['Max Drawdown'] * 100 : m?.max_drawdown;
                return <MetricCard title="Max Drawdown" value={maxDD != null ? `${maxDD.toFixed(2)}%` : '—'} isCurrency={false} colorClass="text-down" isLoading={isLoading || riskMetricsLoading} isRefreshing={isRefreshing} icon={TrendingDown} accentColor={themeColor} variant={variant} />;
            }
            case 'volatility': {
                const vol = riskMetrics?.['Volatility (Ann.)'] != null ? riskMetrics['Volatility (Ann.)'] * 100 : m?.volatility_ann;
                return <MetricCard title="Volatility (Ann.)" value={vol != null ? `${vol.toFixed(2)}%` : '—'} isCurrency={false} isLoading={isLoading || riskMetricsLoading} isRefreshing={isRefreshing} icon={Activity} accentColor={themeColor} variant={variant} />;
            }
            case 'sharpeRatio': {
                const sharpe = riskMetrics?.['Sharpe Ratio'] ?? m?.sharpe_ratio;
                return <MetricCard title="Sharpe Ratio" value={sharpe != null ? sharpe.toFixed(2) : '—'} isCurrency={false} colorClass={(sharpe ?? 0) >= 1 ? 'text-up' : 'text-amber-600 dark:text-amber-400'} isLoading={isLoading || riskMetricsLoading} isRefreshing={isRefreshing} icon={Zap} accentColor={themeColor} variant={variant} />;
            }
            case 'beta': {
                const beta = riskMetrics?.['Beta'] ?? m?.beta;
                return <MetricCard title="Portfolio Beta" value={beta != null ? beta.toFixed(2) : '—'} isCurrency={false} colorClass={(beta ?? 1) > 1.2 ? 'text-amber-600 dark:text-amber-400' : 'text-up'} isLoading={isLoading || riskMetricsLoading} isRefreshing={isRefreshing} icon={Activity} accentColor={themeColor} variant={variant} />;
            }
            case 'fees':
                return <MetricCard title="Fees" value={m?.commissions ?? 0} colorClass="text-down" currency={currency} isLoading={isLoading} isRefreshing={isRefreshing} icon={Receipt} accentColor={themeColor} variant={variant} />;
            case 'taxes':
                return <MetricCard title="Taxes" value={m?.taxes ?? 0} colorClass="text-down" currency={currency} isLoading={isLoading} isRefreshing={isRefreshing} icon={Receipt} accentColor={themeColor} variant={variant} />;
            case 'riskMetrics':
                return <Suspense fallback={<AnalyticsFallback />}><RiskMetrics metrics={riskMetrics} portfolioHealth={portfolioHealth} isLoading={riskMetricsLoading!} isRefreshing={isRefreshing} /></Suspense>;
            case 'sectorContribution':
                return <Suspense fallback={<AnalyticsFallback />}><SectorAttribution data={attributionData} isLoading={attributionLoading!} isRefreshing={isRefreshing} currency={currency} /></Suspense>;
            case 'topContributors':
                return <Suspense fallback={<AnalyticsFallback />}><TopContributors data={attributionData} isLoading={attributionLoading!} isRefreshing={isRefreshing} currency={currency} accounts={accounts} showClosed={showClosed} /></Suspense>;
            case 'portfolioDonut':
                return (
                    <div className="metric-card card-shine h-full p-5 relative overflow-hidden group">
                        <div className="h-full relative z-10">
                            <div className="flex justify-between items-start mb-4">
                                <div className="flex items-center gap-2">
                                    <h3 className="section-label">Portfolio Composition</h3>
                                    {isRefreshing && !isLoading && <Loader2 className="w-2.5 h-2.5 animate-spin text-muted-foreground/40" />}
                                </div>
                                <div className="p-2 rounded-xl bg-cyan-500/15 dark:bg-cyan-500/20 text-cyan-500 group-hover:scale-110 group-hover:rotate-3 transition-all duration-300">
                                    <PieChart className="w-4 h-4" />
                                </div>
                            </div>
                            <div className="h-[calc(100%-48px)]">
                                <Suspense fallback={<AnalyticsFallback />}>
                                    <PortfolioDonut holdings={holdings} currency={currency} />
                                </Suspense>
                            </div>
                        </div>
                    </div>
                );
            default:
                return null;
        }
    };

    // Scalar items that are NOT the hero (portfolio value / day G/L) and NOT the
    // top-page sections (hero, today strip, events, insights).
    const compactItems = DEFAULT_ITEMS.filter(
        item => visibleItems.includes(item.id)
            && !COMPLEX_METRIC_IDS.includes(item.id)
            && !TOP_SECTION_IDS.includes(item.id)
    );

    const visibleComplexItems = DEFAULT_ITEMS.filter(
        item => visibleItems.includes(item.id)
            && COMPLEX_METRIC_IDS.includes(item.id)
            && !excludeFromAnalytics.includes(item.id)
    );

    const showEvents = visibleItems.includes('dashboardEvents');
    const showInsights = visibleItems.includes('dashboardInsights');
    const showTrendSignal = visibleItems.includes('trendSignal');

    return (
        <div className="mb-4 md:mb-10 space-y-4 md:space-y-5">

            {/* ── Closed-account banner ── */}
            {allSelectedClosed && (
                <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 dark:bg-amber-500/15 px-4 py-3 text-sm text-amber-900 dark:text-amber-200 flex items-start gap-3">
                    <Activity className="w-4 h-4 mt-0.5 shrink-0" />
                    <div>
                        <div className="font-semibold">
                            {closedAccounts.length === 1
                                ? `${closedAccounts[0]} is marked closed.`
                                : `${closedAccounts.length} closed accounts selected: ${closedAccounts.join(', ')}.`}
                        </div>
                        <div className="text-xs opacity-80 mt-0.5">
                            Rate-of-return metrics (TWR, IRR, YTD return, dividend yield) are hidden for closed accounts to avoid misleading values from residual dividends.
                        </div>
                    </div>
                </div>
            )}

            {/* ── Hero card ── */}
            {visibleItems.includes('portfolioHero') && (
                <PortfolioHeroCard
                    marketValue={m?.market_value}
                    dayGL={dayGL}
                    dayGLPct={dayGLPct}
                    cumTWR={allSelectedClosed ? null : m?.cumulative_twr}
                    annTWR={allSelectedClosed ? null : m?.annualized_twr}
                    irr={allSelectedClosed ? null : m?.portfolio_mwr}
                    currency={currency}
                    isLoading={isLoading}
                    isRefreshing={isRefreshing}
                    themeColor={themeColor}
                    history={history}
                    historyLoading={historyLoading}
                    isTrading={isTrading}
                    sessionWindows={sessionWindows}
                    valuationTime={valuationTime}
                    wtdHistory={wtdHistory}
                    mtdHistory={mtdHistory}
                    onOpenMTD={onOpenMTD}
                    longHistory={longHistory}
                />
            )}

            {/* ── Today panel: market context + movers ── */}
            {visibleItems.includes('todayStrip') && !isLoading && holdings.length > 0 && (
                <TodayStrip
                    holdings={holdings}
                    currency={currency}
                    portfolioDayChangePct={dayGLPct}
                    indices={indices ?? m?.indices}
                />
            )}

            {/* ── Events, with market trend + insights stacked beside them ──
                 Events is a long list; trend and insights are short. Sharing one
                 row with the two short panels stacked in the right column keeps
                 the fold tight instead of leaving a band of dead space. */}
            {(showEvents || showInsights || showTrendSignal) && (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 md:gap-5 items-start">
                    {showEvents && !isLoading && holdings.length > 0 && (
                        <DashboardEvents events={dividendEvents} earnings={earningsEvents} currency={currency} />
                    )}
                    {(showTrendSignal || showInsights) && (
                        <div className="flex flex-col gap-4 md:gap-5">
                            {showTrendSignal && <MarketTrendPanel />}
                            {showInsights && !isLoading && holdings.length > 0 && (
                                <DashboardInsights holdings={holdings} currency={currency} />
                            )}
                        </div>
                    )}
                </div>
            )}

            {/* ── Compact metric grid ── */}
            {compactItems.length > 0 && (
                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-6 gap-3">
                    {compactItems.map(item => (
                        <div key={item.id} className="w-full min-w-0">
                            {renderContent(item.id, 'seamless')}
                        </div>
                    ))}
                </div>
            )}

            {/* ── Analytics widgets ── */}
            {visibleComplexItems.length > 0 && (
                <>
                    <div className="flex items-center gap-3 pt-1">
                        <div className="h-px flex-1 bg-border" />
                        <span className="section-label tracking-[0.2em]">Analytics</span>
                        <div className="h-px flex-1 bg-border" />
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 md:gap-5">
                        {visibleComplexItems.map(item => (
                            <div key={item.id} className={item.colSpan}>
                                {renderContent(item.id)}
                            </div>
                        ))}
                    </div>
                </>
            )}
        </div>
    );
}

const Dashboard = memo(DashboardInner);
export default Dashboard;
