import { test, expect } from '@playwright/test';
import { loginAsMockUser } from './helpers/mock-api';
import { MOCK_SUMMARY_USD } from './helpers/mock-data';

// Prices move from 04:00 to 20:00 New York time, not only in the regular
// session: the header names the session, and the portfolio keeps polling
// through pre-market and after-hours.

const STATUS = {
    pre: { is_open: false, session: 'pre', is_trading: true },
    regular: { is_open: true, session: 'regular', is_trading: true },
    post: { is_open: false, session: 'post', is_trading: true },
    closed: { is_open: false, session: 'closed', is_trading: false },
} as const;

const LABEL = { pre: 'Pre-market', regular: 'Live', post: 'After hours', closed: 'Closed' } as const;
const A11Y = { pre: 'Pre-market trading', regular: 'Market open', post: 'After-hours trading', closed: 'Market closed' } as const;

for (const session of ['pre', 'regular', 'post', 'closed'] as const) {
    test(`the desktop header names the ${session} session`, async ({ page }) => {
        await loginAsMockUser(page);
        await page.route(/\/api\/market_status(\/|\?|$)/, route => route.fulfill({ json: STATUS[session] }));
        await page.setViewportSize({ width: 1600, height: 900 });
        await page.goto('/');
        const badge = page.getByTestId('market-session-badge');
        await expect(badge).toHaveText(LABEL[session]);
        if (session === 'pre') await badge.screenshot({ path: test.info().outputPath('badge-pre.png') });
    });

    test(`the phone bar's dot says the ${session} session`, async ({ page }) => {
        await loginAsMockUser(page);
        await page.route(/\/api\/market_status(\/|\?|$)/, route => route.fulfill({ json: STATUS[session] }));
        await page.setViewportSize({ width: 390, height: 844 });
        await page.goto('/');
        await expect(page.getByLabel(A11Y[session], { exact: true })).toBeVisible();
    });
}

test('a backend without sessions still reads as Live or Closed', async ({ page }) => {
    await loginAsMockUser(page);
    await page.route(/\/api\/market_status(\/|\?|$)/, route => route.fulfill({ json: { is_open: true } }));
    await page.setViewportSize({ width: 1600, height: 900 });
    await page.goto('/');
    await expect(page.getByTestId('market-session-badge')).toHaveText('Live');
});

for (const session of ['post', 'closed'] as const) {
    test(`the summary ${session === 'post' ? 'keeps polling after hours' : 'stops polling once closed'}`, async ({ page }) => {
        await page.clock.install();
        await loginAsMockUser(page);
        await page.route(/\/api\/market_status(\/|\?|$)/, route => route.fulfill({ json: STATUS[session] }));
        let summaryCalls = 0;
        await page.route(/\/api\/summary(\?|$)/, route => {
            summaryCalls += 1;
            return route.fulfill({ json: MOCK_SUMMARY_USD });
        });
        await page.setViewportSize({ width: 1280, height: 900 });
        await page.goto('/');
        await expect.poll(() => summaryCalls).toBeGreaterThan(0);
        const before = summaryCalls;
        await page.clock.runFor(61_000);
        if (session === 'post') {
            await expect.poll(() => summaryCalls).toBeGreaterThan(before);
        } else {
            await page.waitForTimeout(500);
            expect(summaryCalls).toBe(before);
        }
    });
}

// The hero's 1D chart runs over the whole trading day (04:00-20:00 New York)
// with pre-market and after hours on a faint band.
test('the hero 1D chart shades pre-market and after hours', async ({ page }) => {
    await loginAsMockUser(page);
    const windows = [{
        date: '2026-12-08',
        session_start: '2026-12-08T04:00:00-05:00',
        regular_open: '2026-12-08T09:30:00-05:00',
        regular_close: '2026-12-08T16:00:00-05:00',
        session_end: '2026-12-08T20:00:00-05:00',
    }];
    await page.route(/\/api\/market_status(\/|\?|$)/, route => route.fulfill({ json: { ...STATUS.closed, windows } }));
    await page.route(/\/api\/history(\/|\?|$)/, route => {
        const url = new URL(route.request().url());
        if (url.searchParams.get('period') !== '1d') return route.fallback();
        const at = ['05:00', '08:00', '09:30', '12:00', '16:00', '18:00', '19:55'];
        return route.fulfill({
            json: at.map((t, i) => ({ date: `2026-12-08T${t}:00-05:00`, value: 100000 + i * 250, twr: i * 0.25 })),
        });
    });
    await page.setViewportSize({ width: 1600, height: 900 });
    await page.goto('/');
    await expect(page.locator('[data-testid="hero-extended-hours-band"]')).toHaveCount(2);
});

// MTD draws half-hour steps, fetched when it is opened, from the daily
// history's last close before the month.
test('the hero MTD chart uses half-hour steps', async ({ page }) => {
    await loginAsMockUser(page);
    await page.clock.install({ time: new Date('2026-12-03T02:00:00Z') }); // 2 Dec, 21:00 New York
    const asked: string[] = [];
    await page.route(/\/api\/market_status(\/|\?|$)/, route => route.fulfill({ json: STATUS.closed }));
    await page.route(/\/api\/history(\/|\?|$)/, route => {
        const q = new URL(route.request().url()).searchParams;
        // The official close, a little off the half-hour bar's.
        if (q.get('interval') === '1d') {
            return route.fulfill({ json: [{ date: '2026-11-30T16:00:00-05:00', value: 100500, twr: 0 }] });
        }
        if (q.get('period') !== 'mtd') return route.fallback();
        asked.push(q.get('interval') ?? '');
        const at = ['11-30T16:00', '12-01T04:00', '12-01T09:30', '12-01T16:00', '12-02T09:30', '12-02T20:00'];
        return route.fulfill({
            json: at.map((t, i) => ({ date: `2026-${t}:00-05:00`, value: 100000 + i * 1000, twr: i })),
        });
    });
    await page.setViewportSize({ width: 1600, height: 900 });
    await page.goto('/');
    const hero = page.getByRole('region', { name: 'Portfolio value' });
    await expect(hero.getByRole('radio', { name: 'MTD' })).toBeVisible();
    expect(asked).toEqual([]);
    await hero.getByRole('radio', { name: 'MTD' }).click();
    await expect(hero).toContainText('4.48%');
    expect(asked).toEqual(['30m']);
    await expect(page.locator('[data-testid="hero-extended-hours-band"]')).toHaveCount(0);

    const chart = (await hero.locator('.recharts-surface').boundingBox())!;
    await page.mouse.move(chart.x + chart.width * 0.4, chart.y + chart.height / 2);
    await expect(hero).toContainText('Tue, 01 Dec 9:30 AM');
    await expect(hero).toContainText('since 30 Nov 4:00 PM');
});

// 1M, 3M and 6M step through the day. Those bars are slow to gather the first
// time, so the daily graph stands in until they arrive.
test('the 1M graph shows its daily points, then half-hour steps', async ({ page }) => {
    await loginAsMockUser(page);
    await page.route(/\/api\/market_status(\/|\?|$)/, route => route.fulfill({ json: STATUS.closed }));
    const asked = new Set<string>();
    let release = () => {};
    const held = new Promise<void>(resolve => { release = resolve; });
    await page.route(/\/api\/history(\/|\?|$)/, async route => {
        const q = new URL(route.request().url()).searchParams;
        const interval = q.get('interval') ?? '';
        if (q.get('period') !== '1m') return route.fallback();
        asked.add(interval);
        const days = ['2026-12-01', '2026-12-02', '2026-12-03', '2026-12-04'];
        if (interval === '1d') {
            return route.fulfill({
                json: days.map((d, i) => ({ date: `${d}T21:00:00+00:00`, value: 100000 + i * 1000, twr: i, drawdown: 0 })),
            });
        }
        await held;
        return route.fulfill({
            json: days.flatMap((d, i) => ['14:30', '17:00', '20:30'].map((t, k) => ({
                date: `${d}T${t}:00+00:00`, value: 100000 + i * 1000 + k * 100, twr: i + k / 10, drawdown: 0,
            }))),
        });
    });
    await page.setViewportSize({ width: 1600, height: 1300 });
    await page.goto('/');
    const graph = page.locator('[data-testid="performance-graph"]');
    await graph.scrollIntoViewIfNeeded();
    await graph.getByRole('radio', { name: '1M', exact: true }).click();
    const plot = graph.locator('.recharts-wrapper > .recharts-surface');
    await expect(plot).toBeVisible();
    await expect.poll(() => [...asked].sort()).toEqual(['1d', '30m']);

    const hover = async () => {
        await plot.scrollIntoViewIfNeeded();
        const box = (await plot.boundingBox())!;
        await page.mouse.move(box.x + box.width / 2 + 3, box.y + box.height / 2);
        await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
        return graph.locator('.recharts-tooltip-wrapper').innerText();
    };
    await expect.poll(hover).toMatch(/0[23] Dec 2026/);
    release();
    await expect.poll(hover).toMatch(/(Wed, 02|Thu, 03) Dec \d{1,2}:\d{2} [AP]M/);
    // The axis still names days, each once.
    const labels = (await plot.locator('text').allTextContents()).filter(t => /^\d{2} [A-Z]/.test(t));
    expect(labels).toEqual(['01 Dec', '02 Dec', '03 Dec', '04 Dec']);
});
