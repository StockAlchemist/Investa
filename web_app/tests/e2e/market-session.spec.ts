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
