import { test, expect, type Page } from '@playwright/test';
import { loginAsMockUser } from './helpers/mock-api';
import { MOCK_SUMMARY_THB } from './helpers/mock-data';

// The desktop title bar must never be wider than the window. Its optional
// items (value badge, market status, index tiles, search box) are sized
// against the bar's own width, which the sidebar shrinks, so every desktop
// width is checked with the sidebar open, in the widest configuration the
// controls can take: THB with its FX rate, a multi-account selection, the
// "Calculated" time and all three index tiles.
const WIDTHS = [768, 900, 1024, 1180, 1280, 1366, 1440, 1536, 1600, 1728, 1920, 2200, 2560];

async function openWidest(page: Page, width: number) {
    await loginAsMockUser(page);
    await page.route(/\/api\/market_status(\/|\?|$)/, route =>
        route.fulfill({ json: { is_open: false, session: 'pre', is_trading: true } }));
    await page.route(/\/api\/summary(\/|\?|$)/, route =>
        route.fulfill({ json: { ...MOCK_SUMMARY_THB, freshness: { calculated_at: Date.now() / 1000, refreshing: false } } }));
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/?section=dashboard&currency=THB&account=Roth%20IRA&account=Taxable');
    const header = page.locator('header:has(h1.page-title)');
    await expect(header).toBeVisible();
    await expect(header.getByRole('button', { name: /2 Acc/ })).toBeVisible();
    return header;
}

for (const width of WIDTHS) {
    test(`the title bar fits a ${width}px window`, async ({ page }) => {
        const header = await openWidest(page, width);
        await expect.poll(() => header.evaluate((el) => {
            let right = 0;
            el.querySelectorAll('*').forEach((c) => {
                const r = c.getBoundingClientRect();
                if (r.width > 0 && r.height > 0) right = Math.max(right, r.right);
            });
            return right;
        })).toBeLessThanOrEqual(width);
        expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    });
}

test('a wide window still shows every optional item', async ({ page }) => {
    const header = await openWidest(page, 2560);
    await expect(header.getByTestId('market-session-badge')).toBeVisible();
    await expect(header.getByText(/^Calculated /)).toBeVisible();
    await expect(header.getByText('S&P', { exact: true })).toBeVisible();
});

// The index tiles outrank the search box (the sidebar's ⌘K search covers it),
// so a common laptop window — 1440px, a ~1160px bar beside the sidebar — still
// shows them.
test('a laptop-width window keeps the index tiles', async ({ page }) => {
    const header = await openWidest(page, 1440);
    await expect(header.getByText('S&P', { exact: true })).toBeVisible();
});
