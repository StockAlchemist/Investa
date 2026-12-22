import { expect, test } from '@playwright/test';
import { loginAsMockUser } from './helpers/mock-api';

test('the outline of a focused watchlist tab is not cropped', async ({ page }) => {
    await loginAsMockUser(page);
    await page.goto('/?section=watchlist');

    const row = page.getByTestId('watchlist-tabs');
    const tab = row.getByRole('button').first();

    // A click picks a list without drawing an outline; the keyboard draws one.
    await tab.click();
    await expect(tab).toHaveCSS('outline-style', 'none');
    await expect(tab).toHaveCSS('box-shadow', /0\.08/);
    await page.keyboard.press('Tab');
    const focused = row.locator(':focus-visible');
    await expect(focused).toHaveCSS('outline-style', 'solid');

    // Nothing between the outline and the row's edge clips it.
    await expect(row).toHaveCSS('overflow-x', 'visible');
    await expect(row).toHaveCSS('overflow-y', 'visible');
});
