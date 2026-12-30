import { test, expect } from '@playwright/test';
import { loginAsMockUser } from './helpers/mock-api';

test.describe('Vault themes', () => {
    test.beforeEach(async ({ page }) => {
        await loginAsMockUser(page);
    });

    test('are chosen in Settings, survive a reload and return to Ledger', async ({ page }) => {
        const openAppearance = async () => {
            await page.getByRole('button', { name: 'Settings', exact: true }).first().click();
            await page.getByRole('button', { name: 'Appearance', exact: true }).first().click();
        };
        await page.goto('/');
        await openAppearance();
        const ground = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);

        await page.getByRole('radio', { name: 'Vault Dark' }).click();
        await expect(page.locator('html')).toHaveClass(/vault-dark/);
        await expect.poll(ground).toBe('rgb(13, 18, 16)');

        // The dashboard's hero figure is set in Networth's serif, not the interface face.
        await page.goto('/');
        await expect(page.locator('html')).toHaveClass(/vault-dark/);
        await page.getByRole('button', { name: 'Dashboard', exact: true }).first().click();
        await expect(page.locator('.hero-figure').first()).toHaveCSS('font-family', /New York/);

        await openAppearance();
        await page.getByRole('radio', { name: 'Vault Light' }).click();
        await expect.poll(ground).toBe('rgb(244, 241, 234)');

        await page.getByRole('radio', { name: 'Light', exact: true }).click();
        await expect(page.locator('html')).not.toHaveClass(/vault/);
        await expect.poll(ground).toBe('rgb(245, 244, 239)');
    });
});
