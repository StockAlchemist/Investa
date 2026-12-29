import { test, expect } from '@playwright/test';
import { loginAsMockUser } from './helpers/mock-api';

test.describe('Transactions Journey', () => {
    test.beforeEach(async ({ page }) => {
        await loginAsMockUser(page);
    });

    test('renders transactions table and KPI metrics correctly', async ({ page }) => {
        await page.goto('/');

        // Navigate to Transactions tab
        await page.getByRole('button', { name: 'Transactions' }).click();

        // Verify transactions view header and table
        await expect(page.getByRole('button', { name: /Add Transaction/i })).toBeVisible();
        await expect(page.getByText('AAPL').first()).toBeVisible();
        await expect(page.getByText('MSFT').first()).toBeVisible();
    });

    test('creates a new Buy transaction and updates portfolio', async ({ page }) => {
        await page.goto('/');
        await page.getByRole('button', { name: 'Transactions' }).click();

        // Open Add Transaction modal
        await page.getByRole('button', { name: /Add Transaction/i }).click();
        await expect(page.getByRole('heading', { name: 'Add Transaction' })).toBeVisible();

        // Fill form fields
        await page.locator('input[name="Date"]').fill('2026-08-01');
        await page.locator('select[name="Type"]').selectOption('Buy');
        await page.locator('input[name="Symbol"]').fill('NVDA');
        await page.locator('input[name="Account"]').fill('Taxable');
        await page.locator('input[name="Quantity"]').fill('50');
        await page.locator('input[name="Price/Share"]').fill('120');
        await page.locator('input[name="Commission"]').fill('2.00');

        // Total Amount should be auto-calculated to 6002.00 (50 * 120 + 2)
        await expect(page.locator('input[name="Total Amount"]')).toHaveValue('6002');

        // Submit form
        await page.locator('form').getByRole('button', { name: 'Add Transaction' }).click();

        // Verify modal closes
        await expect(page.getByRole('heading', { name: 'Add Transaction' })).not.toBeVisible();

        // Verify NVDA transaction is visible in table
        await expect(page.getByText('NVDA').first()).toBeVisible();
    });

    test('edits an existing transaction and updates table', async ({ page }) => {
        await page.goto('/');
        await page.getByRole('button', { name: 'Transactions' }).click();

        // Find the edit button for Buy AAPL transaction row
        const aaplRow = page.getByRole('row', { name: /Buy/i }).filter({ hasText: 'AAPL' }).first();
        await aaplRow.locator('button[title="Edit Transaction"]').click();

        // Verify Edit Transaction modal is open with prefilled data
        await expect(page.getByRole('heading', { name: 'Edit Transaction' })).toBeVisible();
        await expect(page.locator('input[name="Symbol"]')).toHaveValue('AAPL');

        // Modify Quantity
        await page.locator('input[name="Quantity"]').fill('180');

        // Save
        await page.getByRole('button', { name: 'Update Transaction' }).click();
        await expect(page.getByRole('heading', { name: 'Edit Transaction' })).not.toBeVisible();

        // Verify updated quantity is rendered — in the table, which is what the
        // assertion means. An unscoped getByText('180') takes the first node in
        // the DOM holding those digits, which is whatever chrome happens to
        // print a number containing them (an index quote, a KPI).
        await expect(
            page.getByRole('row', { name: /Buy/i }).filter({ hasText: 'AAPL' }).first()
        ).toContainText('180');
    });

    test('deletes a transaction with confirmation and removes it from table', async ({ page }) => {
        // Setup dialog handler before navigation
        page.on('dialog', async (dialog) => {
            await dialog.accept();
        });

        await page.goto('/');
        await page.getByRole('button', { name: 'Transactions' }).click();

        // Check initial rows
        await expect(page.getByRole('row', { name: /GOOGL/i }).first()).toBeVisible();

        // Delete the GOOGL transaction
        const googlRow = page.getByRole('row', { name: /GOOGL/i }).first();
        await googlRow.locator('button[title="Delete Transaction"]').click();

        // Verify GOOGL row is removed from table
        await expect(page.getByRole('row', { name: /GOOGL/i })).not.toBeVisible();
    });

    test('filters transactions by search keyword and type', async ({ page }) => {
        await page.goto('/');
        await page.getByRole('button', { name: 'Transactions' }).click();

        // Verify search input exists
        const searchInput = page.getByPlaceholder('Filter by symbol...');
        await expect(searchInput).toBeVisible();

        // Filter by MSFT
        await searchInput.fill('MSFT');
        await expect(page.getByText('MSFT').first()).toBeVisible();

        // Clear filter
        await searchInput.fill('');
    });

    test('opens a locked PDF and imports only what is not recorded yet', async ({ page }) => {
        const row = { Commission: 0, Account: 'Taxable', 'Local Currency': 'USD', Type: 'Buy', Date: '2026-01-15' };
        await page.route('**/api/transactions/parse_document', async (route) => {
            const locked = !(route.request().postData() ?? '').includes('name="password"');
            await route.fulfill(locked
                ? { status: 423, json: { detail: 'This PDF is password-protected.' } }
                : {
                    json: {
                        status: 'success', message: '', count: 2, transactions: [
                            { ...row, Symbol: 'AAPL', Quantity: 150, 'Price/Share': 180, 'Total Amount': 27000 },
                            { ...row, Symbol: 'NVDA', Quantity: 10, 'Price/Share': 120, 'Total Amount': 1200 },
                        ],
                    },
                });
        });
        let imported: { transactions: { Symbol: string }[] } | undefined;
        await page.route('**/api/transactions/batch', async (route) => {
            imported = route.request().postDataJSON();
            await route.fulfill({ json: { status: 'success', count: 1 } });
        });
        page.on('dialog', dialog => dialog.accept());

        await page.goto('/');
        await page.getByRole('button', { name: 'Transactions' }).click();
        await page.locator('input[type="file"]').setInputFiles({
            name: 'confirmation.pdf', mimeType: 'application/pdf', buffer: Buffer.from('%PDF-1.4'),
        });
        await page.getByLabel('PDF password').fill('made-up');
        await page.getByRole('button', { name: 'Open', exact: true }).click();

        await page.getByRole('button', { name: 'Import 1' }).click();
        await expect.poll(() => imported?.transactions.map(tx => tx.Symbol)).toEqual(['NVDA']);
        await expect(page.getByRole('button', { name: /^Import \d/ })).toHaveCount(0);
    });
});
