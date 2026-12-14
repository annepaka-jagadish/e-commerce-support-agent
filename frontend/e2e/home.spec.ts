import { expect, test } from '@playwright/test';

test('home page renders the brand heading', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1, name: 'Support' })).toBeVisible();
});