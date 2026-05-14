import { test, expect } from '@playwright/test';

test('LLM Playground Test', async ({ page }) => {

  await page.goto('http://localhost:8501');

  await page.waitForLoadState('networkidle');

  // verify textarea exists
  const promptBox = page.locator('textarea');

  await expect(promptBox)
    .toBeVisible({ timeout: 30000 });

  // enter prompt
  await promptBox.fill(
    'What is Artificial Intelligence?'
  );

  // click playground
  await page.getByRole('button', {
    name: 'Run Playground'
  }).click();

  console.log('⏳ Waiting for LLM response...');

  // wait longer for ollama response
  await page.waitForTimeout(15000);

  // verify response section exists
  await expect(
    page.getByText('Response')
  ).toBeVisible({
    timeout: 30000
  });

  // validate AI content appears
  await expect(
    page.locator('body')
  ).toContainText('Artificial Intelligence');

  console.log('✅ Playground test passed');
});


test('Batch Evaluation Test', async ({ page }) => {

  await page.goto('http://localhost:8501');

  await page.waitForLoadState('networkidle');

  // click batch evaluation
  await page.getByRole('button', {
    name: 'Run Evaluation for All Prompts'
  }).click();

  console.log('⏳ Waiting for evaluation...');

  // wait for download button
  await expect(
    page.getByText('Download Report')
  ).toBeVisible({
    timeout: 120000
  });

  console.log('✅ Batch evaluation passed');
});