import { test, expect } from "@playwright/test";

test("roadmap paths, reading links and local progress", async ({ page }) => {
  await page.goto("./");
  await page.locator(".roadmap-link").click();
  await expect(page.locator(".roadmap details[id]")).toHaveCount(17);
  await expect(page.locator(".roadmap .katex-display")).toHaveCount(10);
  const paths = page.locator(".path-list");
  await paths.locator("summary").focus();
  await page.keyboard.press("Enter");
  await expect(paths.locator("h3")).toHaveCount(10);
  await paths.getByRole("link", { name: "Supervised ML" }).first().click();
  const status = page.getByLabel("Level 4 status");
  await expect(status).toBeVisible();
  await status.selectOption("In progress");
  await page.reload();
  await expect(status).toBeVisible();
  await expect(status).toHaveValue("In progress");
  await expect(page.locator(".road-progress a")).toContainText(
    "Continue · Level 4",
  );
  await status.selectOption("Completed");
  await expect(page.locator(".road-progress progress")).toHaveJSProperty(
    "value",
    1,
  );
  await status.selectOption("Needs revision");
  await expect(page.locator(".road-progress a")).toContainText(
    "Revise · Level 4",
  );
  await page.getByLabel("Toggle theme").click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await page.locator("#level-4 nav a").click();
  await expect(page).toHaveURL(/\/library\/supervised-learning-algorithms\/$/);
});
