import { test, expect } from "@playwright/test";
test("exported MDX fixture", async ({ page }) => {
  await page.goto("./library/types-of-learning/");
  await expect(page.locator(".katex-mathml").first()).toBeAttached();
  await expect(page.locator(".article pre.shiki")).toBeVisible();
  await expect(page.locator("#ref-test")).toHaveText("Browser test");
  await page.locator("[data-chart]").scrollIntoViewIfNeeded();
  await page.getByLabel("Series", { exact: true }).selectOption("1");
  await expect(page.locator("[data-chart] circle")).toHaveCount(1);
  await page.getByRole("button", { name: "Reset" }).click();
  await expect(page.locator("[data-chart] circle")).toHaveCount(2);
  await page.goto("./formulas/");
  await expect(page.getByText("Fixture formula")).toBeVisible();
  await page.locator(".tool a[href$='#eq-probe']").click();
  await expect(page.locator("#eq-probe")).toBeInViewport();
  await page.goto("./search/?q=sectionprobe");
  await page
    .locator(".result[href$='#renderer-checks']")
    .first()
    .click({ timeout: 7000 });
  await expect(page.locator("#renderer-checks")).toBeInViewport();
  await page.goto("./compare/");
  await expect(page.getByText("Fixture value")).toBeVisible();
  await page.goto("./graph/");
  await page.getByText("Refocus").click();
  await expect(page.getByLabel("Focus topic")).toHaveValue(
    "types-of-learning.supervised-learning",
  );
});
