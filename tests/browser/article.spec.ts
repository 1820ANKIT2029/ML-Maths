import { test, expect } from "@playwright/test";
test("exported MDX fixture", async ({ page }) => {
  await page.goto("./library/types-of-learning/");
  await expect(page.locator(".katex-mathml").first()).toBeAttached();
  await expect(page.locator(".article pre.shiki")).toBeVisible();
  await expect(page.locator("#ref-test")).toHaveText("Browser test");
  await page.locator("[data-chart]").scrollIntoViewIfNeeded();
  await page.getByLabel("Series", { exact: true }).selectOption("1");
  await expect(page.locator("[data-chart] circle")).toHaveCount(1);
  await page.locator("[data-chart]").getByRole("button", { name: "Reset" }).click();
  await expect(page.locator("[data-chart] circle")).toHaveCount(2);
  const lab = page.locator('[data-lab="quadraticDescent"]');
  await lab.scrollIntoViewIfNeeded();
  const rate = lab.getByRole("slider");
  await expect(lab).toContainText("6 updates 0.1696");
  await rate.press("End");
  await expect(rate).toHaveValue("0.95");
  await lab.locator("summary").click();
  await expect(lab.locator("tbody tr")).toHaveCount(7);
  await expect(lab.locator("tbody tr").nth(1)).toContainText("-3.1500");
  await lab.getByRole("button", { name: "Reset" }).click();
  await expect(rate).toHaveValue("0.15");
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
