import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";
import { type Article } from "../../lib/compile";
const records: Record<string, Article> = JSON.parse(
  readFileSync("generated/articles.json", "utf8"),
);
test.describe("supplied revision notes", () => {
  test.skip(process.env.ML_FIXTURE === "1", "isolated renderer fixture");
  test("reading and formula navigation on mobile", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("./library/types-of-learning/supervised-learning/");
    await expect(page.locator(".article .katex-mathml")).not.toHaveCount(0);
    await page.screenshot({ path: "generated/supervised-mobile.png" });
    await page.goto("./formulas/");
    await page
      .getByLabel("Find formula")
      .fill("Regularized empirical risk minimization");
    await page
      .locator(".tool a[href$='#eq-regularized-empirical-risk-minimization']")
      .click();
    await expect(
      page.locator("#eq-regularized-empirical-risk-minimization"),
    ).toBeInViewport();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(390);
  });
  test("all supplied labs render, update and reset", async ({ page }) => {
    test.setTimeout(100000);
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.emulateMedia({ reducedMotion: "reduce" });
    let count = 0;
    for (const [id, a] of Object.entries(records)) {
      if (!a.html.includes("data-lab=")) continue;
      await page.goto("./library/" + id.replaceAll(".", "/") + "/");
      for (const el of await page.locator("[data-lab]").all()) {
        await el.scrollIntoViewIfNeeded();
        const slider = el.getByRole("slider").first();
        await expect(slider).toBeVisible();
        const first = await slider.inputValue();
        await slider.press("ArrowRight");
        await expect(slider).not.toHaveValue(first);
        await el.getByRole("button", { name: "Reset" }).click();
        await expect(slider).toHaveValue(first);
        await expect(el.locator(".lab-result")).not.toBeEmpty();
        expect(await el.innerHTML()).not.toMatch(/NaN|Infinity|undefined/);
        count++;
      }
    }
    expect(count).toBeGreaterThanOrEqual(35);
    expect(errors).toEqual([]);
  });
  test("topic figures, section links and revision tasks", async ({ page }) => {
    await page.goto("./library/types-of-learning/");
    await expect(page.locator(".article .diagram img").first()).toBeVisible();
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: "generated/learning.png" });
    await page.goto("./library/supervised-learning-algorithms/linear-models/");
    const task = page.locator("[data-task]").first();
    await task.check();
    await page.reload();
    await expect(task).toBeChecked();
    await page.goto("./search/?q=homoscedastic");
    await expect(
      page.locator(".result[href*='linear-regression']").first(),
    ).toBeVisible();
  });
});
