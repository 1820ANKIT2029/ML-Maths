import { test, expect } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
for (const [width, height] of [
  [1440, 960],
  [820, 1080],
  [390, 844],
]) {
  test("overview " + width, async ({ page }) => {
    await page.setViewportSize({ width, height });
    await page.goto("./");
    await expect(page.locator(".tiles a")).toHaveCount(17);
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: "generated/home-" + width + ".png" });
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
    await page.getByRole("button", { name: "List view" }).click();
    await expect(page.locator(".rows")).toBeVisible();
    if (width < 981) {
      await page.getByRole("button", { name: "Open menu" }).click();
      await page
        .getByRole("button", { name: "Expand Types of learning", exact: true })
        .click();
      await page
        .getByRole("link", { name: "Supervised Learning", exact: true })
        .click();
      await expect(page.locator("h1")).toHaveText("Supervised Learning");
      if (process.env.ML_FIXTURE !== "1")
        await expect(
          page.locator("#eq-regularized-empirical-risk-minimization"),
        ).toBeVisible();
    } else {
      const results = await new AxeBuilder({ page })
        .withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"])
        .analyze();
      expect(results.violations.map((v) => [v.id, v.nodes[0].target])).toEqual(
        [],
      );
    }
  });
}
test("search, pagefind, keyboard, bookmarks and persistence", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("./");
  await page.getByLabel("Toggle theme").click();
  await page.keyboard.press("Control+k");
  await page.getByLabel("Search terms").fill("Linear Regression");
  await page
    .getByLabel("Category", { exact: true })
    .selectOption("supervised-learning-algorithms");
  await expect(page.locator(".result").first()).toContainText(
    "Linear Regression",
  );
  await expect(page.locator(".result small").first()).toContainText(
    "Linear Regression",
  );
  await expect(page.getByText(/Full-text index unavailable/)).toHaveCount(0);
  await page.getByLabel("Search terms").focus();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  await expect(page.locator("h1")).toHaveText("Linear Regression");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expect(
    page.getByLabel("Collapse Linear models", { exact: true }),
  ).toBeVisible();
  const audit = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"])
    .analyze();
  expect(audit.violations.map((v) => [v.id, v.nodes[0].target])).toEqual([]);
  await page.getByLabel("Bookmark topic").click();
  await page.getByRole("link", { name: "Bookmarks", exact: true }).click();
  await expect(page.locator(".list-row")).toContainText("Linear Regression");
  expect(errors).toEqual([]);
});
test("long topic labels and history on a narrow phone", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 780 });
  await page.goto("./library/ml-pipeline-concepts/");
  await page.locator(".list-row").nth(2).click();
  await expect(page.locator("h1")).toContainText("Data validation");
  // The article title is static. Reading history is saved during hydration.
  await page.waitForFunction(() => {
    const key = "ml:" + location.pathname.split("/library/")[0] + ":reading";
    const topic = location.pathname
      .split("/library/")[1]
      .split("/")
      .filter(Boolean)
      .join(".");
    return JSON.parse(localStorage.getItem(key) || "{}").history?.[0] === topic;
  });
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(360);
  await page.goto("./history/");
  await expect(page.locator(".list-row").first()).toContainText(
    "Data validation",
  );
  const backup = await page.getByText("Export JSON").getAttribute("href");
  expect(
    JSON.parse(decodeURIComponent(backup!.split(",")[1])).history,
  ).toHaveLength(2);
});
test("direct exported Pagefind search returns filtered matches", async ({
  page,
}) => {
  await page.goto("./");
  const urls = await page.evaluate(async () => {
    const path = new URL("pagefind/pagefind.js", location.href).href;
    const pf = await import(path);
    const { results } = await pf.search("regression", {
      filters: { category: "supervised-learning-algorithms" },
    });
    return Promise.all(
      results.map(
        async (r: { data: () => Promise<{ url: string }> }) =>
          (await r.data()).url,
      ),
    );
  });
  expect(urls.length).toBeGreaterThan(2);
  expect(
    urls.every((u) => u.includes("/supervised-learning-algorithms/")),
  ).toBeTruthy();
});
