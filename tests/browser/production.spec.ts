import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import AxeBuilder from "@axe-core/playwright";

const linear =
  "./library/supervised-learning-algorithms/linear-models/linear-regression/";
const fixture = process.env.ML_FIXTURE === "1";

test("keyboard menu, search focus restoration and 404 recovery", async ({
  page,
}) => {
  await page.goto("./");
  const more = page.getByRole("button", { name: "More", exact: true });
  await more.press("ArrowDown");
  await expect(page.getByRole("menu")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(more).toBeFocused();
  const search = page.getByLabel("Search library", { exact: true });
  await search.click();
  await expect(page.getByLabel("Search terms")).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(search).toBeFocused();
  const response = await page.goto("./library/missing-topic-for-test/");
  expect(response?.status()).toBe(404);
  await expect(page.locator("h1")).toHaveText("Page not found");
  await page.getByRole("link", { name: "Browse categories" }).click();
  await expect(page.locator("h1")).toHaveText("Category index");
});

test("catalog failure can be retried and immediate Enter uses the new query", async ({
  page,
}) => {
  await page.route("**/topics.json", (r) => r.abort(), { times: 1 });
  await page.goto("./search/");
  await page.getByRole("button", { name: "Retry" }).click();
  const input = page.getByLabel("Search terms");
  await input.fill("Linear regressino");
  await expect(page.locator(".result").first()).toContainText(
    "Similar spelling",
  );
  await input.fill("Ridge Regression");
  await input.press("Enter");
  await expect(page.locator("h1")).toHaveText("Ridge Regression (L2)");
});

test.describe("full curriculum", () => {
  test.skip(fixture, "Requires the authored curriculum");
  test("implementation tabs, anchors, copy, walkthrough and sequential links", async ({
    page,
    context,
  }) => {
    await context.grantPermissions(["clipboard-read", "clipboard-write"]);
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto(linear);
    const numpy = page.getByRole("tab", { name: "NumPy" });
    await expect(numpy).toHaveAttribute("aria-selected", "true");
    await numpy.press("ArrowRight");
    const sklearn = page.getByRole("tab", { name: "scikit-learn" });
    await expect(sklearn).toBeFocused();
    await page.getByRole("button", { name: "Copy code" }).click();
    const source = readFileSync(
      "content/supervised-learning-algorithms/linear-models/linear-regression.mdx",
      "utf8",
    ).replaceAll("\r\n", "\n");
    const snippet = source
      .split("### scikit-learn")[1]
      .split("```")[1]
      .split("\n")
      .slice(1)
      .join("\n")
      .trimEnd();
    await expect
      .poll(async () =>
        (await page.evaluate(() => navigator.clipboard.readText())).replaceAll(
          "\r\n",
          "\n",
        ),
      )
      .toBe(snippet);
    await expect(page.locator(".scroll-table").last()).toBeVisible();
    await page
      .locator(".article summary")
      .filter({ hasText: "From the equation" })
      .click();
    await expect(
      page.locator(".article details[open] .equation"),
    ).toBeVisible();
    await page.goto(linear + "#scikit-learn");
    await page.reload();
    await expect(sklearn).toHaveAttribute("aria-selected", "true");
    await page.locator(".pager a").last().click();
    await expect(page.locator("h1")).toHaveText("Ridge Regression (L2)");
    await page.locator(".pager a").first().click();
    await expect(page.locator("h1")).toHaveText("Linear Regression");
    await page.locator("article > .back-top").click();
    await expect(page.locator("h1")).toBeInViewport();
    await page.goto("./history/");
    await expect(page.locator(".list-row").first()).toContainText(
      "100% viewed",
    );
  });
  test("both implementations remain readable without JavaScript", async ({
    browser,
    baseURL,
  }) => {
    const page = await browser.newPage({ javaScriptEnabled: false, baseURL });
    await page.goto(linear);
    await expect(page.locator(".code-block pre:visible")).toHaveCount(2);
    await page.close();
  });
  test("hidden navigation does not download a mobile branch, revision keeps source links", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 375, height: 812 });
    const assets: string[] = [];
    page.on("request", (r) => assets.push(r.url()));
    await page.goto("./library/types-of-learning/supervised-learning/");
    await page.getByRole("button", { name: /On this page/ }).click();
    const filter = page.getByRole("button", { name: /Revision sections/ });
    await filter.click();
    await expect(
      page.getByRole("button", { name: /Show all sections/ }),
    ).toHaveAttribute("aria-pressed", "true");
    expect(
      assets.some((url) => /\/tree\/|topics\.json|\/pagefind\//.test(url)),
    ).toBe(false);
    await page.locator(".toc a").first().click();
    await expect(page.locator(":target")).toBeInViewport();
    await page.getByRole("button", { name: "Open menu" }).click();
    await expect(page.locator(".drawer [aria-current=page]")).toHaveText(
      "Supervised Learning",
    );
  });
  for (const colorScheme of ["light", "dark"] as const) {
    test(
      "responsive reading and accessibility in " + colorScheme,
      async ({ page }) => {
        test.setTimeout(120000);
        await page.emulateMedia({ colorScheme, reducedMotion: "reduce" });
        for (const path of [
          "./",
          "./roadmap/",
          linear,
          "./formulas/",
          "./laboratory/",
          "./research/",
          "./search/",
        ]) {
          await page.goto(path);
          await expect(page.locator("html")).toHaveAttribute(
            "data-theme",
            colorScheme,
          );
          await page.evaluate(() => document.fonts.ready);
          for (const width of [320, 375, 425, 768, 1024, 1440, 1920]) {
            await page.setViewportSize({ width, height: 900 });
            const overflow = await page.evaluate(
              () => document.documentElement.scrollWidth - innerWidth,
            );
            expect.soft(overflow, path + " at " + width).toBeLessThanOrEqual(0);
            if (path === linear) {
              await expect(page.locator(".code-copy:visible")).toHaveCSS(
                "white-space",
                "nowrap",
              );
              expect
                .soft(
                  await page
                    .locator(".equation > div, .scroll-table, .code-block pre")
                    .evaluateAll((els) =>
                      els.every(
                        (el) =>
                          !el.clientWidth ||
                          (el.getBoundingClientRect().right <= innerWidth &&
                            getComputedStyle(el).overflowX === "auto"),
                      ),
                    ),
                  path + " scroll regions at " + width,
                )
                .toBe(true);
            }
          }
          const audit = await new AxeBuilder({ page })
            .withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"])
            .analyze();
          expect
            .soft(
              audit.violations.map((v) => [
                v.id,
                v.nodes[0].target,
                v.nodes[0].failureSummary,
              ]),
              path,
            )
            .toEqual([]);
        }
      },
    );
  }
});
