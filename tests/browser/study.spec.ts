import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";

test("laboratory runs and resets an example and links to its article", async ({
  page,
}) => {
  await page.goto("./");
  await page.locator(".study-nav").getByText("Laboratory").click();
  const search = page.locator(".study input[type=search]");
  await search.fill("no-such-control");
  await expect(page.getByText(/No examples match/)).toBeVisible();
  await search.fill("Learning rate");
  const rate = page.getByRole("slider").first();
  await expect(rate).toHaveValue("0.15");
  await rate.press("ArrowRight");
  await expect(rate).toHaveValue("0.16");
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await expect(rate).toHaveValue("0.15");
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await page.getByText("Open this example in the library").click();
  await expect(page.locator("figure:target .lab-result")).toBeVisible();
});

test("research sources and private notebook", async ({ page }) => {
  await page.goto("./research/");
  if (process.env.ML_FIXTURE !== "1") {
    await page.getByText(/^Papers and references/).click();
    await page.locator(".study-list a").first().click();
    await expect(page.locator(":target")).toBeVisible();
    await page.goBack();
  }
  await page.getByLabel("Toggle theme").click();
  await page.setViewportSize({ width: 390, height: 844 });
  const note = page.getByLabel("Hypothesis", { exact: true });
  await note.fill("Check the baseline");
  await page.reload();
  await expect(note).toHaveValue("Check the baseline");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  const download = page.waitForEvent("download");
  await page.getByText("Download Markdown").click();
  expect(readFileSync(await (await download).path(), "utf8")).toContain(
    "## Hypothesis\n\nCheck the baseline",
  );
});
