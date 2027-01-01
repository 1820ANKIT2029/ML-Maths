import { expect, test } from "@playwright/test";

test("MLOps figures, equations and source links on mobile", async ({ page }) => {
  test.skip(process.env.ML_FIXTURE === "1", "requires production articles");
  await page.setViewportSize({ width: 375, height: 812 });
  await page.emulateMedia({ reducedMotion: "reduce" });

  for (const [path, source] of [
    ["mlops-foundations/ml-development-lifecycle", "MLOps Foundations Overview"],
    ["model-training-infrastructure/distributed-training", "Model Training Infrastructure"],
    ["model-monitoring-and-observability", "MLOps Monitoring"],
  ]) {
    await page.goto("./library/mlops-engineering/" + path + "/");
    const figure = page.locator(".diagram img").first();
    await figure.scrollIntoViewIfNeeded();
    await expect.poll(() =>
      figure.evaluate((img: HTMLImageElement) => img.naturalWidth),
    ).toBeGreaterThan(0);
    await expect(page.getByText("Open full-size diagram").first()).toHaveAttribute(
      "href", (await figure.getAttribute("src"))!,
    );
    await expect(page.locator(".katex-display").first()).toBeVisible();
    await expect(page.locator('li[id^="ref-"]').getByRole("link", { name: source, exact: true }))
      .toHaveAttribute("href", /^https:\/\/chatgpt\.com\/share\//);
    for (const theme of ["light", "dark"]) {
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await expect(figure).toBeVisible();
      await expect(page.locator("body")).toHaveJSProperty("scrollWidth", 375);
      await page.getByLabel("Toggle theme").click();
    }
  }
});
