import { expect, test } from "@playwright/test";

test("LLM architecture diagrams and equations on mobile", async ({ page }) => {
  test.skip(process.env.ML_FIXTURE === "1", "isolated renderer fixture");
  await page.setViewportSize({ width: 375, height: 812 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("./library/llm-engineering/llm-architecture-fundamentals/");
  const diagram = page.locator(".diagram img").first();
  await diagram.scrollIntoViewIfNeeded();
  await expect.poll(() => diagram.evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0);
  await expect(page.getByText("Open full-size diagram").first()).toHaveAttribute(
    "href",
    await diagram.getAttribute("src") as string,
  );
  await expect(page.locator(".katex-display").first()).toBeVisible();
  await page.getByLabel("Toggle theme").click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expect(diagram).toBeVisible();
  await expect(page.locator("body")).toHaveJSProperty("scrollWidth", 375);
});
