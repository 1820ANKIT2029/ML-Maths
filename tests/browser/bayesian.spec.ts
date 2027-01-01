import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";

test("Bayesian examples respond to keyboard input and reset on mobile", async ({
  page,
}) => {
  test.skip(process.env.ML_FIXTURE === "1", "requires production articles");
  const articles: Record<string, unknown> = JSON.parse(
    readFileSync("generated/articles.json", "utf8"),
  );
  await page.setViewportSize({ width: 375, height: 812 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  const kinds = new Set<string>();
  for (const id of Object.keys(articles)) {
    if (
      !id.startsWith("probabilistic-bayesian-ml") ||
      !readFileSync("generated/bodies/" + id + ".html", "utf8").includes(
        "data-lab=",
      )
    )
      continue;
    await page.goto("./library/" + id.replaceAll(".", "/") + "/");
    const lab = page.locator("[data-lab]").first();
    await lab.scrollIntoViewIfNeeded();
    const kind = (await lab.getAttribute("data-lab"))!;
    kinds.add(kind);
    const result = lab.locator(".lab-result");
    await expect(result).toBeVisible();
    if (kind === "betaUpdate") await expect(result).toContainText("0.6429");
    if (kind === "bayesHMM") await expect(result).toContainText("0.022399");
    if (kind === "bayesABC") await expect(result).toContainText("Accepted 16");
    const initial = await result.innerHTML();
    const control = lab.locator("input,select").first();
    await control.press("End");
    await expect.poll(() => result.innerHTML()).not.toBe(initial);
    await expect(result).not.toContainText("NaN");
    await page.getByLabel("Toggle theme").click();
    await expect(page.locator("body")).toHaveJSProperty("scrollWidth", 375);
    await lab.getByRole("button", { name: "Reset" }).click();
    await expect.poll(() => result.innerHTML()).toBe(initial);
  }
  expect(kinds.size).toBe(10);
});
