import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";
import { type Article } from "../../lib/compile";
const records: Record<string, Article> = JSON.parse(
  readFileSync("generated/articles.json", "utf8"),
);
test.describe("supplied revision notes", () => {
  test.skip(process.env.ML_FIXTURE === "1", "isolated renderer fixture");
  test("supervised diagrams and revision progress on mobile", async ({
    page,
  }) => {
    const prefix = "./library/supervised-learning-algorithms/";
    await page.setViewportSize({ width: 375, height: 812 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto(prefix + "linear-models/");
    const task = page.locator("[data-task]").first();
    await task.check();
    await expect(page.locator(".revision-progress output")).toHaveText("1/10");
    await page.reload();
    await expect(page.getByRole("progressbar")).toHaveJSProperty("value", 1);
    await page.getByLabel("Toggle theme").click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    for (const [id, article] of Object.entries(records)) {
      if (
        !article.meta.references.some((r) =>
          r.url?.endsWith("6b335633-7fd0-83ec-8bd9-0b317c52ea5a"),
        )
      )
        continue;
      const html = readFileSync("generated/bodies/" + id + ".html", "utf8");
      if (
        !/class="(model-flow|model-samples|bootstrap-share|model-comparison)"/.test(
          html,
        )
      )
        continue;
      await page.goto("./library/" + id.replaceAll(".", "/") + "/");
      const diagram = page
        .locator(
          ".model-flow,.model-samples,.bootstrap-share,.model-comparison",
        )
        .first();
      await expect(diagram).toBeVisible();
      const bounds = await diagram.boundingBox();
      expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(375);
    }
  });
  test("revision figures decode from the exported site", async ({
    page,
  }) => {
    const sources = new Set<string>();
    for (const id of Object.keys(records)) {
      if (
        !/^((?:un)?supervised-learning-algorithms|deep-learning|reinforcement-learning|ml-pipeline-concepts|generative-ai-engineering|model-compression-efficiency-deployment)\./.test(
          id,
        )
      )
        continue;
      const html = readFileSync("generated/bodies/" + id + ".html", "utf8");
      for (const match of html.matchAll(/(?:src|href)="([^"]+\.svg)"/g))
        sources.add(match[1]);
    }
    expect([...sources].some((src) => src.includes("/figures/genai-"))).toBe(
      true,
    );
    expect([...sources].some((src) => src.includes("/figures/pipeline-"))).toBe(
      true,
    );
    expect([...sources].some((src) => src.includes("/figures/unsupervised-"))).toBe(true);
    expect([...sources].some((src) => src.includes("/figures/rl-s4-"))).toBe(true);
    expect([...sources].some((src) => src.includes("/figures/compression-"))).toBe(true);
    expect([...sources].some((src) => src.includes("/figures/dl-notes-"))).toBe(true);
    await page.goto("./library/ml-pipeline-concepts/");
    const failed = await page.evaluate(
      async (urls) => {
        const results = await Promise.all(
          urls.map(async (url) => {
            const image = new Image();
            image.src = url;
            try {
              await image.decode();
              return image.naturalWidth && image.naturalHeight ? null : url;
            } catch {
              return url;
            }
          }),
        );
        return results.filter(Boolean);
      },
      [...sources],
    );
    expect(failed).toEqual([]);
  });
  test("deep learning calculators respond to keyboard input on mobile", async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 812 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    const prefix = "./library/deep-learning/";
    await page.goto(prefix + "attention-transformers/transformer-building-blocks/");
    const cache = page.locator('[data-lab="dlCache"]');
    await cache.scrollIntoViewIfNeeded();
    await expect(cache.locator(".lab-result")).toContainText("0.5 GiB");
    await cache.getByRole("slider", { name: "Batch size" }).press("ArrowRight");
    await expect(cache.locator(".lab-result")).toContainText("1 GiB");
    await page.goto(prefix + "convolutional-networks-cnns/padding-stride/");
    await page.getByLabel("Toggle theme").click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    const conv = page.locator('[data-lab="dlConv"]');
    await conv.scrollIntoViewIfNeeded();
    await expect(conv.locator(".lab-result")).toContainText("32 × 32");
    await conv.getByRole("slider", { name: "Stride" }).press("ArrowRight");
    await expect(conv.locator(".lab-result")).toContainText("16 × 16");
    await expect(page.locator("body")).toHaveJSProperty("scrollWidth", 375);
  });
  test("RL examples recompute values and relabel goals on mobile", async ({ page }) => {
    const prefix = "./library/reinforcement-learning/";
    await page.setViewportSize({ width: 375, height: 812 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto(prefix + "model-free-value-based/q-learning/");
    const q = page.locator('[data-lab="rlQ"]');
    await q.scrollIntoViewIfNeeded();
    await expect(q.locator(".lab-result")).toContainText("5.04");
    await q.getByRole("slider", { name: "Discount γ" }).press("Home");
    await expect(q.locator(".lab-result")).toContainText("3.6");
    await page.goto(prefix + "advanced-rl-topics/goal-conditioned-rl/");
    await page.getByLabel("Toggle theme").click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    const goal = page.locator('[data-lab="rlGoal"]');
    await goal.scrollIntoViewIfNeeded();
    await expect(goal.locator(".lab-result")).toContainText("reward −1");
    const path = await goal.locator("polyline").getAttribute("points");
    await goal.getByRole("slider").press("End");
    await expect(goal.locator(".lab-result")).toContainText("reward 0");
    await expect(goal.locator("polyline")).toHaveAttribute("points", path!);
    await expect(page.locator("body")).toHaveJSProperty("scrollWidth", 375);
  });
  test("unsupervised plots fit at extreme slider settings on mobile", async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 812 });
    const prefix = "./library/unsupervised-learning-algorithms/";
    for (const [path, kind, key] of [
      ["clustering/density-based-clustering/dbscan/", "density", "End"],
      ["density-estimation/normalizing-flows/", "affineFlow", "Home"],
    ]) {
      await page.goto(prefix + path);
      const lab = page.locator('[data-lab="' + kind + '"]');
      await lab.scrollIntoViewIfNeeded();
      const sliders = lab.getByRole("slider");
      await sliders.first().press(key);
      if (kind === "density") {
        await sliders.last().press("End");
        await expect(lab.locator("circle title").first()).toHaveText(/^1 · \(/);
      }
      const svg = lab.locator(".lab-result svg");
      for (const theme of ["light", "dark"]) {
        if (theme === "dark") await page.getByLabel("Toggle theme").click();
        await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
        expect(await svg.evaluate((plot: SVGSVGElement) => {
          const { x, y, width, height } = plot.getBBox();
          const box = plot.viewBox.baseVal;
          return x >= box.x && y >= box.y &&
            x + width <= box.x + box.width && y + height <= box.y + box.height;
        })).toBe(true);
      }
      await page.getByLabel("Toggle theme").click();
    }
  });
  test("pipeline line charts, constraints and diagrams", async ({ page }) => {
    const prefix = "./library/ml-pipeline-concepts/model-selection/";
    await page.setViewportSize({ width: 390, height: 844 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto(prefix + "comparison-methods/roc-curve-overlay/");
    const chart = page.locator("[data-chart]");
    await chart.scrollIntoViewIfNeeded();
    await expect(chart.locator("polyline")).toHaveCount(3);
    const series = chart.getByRole("combobox");
    await series.selectOption("1");
    await chart.getByText("View data").click();
    await expect(chart.locator("tbody tr").nth(1)).toContainText("0.05");
    await chart.getByRole("button", { name: "Reset" }).click();
    await expect(series).toHaveValue("0");
    await page.getByLabel("Toggle theme").click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    await page.goto(
      prefix + "comparison-methods/fairness-aware-model-selection/",
    );
    const lab = page.locator('[data-lab="fairness"]');
    await lab.scrollIntoViewIfNeeded();
    await expect(lab).toContainText("Selected C");
    await lab.getByRole("slider").press("Home");
    await expect(lab).toContainText("No feasible candidate");
    await lab.getByRole("slider").press("End");
    await expect(lab).toContainText("Selected A");
    await page.goto(prefix);
    const image = page.locator(".diagram img").first();
    await image.scrollIntoViewIfNeeded();
    await expect
      .poll(() => image.evaluate((img: HTMLImageElement) => img.naturalWidth))
      .toBeGreaterThan(0);
    await expect(page.getByText("Open full-size diagram")).toHaveAttribute(
      "href",
      (await image.getAttribute("src")) as string,
    );
  });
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
    test.setTimeout(300000);
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.emulateMedia({ reducedMotion: "reduce" });
    let count = 0;
    const demos = new Set<string>();
    for (const id of Object.keys(records)) {
      if (
        !readFileSync("generated/bodies/" + id + ".html", "utf8").includes(
          "data-lab=",
        )
      )
        continue;
      await page.goto("./library/" + id.replaceAll(".", "/") + "/");
      for (const el of await page.locator("[data-lab]").all()) {
        const kind = await el.getAttribute("data-lab");
        const demo = kind?.startsWith("demo");
        if (demo && kind) {
          demos.add(kind);
          await page.setViewportSize({ width: 375, height: 812 });
        }
        await el.scrollIntoViewIfNeeded();
        const control = el.locator('input[type="range"],select').first();
        await expect(control).toBeVisible();
        const first = await control.inputValue();
        const result = el.locator(".lab-result");
        const original = await result.innerHTML();
        await control.press((await control.evaluate(el => el.tagName)) === "SELECT" ? "ArrowDown" : "ArrowRight");
        await expect(control).not.toHaveValue(first);
        if (demo) {
          await expect.poll(() => result.innerHTML()).not.toEqual(original);
          await page.getByLabel("Toggle theme").click();
          await expect(result).toBeVisible();
          const input = result.getByRole("textbox").first();
          if (await input.count()) await input.fill("");
        }
        await el.getByRole("button", { name: "Reset" }).click();
        await expect(control).toHaveValue(first);
        if (demo) {
          await expect.poll(() => result.innerHTML()).toEqual(original);
          await page.getByLabel("Toggle theme").click();
          await page.setViewportSize({ width: 1280, height: 720 });
        }
        await expect(el.locator(".lab-result")).not.toBeEmpty();
        expect(await el.innerHTML()).not.toMatch(/NaN|Infinity|undefined/);
        count++;
      }
    }
    expect(count).toBeGreaterThanOrEqual(35);
    expect(demos.size).toBeGreaterThanOrEqual(48);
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

test.describe("exported reference controls", () => {
  test.skip(process.env.ML_FIXTURE === "1", "requires production articles");
  test("compact contents and deferred formula batches", async ({ page }) => {
    await page.setViewportSize({ width: 360, height: 800 });
    await page.emulateMedia({ reducedMotion: "reduce", colorScheme: "dark" });
    await page.goto("./library/types-of-learning/supervised-learning/");
    const contents = page.getByRole("button", { name: /On this page/ });
    await contents.focus();
    await page.keyboard.press("Enter");
    const link = page.locator(".toc a").first();
    await expect(link).toBeVisible();
    const hash = await link.getAttribute("href");
    await link.click();
    await expect(contents).toHaveAttribute("aria-expanded", "false");
    await expect.poll(() => new URL(page.url()).hash).toBe(hash);
    await page.goto("./formulas/");
    await expect(page.locator(".tool section .equation")).toHaveCount(12);
    await page.getByRole("button", { name: "Show more formulas" }).click();
    await expect(page.locator(".tool section .equation")).toHaveCount(24);
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(360);
  });
  test("searches mathematical terms without Pagefind", async ({ page }) => {
    await page.route("**/pagefind/**", (r) => r.abort());
    await page.goto("./search/");
    for (const [term, topic] of [
      ["SVM", "Support Vector Machines"],
      ["PCA", "Principal Component Analysis"],
      ["MLE", "Factor Analysis"],
      ["L1", "Lasso"],
      ["L2", "Ridge"],
      ["KL divergence", "t-SNE"],
      ["Eigenvalues", "Principal Component Analysis"],
      ["Gradient descent", "Gradient Descent"],
    ]) {
      await page.getByLabel("Search terms").fill(term);
      await expect(page.locator(".result").first()).toContainText(topic);
    }
  });
});
