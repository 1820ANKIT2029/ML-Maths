import { chromium } from "@playwright/test";
import { readFileSync, existsSync } from "node:fs";
import { resolve, extname, sep } from "node:path";

const base = process.env.NEXT_PUBLIC_BASE_PATH || "";
const root = resolve("out");
const site = "http://127.0.0.1:4173" + base + "/";
const types = {
  ".html": "text/html;charset=utf-8",
  ".js": "text/javascript",
  ".css": "text/css",
  ".woff2": "font/woff2",
  ".json": "application/json",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
};
const browser = await chromium.launch({
  channel: process.env.PW_CHANNEL || "chrome",
});
try {
  const results = [];
  for (const path of [
    "",
    "library/types-of-learning/supervised-learning/",
    "search/",
    "formulas/",
  ]) {
    const page = await browser.newPage({
      viewport: { width: 1440, height: 960 },
    });
    await page.addInitScript(() => {
      const metrics = (window.metrics = { shiftSum: 0, lcp: null });
      new PerformanceObserver((list) => {
        for (const entry of list.getEntries())
          if (!entry.hadRecentInput) metrics.shiftSum += entry.value;
      }).observe({ type: "layout-shift", buffered: true });
      new PerformanceObserver((list) => {
        metrics.lcp = list.getEntries().at(-1).startTime;
      }).observe({ type: "largest-contentful-paint", buffered: true });
    });
    await page.route("**/*", (route) => {
      const url = new URL(route.request().url());
      if (!url.href.startsWith(site)) return route.abort();
      const file = resolve(
        root,
        decodeURIComponent(url.pathname.slice(base.length + 1)) +
          (url.pathname.endsWith("/") ? "index.html" : ""),
      );
      if (!file.startsWith(root + sep) || !existsSync(file))
        return route.fulfill({ status: 404 });
      return route.fulfill({
        body: readFileSync(file),
        contentType: types[extname(file)] || "application/octet-stream",
      });
    });
    await page.goto(site + path, { waitUntil: "networkidle" });
    const data = await page.evaluate(() => {
      const bytes = (ext) =>
        performance
          .getEntriesByType("resource")
          .filter((entry) => new URL(entry.name).pathname.endsWith(ext))
          .reduce((sum, entry) => sum + entry.encodedBodySize, 0);
      return {
        ...window.metrics,
        js: bytes(".js"),
        css: bytes(".css"),
        load: performance.getEntriesByType("navigation")[0].loadEventEnd,
      };
    });
    results.push({ page: path || "home", ...data });
    await page.close();
  }
  console.log(
    "Chrome",
    browser.version(),
    "local uncompressed responses, no throttling",
  );
  console.table(results);
} finally {
  await browser.close();
}
