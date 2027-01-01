import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { controls } from "../../lib/examples";
import { TopicLab } from "../../components/TopicLab";

function render(kind: string, values: number[]) {
  return renderToStaticMarkup(createElement(TopicLab, { kind, values }));
}

test("topic calculators handle every combination of control endpoints", () => {
  for (const [kind, fields] of Object.entries(controls)) {
    if (!kind.startsWith("demo")) continue;
    for (let mask = 0; mask < 2 ** fields.length; mask++) {
      const values = fields.map((f, i) => ((mask >> i) & 1) ? f[3] : f[2]);
      const html = render(kind, values);
      expect(html, kind).not.toMatch(/NaN|Infinity|undefined/);
      expect(html.length, kind).toBeGreaterThan(0);
    }
  }
});

test("topic examples reproduce worked results", () => {
  expect(render("demoGap", [1035])).toContain("3.5%");
  expect(render("demoSat", [2])).toContain("Unsatisfied");
  expect(render("demoSat", [6])).toContain("Satisfied");
  expect(render("demoMissing", [50, 2])).toContain("Dropped 75%");
  expect(render("demoEntropy", [0.25])).toContain("2 bits");
  expect(render("demoCoverage", [2, 1000, 500])).toContain("750 of 1000");
  expect(render("demoPixel", [0.5, 0.5])).toContain("135");
  expect(render("demoCramer", [10, 20, 20, 40])).toContain("V 0");
});
