import { test, expect } from "vitest";
import { readFileSync } from "node:fs";
import { compile, validateLinks } from "../../lib/compile";
import { parseOutline } from "../../lib/outline";
const outline = readFileSync("ML overview.txt", "utf8");
const items = parseOutline(outline);
const registry = new Map(items.map((i) => [i.id, i]));
const fixture = (body: string, extra = "") =>
  "---\nid: types-of-learning\ntitle: Types of learning\ndescription: Test fixture\nstatus: draft\n" +
  extra +
  "\n---\n" +
  body;
test("retains every category, number, title and nested topic", () => {
  expect(items.filter((i) => !i.parent)).toHaveLength(17);
  expect(
    items.filter((i) => i.parent).map((i) => i.number + ". " + i.title),
  ).toEqual(
    outline
      .split(/\r?\n/)
      .filter((s) => /^\s*\d+\./.test(s))
      .map((s) => s.trim()),
  );
  expect(items.find((i) => i.title === "Isolation Forest")?.parent).toContain(
    "anomaly-outlier-detection",
  );
  expect(
    items.find((i) => i.title === "Fast R-CNN")?.id.split("."),
  ).toHaveLength(5);
  expect(() => parseOutline(outline + "\nTypes of learning")).toThrow(
    /duplicate/,
  );
  expect(() => parseOutline(outline + "\n    2. Bad")).toThrow(/nesting/);
});
test("renders MDX, KaTeX, numbered equations, notes, tables, references and Shiki", async () => {
  const article = await compile(
    fixture(
      String.raw`## A heading

<Proof>

$\R$ and $\E[X]$

</Proof>

$$
\begin{aligned} x &= 1 \\ y &= 2 \end{aligned}
$$

<Equation id="test" name="Test" tex="x^2" />

<EqRef id="test" />

| a | b |
|---|---|
| 1 | 2 |
` +
        "\n\n" +
        "~~~python\nprint(1)\n~~~\n",
    ),
    registry,
  );
  expect(article.headings[0].id).toBe("a-heading");
  expect(article.formulas).toHaveLength(1);
  expect(article.html).toContain("katex-mathml");
  expect(article.html).toContain("shiki");
  expect(article.html).toContain("scroll-table");
  expect(article.html).toContain("Copy LaTeX");
  validateLinks({ [article.meta.id]: article }, items);
}, 15000);
test("invalid metadata, math and dangling references fail", async () => {
  await expect(
    compile(fixture("Text", "prerequisites: [unknown]"), registry),
  ).rejects.toThrow();
  await expect(compile(fixture(""), registry)).rejects.toThrow();
  await expect(compile(fixture("$\\nonexistent$"), registry)).rejects.toThrow();
  await expect(
    compile(
      fixture('<Equation id="a" tex="x" />\n\n<Equation id="a" tex="y" />'),
      registry,
    ),
  ).rejects.toThrow();
  const bad = await compile(fixture('<EqRef id="absent"/>'), registry);
  expect(() => validateLinks({ [bad.meta.id]: bad }, items)).toThrow(/Broken/);
});
test("rejects active markup and duplicate aliases while preserving code examples", async () => {
  await expect(
    compile(fixture("<script>alert(1)</script>"), registry),
  ).rejects.toThrow();
  await expect(
    compile(fixture("Text", "aliases: [PCA, PCA]"), registry),
  ).rejects.toThrow();
  await expect(
    compile(fixture("export const value = 42"), registry),
  ).rejects.toThrow();
  const example = await compile(
    fixture("~~~js\nexport const value = 42\n~~~"),
    registry,
  );
  expect(example.html).toContain("shiki");
});
await expect(
  compile(fixture("<Equation tex={process.cwd()} />"), registry),
).rejects.toThrow(/Unsupported MDX expression/);
