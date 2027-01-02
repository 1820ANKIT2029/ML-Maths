import { test, expect } from "vitest";
import { readFileSync } from "node:fs";
import { compile, validateLinks } from "../../lib/compile";
import { parseOutline } from "../../lib/outline";
import { validatePrerequisites } from "../../lib/connections";
import { metaSchema } from "../../lib/schema";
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
test("MDX cannot run arbitrary calls or supply active attributes", async () => {
  await expect(
    compile(fixture("<Equation tex={process.cwd()} />"), registry),
  ).rejects.toThrow(/Unsupported MDX expression/);
  await expect(
    compile(
      fixture('<div dangerouslySetInnerHTML={{__html:"hello"}} />'),
      registry,
    ),
  ).rejects.toThrow(/active attribute/);
});
test("normalizes skipped heading levels and reports the original anchors", async () => {
  const article = await compile(
    fixture("#### Formula\n\n### Symbols"),
    registry,
  );
  expect(article.headings.map((h) => h.depth)).toEqual([2, 3]);
  expect(article.repairedHeadings).toEqual(["h4 → h2 #formula"]);
  await expect(compile(fixture("## Section links"), registry)).rejects.toThrow(
    /Reserved/,
  );
});
test("prerequisite cycles include both relationship syntaxes", () => {
  const meta = (id: string, extra: object) => ({
    meta: metaSchema.parse({
      id,
      title: id,
      description: id,
      status: "draft",
      ...extra,
    }),
  });
  const records = {
    a: meta("a", { prerequisites: ["b"] }),
    b: meta("b", { relationships: [{ type: "prerequisite", id: "a" }] }),
  };
  expect(() => validatePrerequisites(records)).toThrow(/a → b → a/);
  expect(() =>
    validatePrerequisites({ ...records, b: meta("b", { related: ["a"] }) }),
  ).not.toThrow();
});
