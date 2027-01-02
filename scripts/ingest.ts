import {
  readFileSync,
  writeFileSync,
  existsSync,
  readdirSync,
  mkdirSync,
  unlinkSync,
} from "node:fs";
import { compileRoadmap } from "../lib/roadmap";
import { createHash } from "node:crypto";
import type { IndexedFormula } from "../lib/schema";
import { join } from "node:path";
import { parseOutline } from "../lib/outline";
import { compile, validateLinks, type Article } from "../lib/compile";
import { base, origin, repo, type Item } from "../lib/site";

const read = (p: string) => readFileSync(p, "utf8");
const items = parseOutline(read("ML overview.txt"));
const index = new Map(items.map((i) => [i.id, i]));
const manifest = "content/navigation.json";
if (existsSync(manifest) && !process.argv.includes("--accept-migration")) {
  for (const old of JSON.parse(read(manifest)) as Item[])
    if (index.get(old.id)?.title !== old.title)
      throw Error(
        "Topic removed or renamed. Review migration before using --accept-migration: " +
          old.id,
      );
}
const articles: Record<string, Article> = {};
const directory = process.env.ML_FIXTURE === "1" ? "tests/fixtures" : "content";
// Only trusted, self-contained articles can reuse a local compilation.
const checksum = (value: string) =>
  createHash("sha256").update(value).digest("hex");
const version = checksum(
  JSON.stringify([
    base,
    origin,
    repo,
    process.version,
    items,
    readdirSync("public/figures")
      .sort()
      .map((name) => checksum(read("public/figures/" + name))),
    ...[
      "package-lock.json",
      "lib/compile.tsx",
      "lib/roadmap.tsx",
      "content/roadmap.md",
      "components/academic.tsx",
      "lib/schema.ts",
      "lib/site.ts",
      "lib/math.ts",
      "lib/examples.ts",
      "scripts/ingest.ts",
    ].map(read),
  ]),
);
const cache = "generated/cache/";
mkdirSync(cache, { recursive: true });
writeFileSync(
  "generated/roadmap.json",
  JSON.stringify(await compileRoadmap(read("content/roadmap.md"))),
);
let compiled = 0;
const files = readdirSync(directory, {
  recursive: true,
  encoding: "utf8",
})
  .filter((f) => f.endsWith(".mdx"))
  .sort();
for (const file of files) {
  try {
    const source = read(join(directory, file));
    const record = cache + checksum(version + source) + ".json";
    let article: Article;
    if (existsSync(record) && !process.argv.includes("--fresh")) {
      article = JSON.parse(read(record));
    } else {
      article = await compile(source, index);
      writeFileSync(record, JSON.stringify(article));
      compiled++;
    }
    if (articles[article.meta.id])
      throw Error("Duplicate topic " + article.meta.id);
    articles[article.meta.id] = article;
  } catch (e) {
    console.error(file);
    throw e;
  }
}
validateLinks(articles, items);
const byCategory = items
  .filter((x) => !x.parent)
  .map((group) => {
    const members = items.filter(
      (i) => i.id === group.id || i.id.startsWith(group.id + "."),
    );
    return {
      id: group.id,
      total: members.length,
      withContent: members.filter(
        (i) => articles[i.id] && articles[i.id].meta.status !== "pending",
      ).length,
    };
  });
const dependencies = new Set<string>(),
  checked = new Set<string>();
function checkCycle(id: string) {
  if (checked.has(id)) return;
  if (dependencies.has(id))
    throw Error("Prerequisite cycle: " + [...dependencies, id].join(" → "));
  const meta = articles[id]?.meta;
  if (!meta) return;
  dependencies.add(id);
  for (const prior of [
    ...meta.prerequisites,
    ...meta.relationships
      .filter((r) => r.type === "prerequisite")
      .map((r) => r.id),
  ])
    checkCycle(prior);
  dependencies.delete(id);
  checked.add(id);
}
for (const id in articles) checkCycle(id);
const statuses = Object.groupBy(Object.values(articles), (a) => a.meta.status);

const pending = items
  .filter((i) => !articles[i.id] || articles[i.id].meta.status === "pending")
  .map((i) => i.id);
const summary = {
  categories: items.filter((i) => !i.parent).length,
  total: items.length,
  withContent: items.length - pending.length,
  pending: pending.length,
};
mkdirSync("generated", { recursive: true });
mkdirSync("public/tree", { recursive: true });
for (const category of byCategory) {
  const entries = items
    .filter((it) => it.id.startsWith(category.id + "."))
    .map(({ id, title, count, number }) => ({ id, title, count, number }));
  writeFileSync(
    "public/tree/" + category.id + ".json",
    JSON.stringify(entries),
  );
}
writeFileSync(manifest, JSON.stringify(items, null, 2) + "\n");
writeFileSync(
  "generated/coverage.json",
  JSON.stringify(
    {
      summary,
      byCategory,
      statuses: Object.fromEntries(
        Object.entries(statuses).map(([name, values]) => [name, values.length]),
      ),
      pending,
    },
    null,
    2,
  ),
);
mkdirSync("generated/bodies", { recursive: true });
mkdirSync("public/equations", { recursive: true });
const catalog: Record<
  string,
  Pick<Article, "meta" | "headings" | "readingMinutes">
> = {};
const formulas: IndexedFormula[] = [];
for (const [id, record] of Object.entries(articles)) {
  catalog[id] = {
    meta: record.meta,
    headings: record.headings,
    ...(record.readingMinutes ? { readingMinutes: record.readingMinutes } : {}),
  };
  if (record.meta.status === "pending") continue;
  writeFileSync("generated/bodies/" + id + ".html", record.html);
  for (let start = 0; start < record.formulas.length; start += 12) {
    const batch = record.formulas.slice(start, start + 12);
    const rendered = JSON.stringify(
      Object.fromEntries(batch.map((r) => [r.id, r.html])),
    );
    const asset = checksum(rendered).slice(0, 20);
    writeFileSync("public/equations/" + asset + ".json", rendered);
    for (const f of batch) {
      const { html, ...entry } = f;
      if (!html) throw Error("Empty formula " + f.id);
      formulas.push({ ...entry, asset });
    }
  }
}
// Only remove obsolete files with the generator's exact digest format.
const activeAssets = new Set(formulas.map((f) => f.asset + ".json"));
for (const name of readdirSync("public/equations")) {
  if (/^[0-9a-f]{20}\.json$/.test(name) && !activeAssets.has(name))
    unlinkSync("public/equations/" + name);
}
writeFileSync("generated/articles.json", JSON.stringify(catalog));
writeFileSync("generated/formulas.json", JSON.stringify(formulas));
console.log(
  "Compiled",
  compiled,
  "of",
  files.length,
  "records ·",
  formulas.length,
  "formulas",
);

writeFileSync(
  "public/topics.json",
  JSON.stringify(
    items.map(({ id, title, count, number }) => ({
      id,
      title,
      authored:
        (!!articles[id] && articles[id].meta.status !== "pending") || undefined,
      count,
      number,
      keywords: [
        ...(articles[id]?.meta.aliases ?? []),
        ...(articles[id]?.meta.tags ?? []),
      ],
    })),
  ),
);
console.log(summary);
