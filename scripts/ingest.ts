import {
  readFileSync,
  writeFileSync,
  existsSync,
  readdirSync,
  mkdirSync,
} from "node:fs";
import { join } from "node:path";
import { parseOutline } from "../lib/outline";
import { compile, validateLinks, type Article } from "../lib/compile";
import type { Item } from "../lib/site";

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
for (const file of readdirSync(directory, {
  recursive: true,
  encoding: "utf8",
}).filter((f) => f.endsWith(".mdx"))) {
  try {
    const article = await compile(read(join(directory, file)), index);
    if (articles[article.meta.id])
      throw Error("Duplicate topic " + article.meta.id);
    articles[article.meta.id] = article;
  } catch (e) {
    console.error(file);
    throw e;
  }
}
validateLinks(articles, items);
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
mkdirSync("public", { recursive: true });
writeFileSync(manifest, JSON.stringify(items, null, 2) + "\n");
writeFileSync(
  "generated/coverage.json",
  JSON.stringify({ summary, pending }, null, 2),
);
writeFileSync("generated/articles.json", JSON.stringify(articles));
writeFileSync(
  "public/topics.json",
  JSON.stringify(
    items.map(({ id, title, count, number }) => ({
      id,
      title,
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
