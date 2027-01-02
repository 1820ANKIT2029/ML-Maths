import { readFileSync } from "node:fs";
import type { IndexedFormula } from "./schema";
import type { Article } from "./compile";
import type { Item } from "./site";
export const items: Item[] = JSON.parse(
  readFileSync("content/navigation.json", "utf8"),
);
export const articles: Record<
  string,
  Pick<Article, "meta" | "headings" | "labs" | "readingMinutes">
> = JSON.parse(readFileSync("generated/articles.json", "utf8"));
export const index = new Map(items.map((i) => [i.id, i]));
const byParent = new Map<string, Item[]>();
for (const item of items) {
  if (!byParent.has(item.parent)) byParent.set(item.parent, []);
  byParent.get(item.parent)!.push(item);
}
export const children = (id = "") => byParent.get(id) ?? [];
export const positions = new Map(items.map((item, i) => [item.id, i]));
export function markup(id: string) {
  if (!articles[id]) return "";
  return readFileSync("generated/bodies/" + id + ".html", "utf8");
}
export function namedFormulas() {
  return JSON.parse(
    readFileSync("generated/formulas.json", "utf8"),
  ) as IndexedFormula[];
}
export function firstEquations(formulas: IndexedFormula[]) {
  const pages = new Map<string, Record<string, string>>();
  for (const f of formulas.slice(0, 12))
    if (!pages.has(f.asset))
      pages.set(
        f.asset,
        JSON.parse(
          readFileSync("public/equations/" + f.asset + ".json", "utf8"),
        ),
      );
  return Object.fromEntries(pages);
}
export const roots = children();
export const authored = Object.values(articles).filter(
  (a) => a.meta.status !== "pending",
);
export function lineage(item: Item) {
  const chain = [item];
  while (item.parent) {
    item = index.get(item.parent)!;
    chain.unshift(item);
  }
  return chain;
}
