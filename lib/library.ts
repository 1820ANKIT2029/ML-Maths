import { readFileSync } from "node:fs";
import type { Article } from "./compile";
import type { Item } from "./site";
export const items: Item[] = JSON.parse(
  readFileSync("content/navigation.json", "utf8"),
);
export const articles: Record<string, Article> = JSON.parse(
  readFileSync("generated/articles.json", "utf8"),
);
export const index = new Map(items.map((i) => [i.id, i]));
export const children = (id = "") => items.filter((i) => i.parent === id);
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
