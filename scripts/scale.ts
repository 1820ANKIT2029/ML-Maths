import { readFileSync } from "node:fs";
import { createSearch } from "../lib/search";
import { parseOutline } from "../lib/outline";
import { href } from "../lib/site";
import type { Entry } from "../lib/browser";

const source: Entry[] = JSON.parse(readFileSync("public/topics.json", "utf8"));
const labels = source.filter((s) => s.id.includes("."));
// Repeat real labels with a unique leading number to isolate synthetic routes.
function measure(size: number) {
  const lines = ["list of topic names within the field of Machine Learning"];
  for (let i = 0; i < size; i++) {
    if (i % 100 === 0) lines.push("Group " + Math.floor(i / 100));
    lines.push(
      (i % 100) + 1 + ". " + i + " " + labels[i % labels.length].title,
    );
  }
  const start = performance.now();
  const tree = parseOutline(lines.join("\n"));
  const routes = new Set(tree.map((item) => href(item.id)));
  const groups = Object.groupBy(tree, (item) => item.parent);
  if (routes.size !== tree.length || groups["group-0"]?.length !== 100)
    throw Error("Invalid tree");
  const navigation = performance.now() - start;
  const entries = tree.map((item) => ({
    ...item,
    title: item.title.replace(/^\d+ /, ""),
    keywords: [],
    authored: true,
  }));
  const before = performance.now();
  const find = createSearch(entries);
  const index = performance.now() - before;
  const queries = [
    "regression",
    "a",
    "linear regression",
    "regressiom",
    "tree",
  ];
  const samples: number[] = [];
  for (let i = 0; i < 110; i++) {
    const t = performance.now();
    find(queries[i % queries.length], "");
    if (i >= 10) samples.push(performance.now() - t);
  }
  samples.sort((a, b) => a - b);
  const ms = (n: number) => Number(n.toFixed(3));
  return {
    topics: size,
    routes: routes.size,
    navigationMs: ms(navigation),
    indexMs: ms(index),
    queryP50Ms: ms(samples[49]),
    queryP95Ms: ms(samples[94]),
  };
}
console.table([100, 1000, 10000].map(measure));
