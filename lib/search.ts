import type { Entry } from "./browser";
function normalize(text: string) {
  return text
    .normalize("NFKD")
    .replace(/\p{M}/gu, "")
    .toLowerCase()
    .replace(/[\s_‐‑–—-]+/g, " ")
    .trim();
}
// One character inserted, removed, replaced or swapped with its neighbor.
function near(a: string, b: string) {
  if (Math.abs(a.length - b.length) > 1) return false;
  let i = 0;
  while (i < a.length && a[i] === b[i]) i++;
  if (a.length !== b.length)
    return (
      a.slice(i + Number(a.length > b.length)) ===
      b.slice(i + Number(b.length > a.length))
    );
  return (
    a.slice(i + 1) === b.slice(i + 1) ||
    (a[i] === b[i + 1] &&
      a[i + 1] === b[i] &&
      a.slice(i + 2) === b.slice(i + 2))
  );
}

export function createSearch(entries: Entry[]) {
  const titles = new Map(entries.map((entry) => [entry.id, entry.title]));
  const paths = new Map<string, string>([["", "Category"]]);
  function breadcrumb(parent: string) {
    const saved = paths.get(parent);
    if (saved) return saved;
    const name =
      parent
        .split(".")
        .map((_, i, parts) => titles.get(parts.slice(0, i + 1).join(".")))
        .filter(Boolean)
        .join(" › ") || "Category";
    paths.set(parent, name);
    return name;
  }
  const index = entries.map((entry) => ({
    entry,
    title: normalize(entry.title),
    terms: [
      ...entry.keywords,
      ...Array.from(entry.title.matchAll(/\(([^()]+)\)/g), (m) => m[1]),
    ].map(normalize),
    parent: breadcrumb(entry.parent),
  }));
  return (query: string, category: string, difficulty = "") => {
    const q = normalize(query);
    const matches: { entry: Entry; parent: string; rank: number }[] = [];
    const prefix = category + ".";
    const accepts = (entry: Entry) =>
      (!difficulty || entry.difficulty === difficulty) &&
      (!category || entry.id === category || entry.id.startsWith(prefix));
    for (const { entry, title, terms, parent } of index) {
      if (!accepts(entry) || (!q && !category && !difficulty && entry.parent))
        continue;
      const rank = !q
        ? 0
        : title === q
          ? 5
          : terms.includes(q)
            ? 4
            : title.startsWith(q)
              ? 3
              : title.includes(q)
                ? 2
                : terms.some((t) => t.includes(q))
                  ? 1
                  : 0;
      if (!q || rank) matches.push({ entry, parent, rank });
    }
    if (!matches.length && q.length >= 4 && q.length <= 80) {
      for (const { entry, title, terms, parent } of index) {
        if (accepts(entry) && (near(title, q) || terms.some((t) => near(t, q))))
          matches.push({ entry, parent, rank: -1 });
      }
    }
    return matches.sort(
      (a, b) =>
        b.rank - a.rank ||
        (q ? Number(!!b.entry.authored) - Number(!!a.entry.authored) : 0),
    );
  };
}
