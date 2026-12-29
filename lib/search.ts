import type { Entry } from "./browser";
function normalize(text: string) {
  return text
    .normalize("NFKD")
    .replace(/\p{M}/gu, "")
    .toLowerCase()
    .replace(/[\s_‐‑–—-]+/g, " ")
    .trim();
}
export function createSearch(entries: Entry[]) {
  const titles = new Map(entries.map((entry) => [entry.id, entry.title]));
  const index = entries.map((entry) => ({
    entry,
    title: normalize(entry.title),
    terms: [
      ...entry.keywords,
      ...Array.from(entry.title.matchAll(/\(([^()]+)\)/g), (m) => m[1]),
    ].map(normalize),
    parent: titles.get(entry.parent) || "Category",
  }));
  return (query: string, category: string) => {
    const q = normalize(query);
    return index
      .flatMap(({ entry, title, terms, parent }) => {
        if (
          category &&
          entry.id !== category &&
          !entry.id.startsWith(category + ".")
        )
          return [];
        if (!q && !category && entry.parent) return [];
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
        if (q && !rank) return [];
        return [{ entry, parent, rank }];
      })
      .sort(
        (a, b) =>
          b.rank - a.rank ||
          (q ? Number(!!b.entry.authored) - Number(!!a.entry.authored) : 0),
      );
  };
}
