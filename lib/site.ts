export const base = process.env.NEXT_PUBLIC_BASE_PATH || "";
export const origin =
  process.env.NEXT_PUBLIC_SITE_URL?.replace(/\/$/, "") || "";
export const repo =
  process.env.NEXT_PUBLIC_REPO ?? "https://github.com/1820ANKIT2029/ML-Maths";
export const href = (id: string) =>
  base + "/library/" + id.replaceAll(".", "/") + "/";
export type Item = {
  id: string;
  title: string;
  parent: string;
  number: number;
  count: number;
  note?: string;
};
export type Heading = { id: string; text: string; depth: number };
export type Series = { label: string; points: [number, number][] };
export type Chart = {
  lines?: boolean;
  title: string;
  description: string;
  x: string;
  y: string;
  series: Series[];
};
export const resources = {
  roadmap: "Learning roadmap",
  laboratory: "Laboratory",
  research: "Research Hub",
  formulas: "Formula reference",
  compare: "Model comparison",
  graph: "Knowledge graph",
  glossary: "Glossary",
  algorithms: "Algorithms",
  derivations: "Derivations",
  experiments: "Experiments",
  projects: "Projects",
  references: "Bibliography",
  bookmarks: "Bookmarks",
  history: "Reading history",
  search: "Search",
};
export type Tool = keyof typeof resources;
if (base && !/^\/[-a-zA-Z0-9_]+(?:\/[-a-zA-Z0-9_]+)*$/.test(base))
  throw Error("Use a site prefix such as /ML-Maths");
if (
  origin &&
  (!/^https?:\/\//.test(origin) || new URL(origin).origin !== origin)
)
  throw Error("Set NEXT_PUBLIC_SITE_URL to a plain HTTP(S) origin");
