import { base, type Item } from "./site";
export type Entry = Item & { keywords: string[] };
let catalog: Promise<Entry[]> | undefined;
export function topics() {
  return (catalog ??= fetch(base + "/topics.json")
    .then((r) => r.json())
    .then((list: Entry[]) =>
      list.map((t) => ({
        ...t,
        parent: t.id.split(".").slice(0, -1).join("."),
      })),
    )
    .catch((e) => {
      catalog = undefined;
      throw e;
    }));
}
export function read<T>(key: string, fallback: T): T {
  try {
    return (
      JSON.parse(localStorage.getItem("ml:" + base + ":" + key) ?? "null") ??
      fallback
    );
  } catch {
    return fallback;
  }
}
export function save(key: string, value: unknown) {
  try {
    localStorage.setItem("ml:" + base + ":" + key, JSON.stringify(value));
  } catch {
    return false;
  }
  return true;
}
