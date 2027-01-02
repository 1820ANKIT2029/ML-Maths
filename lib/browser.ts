import { base, type Item } from "./site";
export type Entry = Item & {
  keywords: string[];
  authored?: boolean;
  difficulty?: string;
};
const branches = new Map<string, Promise<Item[]>>();
export function descendants(root: string) {
  if (!/^[a-z0-9-]+$/.test(root)) throw Error("Invalid category");
  const cached = branches.get(root);
  if (cached) return cached;
  const request = fetch(base + "/tree/" + root + ".json")
    .then(async (response) => {
      if (!response.ok) throw Error("Topic list unavailable");
      const entries: Item[] = await response.json();
      return entries.map((i) => ({
        ...i,
        parent: i.id.slice(0, i.id.lastIndexOf(".")),
      }));
    })
    .catch((err) => {
      branches.delete(root);
      throw err;
    });
  branches.set(root, request);
  return request;
}
let catalog: Promise<Entry[]> | undefined;
export function topics() {
  return (catalog ??= fetch(base + "/topics.json")
    .then((r) => {
      if (!r.ok) throw Error("Topic list unavailable");
      return r.json();
    })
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
