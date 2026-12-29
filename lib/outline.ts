import type { Item } from "./site";
export function parseOutline(raw: string) {
  const lines = raw.trim().split(/\r?\n/);
  if (
    lines.shift()?.trim() !==
    "list of topic names within the field of Machine Learning"
  )
    throw Error("Check overview header");
  const items: Item[] = [],
    stack: Item[] = [],
    seen = new Set<string>();
  let category = 0;
  for (const line of lines) {
    if (!line.trim()) continue;
    if (
      line.startsWith("Anomaly detection is used ") &&
      stack.at(-1)?.title.startsWith("Anomaly / outlier detection")
    ) {
      stack.at(-1)!.note = line.trim();
      continue;
    }
    const match = line.match(/^( *)(\d+)\. +(.+)$/);
    const depth = match ? 1 + match[1].length / 3 : 0;
    if (
      !Number.isInteger(depth) ||
      depth > stack.length ||
      (!match && /^\s|^\d/.test(line))
    )
      throw Error("Invalid nesting: " + line);
    stack.length = depth;
    const title = (match?.[3] ?? line).trim(),
      parent = stack.at(-1)?.id ?? "";
    const slug = title
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .slice(0, 64)
      .replace(/^-|-$/g, "");
    const id = parent ? parent + "." + slug : slug;
    if (!slug || seen.has(id)) throw Error("Invalid or duplicate route " + id);
    seen.add(id);
    for (const ancestor of stack) ancestor.count++;
    const item = {
      title,
      parent,
      id,
      number: match ? Number(match[2]) : ++category,
      count: 0,
    };
    items.push(item);
    stack.push(item);
  }
  return items;
}
