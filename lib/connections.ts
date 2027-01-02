import type { Meta } from "./schema";

export function connections(meta: Meta) {
  return [
    ...meta.prerequisites.map((id) => ({ type: "prerequisite", id })),
    ...meta.related.map((id) => ({ type: "related", id })),
    ...meta.relationships,
  ];
}

export function validatePrerequisites(records: Record<string, { meta: Meta }>) {
  const visiting = new Set<string>();
  const checked = new Set<string>();
  function visit(id: string) {
    if (checked.has(id)) return;
    if (visiting.has(id))
      throw Error("Prerequisite cycle: " + [...visiting, id].join(" → "));
    const record = records[id];
    if (!record) return; // An outline entry can still be pending.
    visiting.add(id);
    for (const edge of connections(record.meta))
      if (edge.type === "prerequisite") visit(edge.id);
    visiting.delete(id);
    checked.add(id);
  }
  for (const id of Object.keys(records)) visit(id);
}
