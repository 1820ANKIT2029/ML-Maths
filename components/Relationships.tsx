import { index } from "@/lib/library";
import { href } from "@/lib/site";
export function Relationships({
  links,
}: {
  links: { id: string; type: string }[];
}) {
  const prerequisites = links.filter(
    (l) => l.type.toLowerCase() === "prerequisite",
  );
  const related = links.filter((l) => l.type.toLowerCase() === "related");
  const other = links.filter(
    (l) => !["prerequisite", "related"].includes(l.type.toLowerCase()),
  );
  const groups = [
    { label: "Prerequisites", items: prerequisites, kind: "prereq" },
    { label: "Related concepts", items: related, kind: "related" },
    { label: "Other connections", items: other, kind: "other" },
  ].filter((g) => g.items.length > 0);
  return (
    <section className="connections">
      <h2 id="connections">Connections</h2>
      {groups.map((group) => (
        <div className="conn-group" key={group.kind}>
          <h3>{group.label}</h3>
          <div className="conn-grid">
            {group.items.map(({ id, type }, i) => (
              <a
                href={href(id)}
                key={id + ":" + type + ":" + i}
                className={"conn-card conn-" + group.kind}
              >
                <span className="conn-title">{index.get(id)?.title}</span>
                {group.kind === "other" && (
                  <small className="conn-type">{type}</small>
                )}
              </a>
            ))}
          </div>
        </div>
      ))}
    </section>
  );
}
