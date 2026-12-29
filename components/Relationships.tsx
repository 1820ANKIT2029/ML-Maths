import { index } from "@/lib/library";
import { href } from "@/lib/site";
export function Relationships({
  links,
}: {
  links: { id: string; type: string }[];
}) {
  return (
    <section className="mt-8">
      <h2 id="connections">Connections</h2>
      {links.map(({ id, type }, i) => (
        <a href={href(id)} key={i} className="list-row">
          {index.get(id)?.title}
          <small>{type}</small>
        </a>
      ))}
    </section>
  );
}
