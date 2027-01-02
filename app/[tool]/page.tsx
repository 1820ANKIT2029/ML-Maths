import "katex/dist/katex.min.css";
import { connections } from "@/lib/connections";
import { resources, href, base, origin, type Tool } from "@/lib/site";
import { authored, index, namedFormulas, firstEquations } from "@/lib/library";
import { Recent } from "@/components/Personal";
import { Compare, Formulas, Graph } from "@/components/Tools";
import Roadmap from "@/components/Roadmap";
import { Laboratory, ResearchHub } from "@/components/StudyHubs";
import Finder from "@/components/Finder";
type Props = { params: Promise<{ tool: Tool }> };
export const dynamicParams = false;
export function generateStaticParams() {
  return Object.keys(resources).map((tool) => ({ tool }));
}
export async function generateMetadata({ params }: Props) {
  const { tool } = await params,
    title = resources[tool];
  return {
    title,
    ...(["bookmarks", "history", "search"].includes(tool)
      ? { robots: { index: false, follow: true } }
      : {}),
    openGraph: {
      siteName: "ML Reference",
      type: "website",
      title,
      description: title + " in the Machine Learning Reference Library.",
      ...(origin ? { url: origin + base + "/" + tool + "/" } : {}),
    },
    description: title + " in the Machine Learning Reference Library.",
    ...(origin
      ? { alternates: { canonical: origin + base + "/" + tool + "/" } }
      : {}),
  };
}
function Content({ tool }: { tool: Tool }) {
  if (tool === "laboratory") return <Laboratory />;
  if (tool === "research") return <ResearchHub />;
  if (tool === "roadmap") return <Roadmap />;
  if (tool === "bookmarks" || tool === "history") return <Recent mode={tool} />;
  if (tool === "search") return <Finder page />;
  if (tool === "formulas") {
    const formulas = namedFormulas();
    return (
      <Formulas
        initial={firstEquations(formulas)}
        formulas={formulas.map((f) => ({
          ...f,
          category: index.get(f.topic.split(".")[0])!.title,
          source: index.get(f.topic)!.title,
        }))}
      />
    );
  }
  if (tool === "compare")
    return (
      <Compare
        models={authored.flatMap(({ meta: m }) =>
          m.comparison
            ? [{ id: m.id, title: m.title, fields: m.comparison }]
            : [],
        )}
      />
    );
  if (tool === "graph")
    return (
      <Graph
        edges={authored.flatMap(({ meta: m }) =>
          connections(m).map((r) => ({
            from: m.id,
            label: m.title,
            to: r.id,
            target: index.get(r.id)!.title,
            type: r.type,
          })),
        )}
      />
    );
  const rows =
    tool === "references"
      ? authored.flatMap(({ meta: m }) =>
          m.references.map((r) => (
            <a
              key={m.id + r.id}
              href={href(m.id) + "#ref-" + r.id}
              className="list-row"
            >
              {r.label} · {m.title}
            </a>
          )),
        )
      : authored
          .filter(({ meta }) => meta.collections.includes(tool))
          .map(({ meta: m }) => (
            <a className="list-row" href={href(m.id)} key={m.id}>
              {m.title}
            </a>
          ));
  return rows.length ? (
    rows
  ) : (
    <p className="notice">
      Content pending. No articles have been added to this collection yet.
    </p>
  );
}
export default async function Resource({ params }: Props) {
  const { tool } = await params;
  return (
    <div className="tool">
      <nav className="crumbs" aria-label="Breadcrumb">
        <a href={base + "/"}>Library</a> / {resources[tool]}
      </nav>
      <h1>{resources[tool]}</h1>
      <Content tool={tool} />
    </div>
  );
}
