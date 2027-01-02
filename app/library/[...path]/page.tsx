import "katex/dist/katex.min.css";
import { connections } from "@/lib/connections";
import { ChevronRight } from "lucide-react";
import {
  items,
  articles,
  index,
  children,
  lineage,
  positions,
  markup,
} from "@/lib/library";
import { base, href, origin } from "@/lib/site";
import {
  Contents,
  Enhancements,
  ReadingProgress,
} from "@/components/ArticleTools";
import { Track } from "@/components/Personal";
import { Relationships } from "@/components/Relationships";
import { notFound } from "next/navigation";

type Props = { params: Promise<{ path: string[] }> };
export const dynamicParams = false;
export function generateStaticParams() {
  return items.map((i) => ({ path: i.id.split(".") }));
}
export async function generateMetadata({ params }: Props) {
  const id = (await params).path.join("."),
    item = index.get(id);
  if (!item) notFound();
  const title = lineage(item)
    .reverse()
    .map((i) => i.title)
    .join(" · ");
  const description =
    articles[id]?.meta.description ||
    item.note ||
    "Browse " + title + " in the Machine Learning Reference Library.";
  return {
    title,
    description,
    ...(!item.count && (!articles[id] || articles[id].meta.status === "pending")
      ? { robots: { index: false, follow: true } }
      : {}),
    openGraph: {
      siteName: "ML Reference",
      title,
      description,
      type:
        articles[id] && articles[id].meta.status !== "pending"
          ? "article"
          : "website",
      ...(origin ? { url: origin + href(id) } : {}),
    },
    ...(origin ? { alternates: { canonical: origin + href(id) } } : {}),
  };
}
export default async function Reference({ params }: Props) {
  const id = (await params).path.join("."),
    item = index.get(id);
  if (!item) notFound();
  const path = lineage(item),
    category = path[0],
    sub = children(id),
    article = articles[id],
    meta = article?.meta;
  const position = positions.get(id)!,
    prev = items[position - 1],
    next = items[position + 1];
  const pending = !meta || meta.status === "pending";
  const links = meta ? connections(meta) : [];
  const headings = [...(article?.headings ?? [])];
  if (sub.length) headings.push({ id: "topic-list", depth: 2, text: "Topics" });
  if (links.length)
    headings.push({ id: "connections", depth: 2, text: "Connections" });
  return (
    <div className="reading">
      {!pending && <ReadingProgress />}
      <article className="min-w-0">
        {origin && (
          <script
            type="application/ld+json"
            dangerouslySetInnerHTML={{
              __html: JSON.stringify({
                "@context": "https://schema.org",
                "@type": "BreadcrumbList",
                itemListElement: path.map((t, i) => ({
                  "@type": "ListItem",
                  position: i + 1,
                  name: t.title,
                  ...(origin ? { item: origin + href(t.id) } : {}),
                })),
              }).replaceAll("<", "\\u003c"),
            }}
          />
        )}
        <nav aria-label="Breadcrumb" className="crumbs">
          <a href={base + "/library/"}>Library</a>
          {path.slice(0, -1).map((p) => (
            <span className="flex items-center gap-2" key={p.id}>
              <ChevronRight size={13} />
              <a href={href(p.id)}>{p.title}</a>
            </span>
          ))}
        </nav>
        <div data-pagefind-body="">
          <span hidden data-pagefind-filter={"category:" + category.id} />
          <div className="row items-start">
            <h1 data-pagefind-meta="title">{item.title}</h1>
            <Track article={!pending} id={id} />
          </div>
          {item.note && <p>{item.note}</p>}
          {meta && (
            <>
              <p>{meta.description}</p>
              <div className="minor">
                {[...meta.tags, ...meta.aliases].join(" · ")}
              </div>
            </>
          )}
          {!pending && (
            <>
              <div className="meta-pills" data-pagefind-ignore="">
                <span
                  className={"pill pill-" + meta.status.replace(/\s+/g, "-")}
                >
                  {meta.status}
                </span>
                {meta.difficulty && (
                  <span className="pill">{meta.difficulty}</span>
                )}
                {article.readingMinutes && (
                  <span className="pill">
                    {article.readingMinutes} min read
                  </span>
                )}
                {meta.updated && (
                  <span className="pill">Updated {meta.updated}</span>
                )}
              </div>
              {links.some((link) => link.type === "prerequisite") && (
                <a className="text-link" href="#connections">
                  Check prerequisites ↓
                </a>
              )}
              <div
                className="article"
                dangerouslySetInnerHTML={{ __html: markup(id) }}
              />
              <Enhancements />
            </>
          )}
        </div>
        {pending && (
          <section className="notice">
            <strong>Content pending</strong>
            <p>
              The reference article for this {item.count ? "section" : "topic"}{" "}
              is not available yet.
            </p>
          </section>
        )}
        {!!sub.length && (
          <section>
            <h2 id="topic-list">Topics</h2>
            {sub.map((t) => (
              <a key={t.id} className="list-row" href={href(t.id)}>
                <span className="minor">{t.number}.</span>
                {t.title}
                <small>
                  {t.count
                    ? t.count + " topics"
                    : (articles[t.id]?.meta.status ?? "Pending")}
                </small>
                <ChevronRight size={15} />
              </a>
            ))}
          </section>
        )}
        {!!links.length && <Relationships links={links} />}
        <nav className="pager" aria-label="Sequential topics">
          {prev && (
            <a href={href(prev.id)}>
              <small>← Previous</small>
              {prev.title}
            </a>
          )}
          {next && (
            <a className="ml-auto text-right" href={href(next.id)}>
              <small>Next →</small>
              {next.title}
            </a>
          )}
        </nav>
        <a className="back-top text-link" href="#main">
          ↑ Back to top
        </a>
      </article>
      <Contents headings={headings} />
    </div>
  );
}
