"use client";
import { useEffect, useState, useRef } from "react";
import { base, href } from "@/lib/site";
import { topics, type Entry } from "@/lib/browser";
type Hit = { url: string; title: string; excerpt: string };
type Data = {
  url: string;
  meta: { title: string };
  excerpt: string;
  sub_results?: { url: string; title: string; excerpt: string }[];
};
type Engine = {
  options: (o: { baseUrl: string }) => Promise<void>;
  search: (
    q: string,
    o: unknown,
  ) => Promise<{ results: { data: () => Promise<Data> }[] }>;
};
let engine: Promise<Engine> | undefined;
async function fullText(q: string, category: string, take: number) {
  const path = base + "/pagefind/pagefind.js";
  const api: Engine = await (engine ??= import(
    /* webpackIgnore: true */ path
  ).then(async (m) => {
    await m.options({ baseUrl: base + "/" });
    return m;
  }));
  const response = await api.search(
    q,
    category ? { filters: { category } } : {},
  );
  const pages = await Promise.all(
    response.results.slice(0, take).map((r) => r.data()),
  );
  return {
    hasMore: response.results.length > take,
    hits: pages.flatMap((p) => [
      { url: p.url, title: p.meta.title, excerpt: p.excerpt },
      ...(p.sub_results ?? [])
        .filter((s) => s.url.includes("#"))
        .map((s) => ({ ...s, title: p.meta.title + " · " + s.title })),
    ]),
  };
}
function Highlight({ value, query }: { value: string; query: string }) {
  const clean = value
    .replace(/<\/?mark>/g, "")
    .replaceAll("&amp;", "&")
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">");
  const i = clean.toLowerCase().indexOf(query.toLowerCase());
  return i < 0 ? (
    clean
  ) : (
    <>
      {clean.slice(0, i)}
      <mark>{clean.slice(i, i + query.length)}</mark>
      {clean.slice(i + query.length)}
    </>
  );
}
export default function Finder({ page = false }: { page?: boolean }) {
  const [list, setList] = useState<Entry[]>([]);
  const [query, setQuery] = useState(""),
    [category, filter] = useState("");
  const [hits, results] = useState<Hit[]>([]),
    [active, select] = useState(-1),
    [limit, more] = useState(25);
  const [state, status] = useState("");
  const [hasMore, setHasMore] = useState(false);
  const box = useRef<HTMLInputElement>(null);
  useEffect(() => {
    box.current?.focus();
    const params = new URLSearchParams(location.search);
    topics()
      .then((entries) => {
        setList(entries);
        if (page) {
          setQuery(params.get("q") || "");
          filter(params.get("category") || "");
        }
      })
      .catch(() => status("Could not load the topic index."));
  }, [page]);
  const q = query.trim();
  useEffect(() => {
    let live = true;
    const timer = setTimeout(async () => {
      const includes = (s: string) => s.toLowerCase().includes(q.toLowerCase());
      const matched = list.filter(
        (t) =>
          (!category || t.id.split(".")[0] === category) &&
          (q
            ? includes(t.title) || t.keywords.some(includes)
            : category || !t.parent),
      );
      matched.sort(
        (a, b) =>
          Number(b.title.toLowerCase().startsWith(q.toLowerCase())) -
          Number(a.title.toLowerCase().startsWith(q.toLowerCase())),
      );
      const local = matched.map((t) => ({
        title: t.title,
        url: href(t.id),
        excerpt: list.find((r) => r.id === t.parent)?.title || "Category",
      }));
      if (limit === 25) {
        results(local);
        setHasMore(false);
      }
      if (!q) {
        status("");
        return;
      }
      status("Searching…");
      try {
        const found = await fullText(q, category, limit);
        if (!live) return;
        const merged = new Map(local.map((h) => [h.url, h]));
        setHasMore(found.hasMore);
        for (const h of found.hits) if (h.title) merged.set(h.url, h);
        results([...merged.values()]);
        status(merged.size ? "" : "No results. Try another term or category.");
      } catch {
        if (live)
          status(
            "Full-text index unavailable. Showing matches from the topic index.",
          );
      }
    }, 120);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [q, category, list, limit]);
  return (
    <div
      onKeyDown={(e) => {
        if ((e.target as HTMLElement).tagName === "SELECT") return;
        if (["ArrowUp", "ArrowDown"].includes(e.key)) {
          e.preventDefault();
          const i = Math.max(
            0,
            Math.min(hits.length - 1, active + (e.key === "ArrowUp" ? -1 : 1)),
          );
          select(i);
          more(Math.max(i + 1, limit));
          e.currentTarget
            .querySelectorAll(".result")
            [i]?.scrollIntoView({ block: "nearest" });
        }
        if (e.key === "Enter" && e.target === box.current && hits.length)
          location.assign(hits[Math.max(0, active)].url);
      }}
    >
      <div className="filters">
        <input
          aria-label="Search terms"
          type="search"
          ref={box}
          placeholder="Topics, aliases, or article text"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            select(-1);
            more(25);
          }}
        />
        <select
          aria-label="Category"
          value={category}
          onChange={(e) => {
            filter(e.target.value);
            select(-1);
            more(25);
          }}
        >
          <option value="">All categories</option>
          {list
            .filter((t) => !t.parent)
            .map((t) => (
              <option key={t.id} value={t.id}>
                {t.title}
              </option>
            ))}
        </select>
      </div>
      {!page && (
        <a
          className="text-link minor"
          href={base + "/search/?" + new URLSearchParams({ q, category })}
        >
          Open search page →
        </a>
      )}
      <div className="minor" role="status">
        {state}
      </div>
      {hits.slice(0, limit).map((h, i) => (
        <a
          key={h.url}
          className={"result " + (i === active ? "selected" : "")}
          href={h.url}
        >
          <Highlight value={h.title} query={q} />
          <small>
            <Highlight value={h.excerpt} query={q} />
          </small>
        </a>
      ))}
      {(limit < hits.length || hasMore) && (
        <button className="btn" onClick={() => more(limit + 25)}>
          More results
        </button>
      )}
    </div>
  );
}
