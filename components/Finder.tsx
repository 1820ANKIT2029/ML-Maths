"use client";
import { useEffect, useMemo, useState, useRef } from "react";
import { base, href } from "@/lib/site";
import { createSearch } from "@/lib/search";
import { topics, type Entry } from "@/lib/browser";
type Hit = { url: string; title: string; excerpt: string; context?: string };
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
  const api: Engine = await (engine ??= import(/* webpackIgnore: true */ path)
    .then(async (m) => {
      await m.options({ baseUrl: base + "/" });
      return m;
    })
    .catch((error) => {
      engine = undefined;
      throw error;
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
  return !query || i < 0 ? (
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
  const [attempt, retry] = useState(0);
  const [failed, setFailed] = useState(false);
  const [level, setLevel] = useState<string>();
  const [query, setQuery] = useState<string>(),
    [selectedCategory, filter] = useState<string>();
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
          setQuery((value) => value ?? params.get("q") ?? "");
          filter((value) => value ?? params.get("category") ?? "");
          setLevel((value) => value ?? params.get("difficulty") ?? "");
        }
      })
      .catch(() => setFailed(true));
  }, [page, attempt]);
  const q = query?.trim() ?? "";
  const category = selectedCategory ?? "";
  const options = useMemo(
    () => ({
      categories: list.filter((t) => !t.parent),
      levels: [
        ...new Set(list.flatMap((t) => (t.difficulty ? [t.difficulty] : []))),
      ],
      byPath: new Map(
        list.filter((t) => t.difficulty).map((t) => [href(t.id), t.difficulty]),
      ),
    }),
    [list],
  );
  const difficulty = level && options.levels.includes(level) ? level : "";
  const find = useMemo(() => createSearch(list), [list]);
  function reset() {
    select(-1);
    more(25);
    results([]);
    setHasMore(false);
    status("Searching…");
  }
  useEffect(() => {
    if (!list.length && !failed) return;
    let live = true;
    const timer = setTimeout(async () => {
      const local: Hit[] = find(q, category, difficulty).map(
        ({ entry, parent, rank }) => ({
          title: entry.title,
          url: href(entry.id),
          context: (rank < 0 ? "Similar spelling · " : "") + parent,
          excerpt: "",
        }),
      );
      if (limit === 25 || !q) {
        results(local);
        setHasMore(false);
      }
      if (!q) {
        status(local.length ? "" : "No matching topics.");
        return;
      }
      status("Searching…");
      try {
        const found = await fullText(q, category, limit);
        if (!live) return;
        const merged = new Map(local.map((h) => [h.url, h]));
        setHasMore(found.hasMore);
        for (const h of found.hits) {
          if (
            !h.title ||
            (difficulty &&
              options.byPath.get(h.url.split("#")[0]) !== difficulty)
          )
            continue;
          merged.set(h.url, { ...h, context: merged.get(h.url)?.context });
        }
        results([...merged.values()]);
        status(
          merged.size
            ? merged.size + " matches loaded"
            : found.hasMore
              ? "No matches in this batch. Load more results."
              : "No results. Try another term or category.",
        );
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
  }, [q, category, difficulty, options, find, limit, list, failed]);
  useEffect(() => {
    if (active >= 0)
      box.current
        ?.closest(".filters")
        ?.parentElement?.querySelector(".selected")
        ?.scrollIntoView({ block: "nearest" });
  }, [active]);
  return (
    <div
      onKeyDown={(e) => {
        if (e.target !== box.current || e.nativeEvent.isComposing) return;
        if (hits.length && ["ArrowUp", "ArrowDown"].includes(e.key)) {
          e.preventDefault();
          const i = Math.max(
            0,
            Math.min(hits.length - 1, active + (e.key === "ArrowUp" ? -1 : 1)),
          );
          select(i);
          if (i >= limit) more(limit + 25);
        }
        if (e.key === "Enter") {
          const hit = hits[Math.max(0, active)];
          if (hit) location.assign(hit.url);
          else if (q) {
            const first = find(q, category, difficulty)[0];
            if (first) location.assign(href(first.entry.id));
          }
        }
      }}
    >
      <div className="filters">
        <input
          aria-label="Search terms"
          type="search"
          ref={box}
          placeholder="Topics, aliases, or article text"
          value={query ?? ""}
          onChange={(e) => {
            setQuery(e.target.value);
            if (e.target.value.trim() !== q) reset();
          }}
        />
        <select
          aria-label="Category"
          value={category}
          onChange={(e) => {
            filter(e.target.value);
            reset();
          }}
        >
          <option value="">All categories</option>
          {options.categories.map((t) => (
            <option key={t.id} value={t.id}>
              {t.title}
            </option>
          ))}
        </select>
        {!!options.levels.length && (
          <select
            aria-label="Difficulty"
            value={difficulty}
            onChange={(e) => {
              setLevel(e.target.value);
              reset();
            }}
          >
            <option value="">All difficulties</option>
            {options.levels.map((value) => (
              <option key={value}>{value}</option>
            ))}
          </select>
        )}
      </div>
      {!page && (
        <a
          className="text-link minor"
          href={
            base +
            "/search/?" +
            new URLSearchParams({ q, category, difficulty })
          }
        >
          Open search page →
        </a>
      )}
      {failed && (
        <p role="alert">
          Could not load the topic index.{" "}
          <button
            className="btn"
            onClick={() => {
              setFailed(false);
              retry(attempt + 1);
            }}
          >
            Retry
          </button>
        </p>
      )}
      <div className="minor" role="status">
        {hits[active]
          ? active + 1 + " of " + hits.length + " · " + hits[active].title
          : state}
      </div>
      {hits.slice(0, limit).map((h, i) => (
        <a
          key={h.url}
          aria-current={i === active ? "true" : undefined}
          className={"result " + (i === active ? "selected" : "")}
          href={h.url}
        >
          <Highlight value={h.title} query={q} />
          <small>
            {h.context && <span className="result-context">{h.context}</span>}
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
