"use client";
import { useEffect, useMemo, useState } from "react";
import type { IndexedFormula } from "@/lib/schema";
import { href, base } from "@/lib/site";
import { Enhancements } from "./ArticleTools";

type Equations = Record<string, string>;
const downloads = new Map<string, Promise<Equations>>();
function fetchEquations(asset: string) {
  const cached = downloads.get(asset);
  if (cached) return cached;
  const request = fetch(base + "/equations/" + asset + ".json")
    .then(async (r) => {
      if (!r.ok) throw Error("Could not load equations");
      return (await r.json()) as Equations;
    })
    .catch((err) => {
      downloads.delete(asset);
      throw err;
    });
  downloads.set(asset, request);
  return request;
}
export function Formulas({
  initial,
  formulas,
}: {
  initial: Record<string, Equations>;
  formulas: (IndexedFormula & { category: string; source: string })[];
}) {
  const [q, search] = useState(""),
    [category, filter] = useState(""),
    [model, pick] = useState("");
  const [rendered, setRendered] = useState(initial);
  const [limit, show] = useState(12);
  const [failed, fail] = useState<string[]>([]);
  const matches = useMemo(() => {
    const term = q.trim().toLowerCase();
    return formulas.filter(
      (f) =>
        (!category || f.category === category) &&
        (!model || f.model === model) &&
        (!term ||
          [f.name, f.model, f.source, f.symbols, f.conditions, f.tex]
            .join(" ")
            .toLowerCase()
            .includes(term)),
    );
  }, [formulas, q, category, model]);
  const visible = matches.slice(0, limit);
  const missing = [...new Set(visible.map((f) => f.asset))]
    .filter((key) => !rendered[key] && !failed.includes(key))
    .join(",");
  useEffect(() => {
    if (!missing) return;
    let live = true;
    const timer = setTimeout(() => {
      const keys = missing.split(",");
      Promise.allSettled(keys.map(fetchEquations)).then((responses) => {
        if (!live) return;
        const loaded: Record<string, Equations> = {};
        const unavailable: string[] = [];
        responses.forEach((response, i) => {
          if (response.status === "fulfilled") loaded[keys[i]] = response.value;
          else unavailable.push(keys[i]);
        });
        setRendered((prev) => ({ ...prev, ...loaded }));
        if (unavailable.length) fail((old) => [...old, ...unavailable]);
      });
    }, 80);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [missing]);
  if (!formulas.length)
    return (
      <p className="notice">
        Content pending. Named equations will appear here with links to their
        source articles.
      </p>
    );

  return (
    <>
      <Enhancements />
      <div className="filters">
        <input
          type="search"
          aria-label="Find formula"
          placeholder="Search formulas"
          value={q}
          onChange={(e) => {
            show(12);
            search(e.target.value);
          }}
        />
        {(["category", "model"] as const).map((k) => (
          <select
            key={k}
            aria-label={k}
            value={k === "category" ? category : model}
            onChange={(e) => {
              show(12);
              (k === "category" ? filter : pick)(e.target.value);
            }}
          >
            <option value="">Any {k}</option>
            {[...new Set(formulas.map((f) => f[k]))].map(
              (v) => v && <option key={v}>{v}</option>,
            )}
          </select>
        ))}
      </div>
      {!matches.length && <p>No matching formulas.</p>}
      <p role="status">
        {visible.length} of {matches.length} formulas
      </p>
      {visible.map((f) => (
        <section key={f.topic + "#" + f.id}>
          <h2>{f.name}</h2>
          {rendered[f.asset]?.[f.id] ? (
            <div
              dangerouslySetInnerHTML={{
                __html: rendered[f.asset][f.id]
                  .replaceAll('id="eq-', 'id="' + f.topic + "-eq-")
                  .replaceAll('href="#eq-', 'href="#' + f.topic + "-eq-"),
              }}
            />
          ) : failed.includes(f.asset) ? (
            <button
              className="btn"
              onClick={() => fail(failed.filter((x) => x !== f.asset))}
            >
              Retry equation
            </button>
          ) : (
            <p>Loading equation…</p>
          )}
          {f.symbols && <p>{f.symbols}</p>}
          {f.conditions && <p>{f.conditions}</p>}
          {f.model && f.model !== f.source && <p>{f.model}</p>}
          <a href={href(f.topic) + "#eq-" + f.id}>{f.source}</a>
        </section>
      ))}
      {matches.length > limit && (
        <button className="btn" onClick={() => show(limit + 12)}>
          Show more formulas
        </button>
      )}
    </>
  );
}
type Model = { id: string; title: string; fields: Record<string, string> };
export function Compare({ models }: { models: Model[] }) {
  const [ids, set] = useState(models.slice(0, 2).map((m) => m.id));
  if (!models.length)
    return (
      <p className="notice">
        Content pending. No models have comparison data yet.
      </p>
    );
  const chosen = models.filter((m) => ids.includes(m.id));
  return (
    <>
      <fieldset className="filters">
        <legend>Select models</legend>
        {models.map((m) => (
          <label key={m.id}>
            <input
              type="checkbox"
              checked={ids.includes(m.id)}
              onChange={(e) =>
                set(
                  e.target.checked
                    ? [...ids, m.id]
                    : ids.filter((i) => i !== m.id),
                )
              }
            />{" "}
            {m.title}
          </label>
        ))}
      </fieldset>
      <div
        className="scroll-table"
        tabIndex={0}
        role="region"
        aria-label="Model comparison"
      >
        <table>
          <thead>
            <tr>
              <th>Property</th>
              {chosen.map((m) => (
                <th key={m.id}>
                  <a href={href(m.id)}>{m.title}</a>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {[...new Set(models.flatMap((m) => Object.keys(m.fields)))].map(
              (k) => (
                <tr key={k}>
                  <th>{k}</th>
                  {chosen.map((m) => (
                    <td key={m.id}>{m.fields[k] ?? "Not supplied"}</td>
                  ))}
                </tr>
              ),
            )}
          </tbody>
        </table>
      </div>
    </>
  );
}
type Edge = {
  from: string;
  label: string;
  to: string;
  target: string;
  type: string;
};
export function Graph({ edges }: { edges: Edge[] }) {
  const [id, choose] = useState(edges[0]?.from);
  if (!edges.length)
    return (
      <p className="notice">
        Content pending. No topic relationships have been documented yet.
      </p>
    );
  const names = new Map(
    edges.flatMap(
      (e) =>
        [
          [e.from, e.label],
          [e.to, e.target],
        ] as const,
    ),
  );
  const neighbors = edges.filter((e) => e.from === id || e.to === id);
  const height = Math.max(140, neighbors.length * 64);
  return (
    <>
      <select
        aria-label="Focus topic"
        value={id}
        onChange={(e) => choose(e.target.value)}
      >
        {[...names].map(([i, t]) => (
          <option key={i} value={i}>
            {t}
          </option>
        ))}
      </select>
      <div
        className="graph-box scroll-table"
        role="region"
        aria-label="Topic connections"
        tabIndex={0}
      >
        <div
          style={{
            minWidth: 540,
            minHeight: height,
            display: "grid",
            gridTemplateColumns: "1fr 96px 1.5fr",
            alignItems: "center",
          }}
        >
          <a href={href(id)}>{names.get(id)}</a>
          <svg
            aria-hidden="true"
            width="96"
            height={height}
            stroke="var(--graph)"
            fill="var(--graph)"
          >
            <circle cx={9} cy={height / 2} r={4} />
            {neighbors.map((e, i) => {
              const y = (height * (i + 0.5)) / neighbors.length;
              return (
                <g key={i}>
                  <path
                    d={
                      "M9 " +
                      height / 2 +
                      " C48 " +
                      height / 2 +
                      " 48 " +
                      y +
                      " 87 " +
                      y
                    }
                    fill="none"
                  />
                  <circle cx="87" cy={y} r={3} />
                </g>
              );
            })}
          </svg>
          <div
            style={{
              display: "grid",
              gridTemplateRows: "repeat(" + neighbors.length + ",1fr)",
              minHeight: height,
            }}
          >
            {neighbors.map((e, i) => (
              <div className="row" key={i}>
                <div>
                  <div className="minor">
                    {e.from === id ? "→ " : "← "}
                    {e.type}
                  </div>
                  <a href={href(e.from === id ? e.to : e.from)}>
                    {e.from === id ? e.target : e.label}
                  </a>
                </div>
                <button
                  className="btn"
                  onClick={() => choose(e.from === id ? e.to : e.from)}
                >
                  Refocus
                </button>
              </div>
            ))}
          </div>
        </div>
      </div>
    </>
  );
}
