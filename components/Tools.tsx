"use client";
import { useState } from "react";
import type { Formula } from "@/lib/schema";
import { href } from "@/lib/site";
import { Enhancements } from "./ArticleTools";

export function Formulas({
  formulas,
}: {
  formulas: (Formula & { category: string; source: string })[];
}) {
  const [q, search] = useState(""),
    [category, filter] = useState(""),
    [model, pick] = useState("");
  if (!formulas.length)
    return (
      <p className="notice">
        Content pending. Named equations will appear here with links to their
        source articles.
      </p>
    );
  const matches = formulas.filter(
    (f) =>
      (!category || f.category === category) &&
      (!model || f.model === model) &&
      [f.name, f.model, f.source, f.symbols, f.tex]
        .join(" ")
        .toLowerCase()
        .includes(q.toLowerCase()),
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
          onChange={(e) => search(e.target.value)}
        />
        {(["category", "model"] as const).map((k) => (
          <select
            key={k}
            aria-label={k}
            value={k === "category" ? category : model}
            onChange={(e) => (k === "category" ? filter : pick)(e.target.value)}
          >
            <option value="">Any {k}</option>
            {[...new Set(formulas.map((f) => f[k]))].map(
              (v) => v && <option key={v}>{v}</option>,
            )}
          </select>
        ))}
      </div>
      {!matches.length && <p>No matching formulas.</p>}
      {matches.map((f) => (
        <section key={f.topic + f.id}>
          <h2>{f.name}</h2>
          <div
            dangerouslySetInnerHTML={{
              __html: f.html
                .replaceAll('id="eq-', 'id="' + f.topic + "-eq-")
                .replaceAll('href="#eq-', 'href="#' + f.topic + "-eq-"),
            }}
          />
          {f.symbols && <p>{f.symbols}</p>}
          {f.conditions && <p>{f.conditions}</p>}
          {f.model && <p>{f.model}</p>}
          <a href={href(f.topic) + "#eq-" + f.id}>{f.source}</a>
        </section>
      ))}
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
