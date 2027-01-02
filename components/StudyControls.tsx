"use client";

import dynamic from "next/dynamic";
import { useEffect, useRef, useState } from "react";

const Lab = dynamic(() => import("./Lab").then((m) => m.Lab), {
  loading: () => <p>Loading controls…</p>,
});

type Example = {
  kind: string;
  title: string;
  category: string;
  parameters: string;
  url: string;
};

export function Playground({ labs }: { labs: Example[] }) {
  const [query, search] = useState("");
  const [choice, select] = useState(
    labs.find((l) => l.kind === "quadraticDescent")?.url,
  );
  const matches = labs.filter((l) =>
    [l.title, l.category, l.parameters]
      .join(" ")
      .toLowerCase()
      .includes(query.trim().toLowerCase()),
  );
  const active = matches.find((l) => l.url === choice) ?? matches[0];
  return (
    <>
      <div className="study-fields">
        <label>
          Search {labs.length} examples
          <input
            type="search"
            placeholder="Topic, category or parameter"
            value={query}
            onChange={(e) => search(e.target.value)}
          />
        </label>
        <label>
          Interactive example
          <select
            disabled={!active}
            value={active?.url ?? ""}
            onChange={(e) => select(e.target.value)}
          >
            {Object.entries(Object.groupBy(matches, (l) => l.category)).map(
              ([category, rows]) => (
                <optgroup key={category} label={category}>
                  {rows?.map((l) => (
                    <option key={l.url} value={l.url}>
                      {l.title} · {l.parameters}
                    </option>
                  ))}
                </optgroup>
              ),
            )}
          </select>
        </label>
      </div>
      {!active ? (
        <p role="status">
          No examples match. Try a different topic or parameter.
        </p>
      ) : (
        <div className="article">
          <h2>{active.title}</h2>
          <a href={active.url}>Open this example in the library</a>
          <figure className={"math-lab lab-" + active.kind}>
            <Lab key={active.url} kind={active.kind} />
          </figure>
        </div>
      )}
    </>
  );
}

const fields = [
  ["Paper and source", "Title, authors, link and claim to reproduce"],
  ["Hypothesis", "What should change, and why?"],
  ["Model and derivation", "Assumptions, objective and optimization method"],
  [
    "Reproduction setup",
    "Data, split, seed, environment, parameters and metrics",
  ],
  [
    "Baseline and ablation",
    "Original result, reproduced result and isolated change",
  ],
  ["Findings and limitations", "Evidence, uncertainty and next steps"],
];
const key = "ml-reference:research-draft";

export function Notebook() {
  const form = useRef<HTMLFormElement>(null);
  const [message, report] = useState("");
  useEffect(() => {
    try {
      const draft = JSON.parse(localStorage.getItem(key) ?? "{}");
      for (const [field] of fields) {
        const input = form.current?.elements.namedItem(field);
        if (
          input instanceof HTMLTextAreaElement &&
          typeof draft[field] === "string"
        )
          input.value = draft[field];
      }
    } catch {
      if (form.current) form.current.dataset.unavailable = "true";
    }
  }, []);
  function save() {
    const node = form.current!;
    try {
      if (node.dataset.unavailable) throw Error();
      localStorage.setItem(
        key,
        JSON.stringify(Object.fromEntries(new FormData(node))),
      );
      report("Saved in this browser.");
    } catch {
      report("Local saving unavailable. Download your notes before leaving.");
    }
  }
  function download() {
    const data = new FormData(form.current!);
    const markdown = fields
      .map(([field]) => "## " + field + "\n\n" + data.get(field))
      .join("\n\n");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(
      new Blob([markdown], { type: "text/markdown" }),
    );
    link.download = "research-notes.md";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  return (
    <form ref={form} onChange={save}>
      <p>
        One draft is stored in this browser. Download it before starting a
        different study.
      </p>
      <div className="study-fields">
        {fields.map(([field, hint]) => (
          <label key={field}>
            {field}
            <textarea name={field} rows={4} placeholder={hint} />
          </label>
        ))}
      </div>
      <button type="button" className="btn" onClick={download}>
        Download Markdown
      </button>
      <span role="status"> {message}</span>
    </form>
  );
}
