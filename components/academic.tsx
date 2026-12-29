import { type ReactNode } from "react";

import katex from "katex";
import { mathOptions } from "../lib/math";
import { chartSchema, type Formula, type Meta } from "../lib/schema";
import { href, base } from "../lib/site";
import { controls } from "../lib/examples";

const names = [
  "Definition",
  "Notation",
  "Observation",
  "Theorem",
  "Lemma",
  "Proposition",
  "Corollary",
  "Proof",
  "Assumption",
  "Remark",
  "MathematicalIntuition",
  "Derivation",
  "WorkedExample",
  "Algorithm",
  "Pseudocode",
  "ComplexityAnalysis",
  "NotationTable",
  "ModelComparison",
  "ImportantObservation",
  "Warning",
  "CommonMistake",
  "FailureCase",
  "ResearchQuestion",
  "Exercise",
  "RevisionSummary",
];
type Body = { children?: ReactNode; title?: string };
export function MathBlock({
  tex,
  n,
  id,
}: {
  tex: string;
  n: number;
  id: string;
}) {
  return (
    <figure className="equation" id={id}>
      <div
        tabIndex={0}
        role="region"
        aria-label={"Equation " + n}
        dangerouslySetInnerHTML={{
          __html: katex.renderToString(tex, {
            ...mathOptions,
            displayMode: true,
          }),
        }}
      />
      <a aria-label={"Equation " + n + " permalink"} href={"#" + id}>
        ({n})
      </a>
      <button type="button" data-copy={tex}>
        Copy LaTeX
      </button>
    </figure>
  );
}
export function academic(meta: Meta, formulas: Formula[]) {
  let n = 0;
  const blocks = Object.fromEntries(
    names.map((name) => [
      name,
      ({ children, title }: Body) => (
        <section className={"statement " + name}>
          <strong>
            {name.replace(/([a-z])([A-Z])/g, "$1 $2")}
            {title && " · " + title}
          </strong>
          {children}
        </section>
      ),
    ]),
  );
  function Topic({ id, children }: { id: string; children: ReactNode }) {
    return (
      <a href={href(id)} data-topic={id}>
        {children}
      </a>
    );
  }
  function Bibliography() {
    return (
      <ol>
        {meta.references.map((r) => (
          <li id={"ref-" + r.id} key={r.id}>
            {r.url ? <a href={r.url}>{r.label}</a> : r.label}
          </li>
        ))}
      </ol>
    );
  }
  return {
    ...blocks,
    Example: blocks.WorkedExample,
    Complexity: blocks.ComplexityAnalysis,
    Diagram: ({ file, label }: { file: string; label: string }) => {
      if (!/^[a-z0-9-]+$/.test(file) || !label) throw Error("Invalid figure");
      return (
        <figure className="diagram">
          {/* Local vector images retain the supplied viewBox at every size. */}
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            alt={label}
            src={base + "/figures/" + file + ".svg"}
            decoding="async"
            loading="lazy"
          />
          <figcaption>{label}</figcaption>
        </figure>
      );
    },
    Lab: ({ kind }: { kind: string }) => {
      if (!Object.hasOwn(controls, kind)) throw Error("Unknown lab: " + kind);
      return (
        <figure
          className={"math-lab lab-" + kind}
          data-lab={kind}
          data-pagefind-ignore=""
        />
      );
    },
    Topic,
    RelatedTopic: Topic,
    PrerequisiteLink: Topic,
    Bibliography,
    Solution: ({ children, title }: Body) => (
      <details>
        <summary>{title || "Solution"}</summary>
        {children}
      </details>
    ),
    Figure: ({ children, title }: Body) => (
      <figure>
        {children}
        <figcaption>{title}</figcaption>
      </figure>
    ),
    Citation: ({ id }: { id: string }) => <a href={"#ref-" + id}>[{id}]</a>,
    EqRef: ({ id, topic, children }: Body & { id: string; topic?: string }) => (
      <a href={(topic ? href(topic) : "") + "#eq-" + id}>{children || id}</a>
    ),
    Equation: ({
      id,
      tex,
      name,
      model,
      symbols,
      conditions,
    }: Omit<Formula, "topic" | "html" | "name"> & { name?: string }) => {
      if (!/^[a-z][\w-]*$/i.test(id) || !id || !tex)
        throw Error("Equation requires a valid id and tex");
      const el = <MathBlock tex={tex} id={"eq-" + id} n={++n} />;
      if (name)
        formulas.push({
          id,
          name,
          tex,
          model,
          symbols,
          conditions,
          topic: meta.id,
          html: "",
        });
      return el;
    },
    Experiment: ({ data }: { data: unknown }) => {
      const chart = chartSchema.parse(data);
      return (
        <figure data-chart={JSON.stringify(chart)}>
          <figcaption>
            {chart.title} — {chart.description}
          </figcaption>
        </figure>
      );
    },
    a: ({ href: url, ...props }: React.ComponentProps<"a">) => (
      <a href={url?.startsWith("/") ? base + url : url} {...props} />
    ),
  };
}
