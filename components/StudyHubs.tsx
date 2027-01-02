import { authored, index } from "@/lib/library";
import { controls } from "@/lib/examples";
import { base, href } from "@/lib/site";
import { Playground, Notebook } from "./StudyControls";

function ReadingList({ title, match }: { title: string; match: RegExp }) {
  const entries = authored.flatMap(({ meta, headings }) =>
    headings
      .filter((h) => match.test(h.text))
      .map((h) => ({
        url: href(meta.id) + "#" + h.id,
        topic: meta.title,
        heading: h.text,
        category: index.get(meta.id.split(".")[0])!.title,
      })),
  );
  if (!entries.length) return null;
  return (
    <details className="study-list">
      <summary>
        {title} ({entries.length})
      </summary>
      {Object.entries(Object.groupBy(entries, (e) => e.category)).map(
        ([category, rows]) => (
          <section key={category}>
            <h3>{category}</h3>
            {rows?.map((e) => (
              <a key={e.url} className="list-row" href={e.url}>
                {e.topic}
                {e.heading !== title && <small> &middot; {e.heading}</small>}
              </a>
            ))}
          </section>
        ),
      )}
    </details>
  );
}

export function Laboratory() {
  const labs = authored.flatMap(({ meta, labs }) =>
    (labs ?? []).map(({ kind, anchor }) => ({
      kind,
      url: href(meta.id) + "#" + anchor,
      title: meta.title,
      category: index.get(meta.id.split(".")[0])!.title,
      parameters: controls[kind].map((field) => field[0]).join(", "),
    })),
  );
  return (
    <div className="study">
      <p>
        Choose a model, predict what will change, then adjust one parameter at a
        time. Reset the controls to compare your result with the starting point.
      </p>
      {labs.length ? (
        <Playground labs={labs} />
      ) : (
        <p>Interactive labs are pending.</p>
      )}
      <h2>Derive, implement and practice</h2>
      <nav className="links" aria-label="Laboratory resources">
        <a href={base + "/derivations/"}>Derivations</a>
        <a href={base + "/experiments/"}>Experiments</a>
        <a href={base + "/projects/"}>Projects</a>
        <a href={base + "/research/#notebook"}>Research notebook</a>
      </nav>
      <ReadingList title="Implementation" match={/^Implementation$/i} />
      <ReadingList
        title="Practice problems"
        match={/practice (problems|exercises|questions)|numerical practice/i}
      />
    </div>
  );
}

export function ResearchHub() {
  return (
    <div className="study">
      <p>
        Choose a paper or an open question. Reproduce the original result before
        changing the model, then compare both runs under the same conditions.
      </p>
      <nav className="links" aria-label="Research resources">
        <a href={base + "/roadmap/#level-16"}>
          Level 16 &middot; Research methodology
        </a>
        <a href={base + "/references/"}>Bibliography</a>
        <a href={base + "/laboratory/"}>Laboratory</a>
        <a href="#notebook">Open notebook</a>
      </nav>
      <h2>Find a starting point</h2>
      <ReadingList
        title="Papers and references"
        match={/research (papers|references)/i}
      />
      <ReadingList
        title="Research questions and directions"
        match={/research (questions?|direction|objectives|perspective)/i}
      />
      <ReadingList
        title="Experiments and ablations"
        match={/research experiments|ablation|research-oriented project/i}
      />
      <h2>Plan a reproduction</h2>
      <ol>
        <li>
          Record the paper, assumptions and equations. Work through the
          derivation independently.
        </li>
        <li>
          Match the dataset, splits, training settings and metrics. Review{" "}
          <a
            href={href(
              "mlops-engineering.ml-experiment-management.experiment-reproducibility",
            )}
          >
            experiment reproducibility
          </a>
          .
        </li>
        <li>
          State a hypothesis and isolate one change. Record the baseline and
          modified runs with{" "}
          <a
            href={href(
              "mlops-engineering.mlops-foundations.experiment-tracking",
            )}
          >
            experiment tracking
          </a>
          .
        </li>
        <li>
          Compare the results, check{" "}
          <a
            href={href(
              "ml-pipeline-concepts.model-selection.comparison-methods.statistical-hypothesis-tests-see-evaluation",
            )}
          >
            statistical assumptions
          </a>{" "}
          and document limitations.
        </li>
      </ol>
      <h2 id="notebook">Research notebook</h2>
      <Notebook />
    </div>
  );
}
