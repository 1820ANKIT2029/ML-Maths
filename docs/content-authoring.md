# Authoring and importing content

## Add a topic

1. Update `ML overview.txt` with the exact supplied name in its intended position. Keep the opening sentence. Put a category on an unnumbered line. Number its immediate entries with no leading spaces. Indent each deeper level by three spaces.
2. Run `npm run content` and review `content/navigation.json`. Find the new entry by full path, since the same name can occur under different parents. Its page exists even without a file.
3. If an existing ID disappears or changes title, ingestion fails. Review redirects, incoming links and saved IDs before an intentional move. Update front matter and links together, then explicitly run `npm run content -- --accept-migration`. This accepts the changed manifest. It does not create redirects or migrate browser storage.
4. Resolve sibling slug collisions in the parser with a reviewed mapping before accepting any change. Never silently append numbers that depend on ordering.

## Add the supplied material

Create a UTF-8 `.mdx` file anywhere below `content/`. Filenames are independent of routing. Use only trusted authors’ files. The build evaluates reviewed repository MDX. It rejects module declarations, spread attributes, standalone expressions and arbitrary calls. Use literal data for experiments and literal String.raw templates with optional trim() for TeX. Treat the compiler and cache as trusted build inputs. Review pasted material, strip unintended executable expressions, and preserve all prose, equations, proofs, qualifications, units, figures, references and code.

The following is a template for a pending record. Replace the placeholder with a supplied description. If no description exists, omit the file and leave the entry pending.

```yaml
---
id: supervised-learning-algorithms.linear-models.linear-regression
title: Linear Regression
description: "Replace with the supplied description"
status: pending
---
```

Use `draft`, `under revision` or `complete` when adding a body. Follow the [schema](content-schema.md). Use ordinary Markdown and headings beginning at level two. The application owns the article title. Use GFM tables and fenced code with a Shiki language name. Keep relevant source sections in their original order. Escape literal braces and less-than signs in prose when needed for MDX.

### Components

Use paired tags with a blank line before and after Markdown children. Statement blocks accept an optional `title`.

- `Definition`, `Theorem`, `Lemma`, `Proposition`, `Corollary`, `Proof`, `Assumption`, `Remark`
- `MathematicalIntuition`, `Derivation`, `WorkedExample`, `Algorithm`, `Pseudocode`, `ComplexityAnalysis`
- `NotationTable`, `ModelComparison`, `ImportantObservation`, `Warning`, `CommonMistake`, `FailureCase`
- `ResearchQuestion`, `Exercise`, `Solution` (collapsible), `RevisionSummary`, `Figure` (title becomes caption)

For links use `<Topic id="types-of-learning">Types of learning</Topic>`. The components `PrerequisiteLink` and `RelatedTopic` use the same syntax. Declare the relationship in metadata to include it in the graph. Root-relative Markdown links receive the configured base path. Do not hard-code a repository prefix. Put supplied local media in `public/` and include text alternatives. For MDX images on a subpath use a URL relative to the article or the complete deployment path.

A `<Citation id="key" />` links to the corresponding reference entry. Place `<Bibliography />` where the list belongs. Ingestion appends references if no bibliography is present. See [notation](mathematical-notation.md) for formulas and cross-references.

## Experiments and projects

Assign an existing topic to `collections: [experiments]` or `collections: [projects]`. Supply its problem, mathematical formulation, data, assumptions, algorithm, methodology, metrics, results, limitations, extensions and implementation links as available. Link to relevant topics via explicit metadata.

The optional `Experiment` block accepts a validated `data` object. Provide `title`, `description`, `x` and `y` strings and a nonempty `series` array. Each series holds a `label` and numeric `points` pairs. Use the description for the mathematical interpretation. See [the rendering test](../tests/fixtures/render.mdx) for syntax only. The SVG plots the selected series using its own extents. The reader can inspect exact coordinates in a table, change series and reset.

For a new visualization type, add a Zod schema and an MDX adapter in `components/academic.tsx`. Keep a readable caption and render controls in a lazy module following `ArticleTools.tsx` and `Chart.tsx`. Include keyboard controls, labels, reset and an equivalent data view. Test with isolated fixtures.

The unsupervised learning examples use the same `Lab` component. Their controls are in `lib/examples.ts`, the supplied observations are in `lib/unsupervised-data.json`, and the calculations and charts live in `components/UnsupervisedLab.tsx`. Source chapter numbering continues across the topic pages. Keep the taxonomy notes with their chapter overviews.

For preprocessing, evaluation and graph examples, use a registered block such as `<Lab kind="demoStats" />`. The controls in `lib/examples.ts` supply the defaults and ranges for `components/TopicLab.tsx`. Label any adjacent static illustration separately so readers can distinguish it from the adjustable result.

Deep learning articles use `Diagram` for static illustrations and `Lab` for adjustable examples. Register the control names and ranges in `lib/examples.ts` and implement the corresponding `dl` case in `components/DeepLearningLab.tsx`. For example, `<Lab kind="dlConv" />` computes the effective kernel and output shape. Keep fixed illustrations separate from live results and link the original notes in the article references.

Reinforcement learning examples use `<Lab kind="rlQ" />` and other `rl` controls defined in `lib/examples.ts`. Keep calculations and plots in `components/ReinforcementLab.tsx`. Label fixed calculations as initial examples so readers can distinguish them from live slider results. Use `Diagram` for static figures.

Use `<Lab kind="betaUpdate" />` for Beta-Bernoulli updating. The other Bayesian examples use the `bayes` controls in `lib/examples.ts` and plots in `components/BayesianLab.tsx`. Keep their source settings and label any fixed illustrations separately from the live results.

## Review

Use `<Lab kind="quadraticDescent" />` for the six gradient descent updates on the squared loss starting at 3.5. The learning rate ranges from 0.01 to 0.95. Readers can inspect each parameter and loss in the accompanying table.

Use `lines: true` on an `Experiment` to compare ordered series on common axes. For pipeline controls, the slider ranges live in `lib/examples.ts` and the calculations in `components/PipelineLab.tsx`. Use `Diagram` for static SVGs and include a full-size link for wide decision trees.

For the imported revision notes, local diagrams live under `public/figures/`. Use `<Diagram file="learning-signals" label="Learning signals" />` with the SVG filename stem and an accessible caption. The build verifies that the image exists. Use `<Lab kind="shrinkage" />` for a parameterized example. The allowed names, original inputs and numerical helpers live in `lib/examples.ts`. The interactive controls in `components/Lab.tsx` load on demand. The `data-task` attribute on each revision checkbox needs a unique stable value across the library. Checkbox selections stay in local storage.

Run `npm run content` and inspect `generated/coverage.json`. Run unit tests, the export and browser tests as described in the README. Check the actual article in both themes. Review scientific accuracy against the supplied source separately from automated syntax checks.
