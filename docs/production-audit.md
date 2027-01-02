# ML Reference production audit

## Baseline and priorities

This audit covers the working tree including the in-progress study hubs, roadmap, renderer and Linear Regression material. The overview and manifest agree on 17 categories and 1,674 numbered topics. A warm production build took 126.00 seconds, verified 1,708 public routes and 24,371 distinct internal destinations, and indexed all 1,691 entries. No release-blocking build failure or route migration was found.

| Issue | Location | Root Cause | Impact | Priority | Proposed Fix |
| --- | --- | --- | --- | --- | --- |
| Slow simulated mobile paint | app/layout.tsx, components/Shell.tsx | Every route loads math styles and the complete menu stack. Lighthouse found 88,792 unused bytes in one 124,886-byte shared chunk. | Homepage LCP 5.59 s | P1 | Scope math styles to reading and tool routes, split the menu at interaction and remeasure |
| Expensive export checks | scripts/verify.ts | Builds a full DOM and walks each tree several times, including large KaTeX subtrees | Cost grows with total HTML | P1 | Read tags once with a streaming HTML parser, retaining target and metadata checks |
| Repeated build work | scripts/ingest.ts, lib/library.ts | Warm runs rewrite article bodies and formula batches. The formula page parses the catalog twice. | Extra disk writes and parsing | P1 | Reuse unchanged artifacts and share the formula input |
| Excessive client work | components/Lab.tsx, Shell.tsx, Personal.tsx | All lab families share one import, hidden desktop tree fetches data on phones, history scans the catalog per entry | Unnecessary downloads and quadratic history lookup | P1 | Split lab families, defer invisible navigation and use keyed lookup |
| Stale search navigation | components/Finder.tsx | Debounce retains previous hits. A new query can submit the old first result. Index errors can be cleared by the empty search. | Wrong destination or silent failure | P1 | Bind hits to query and filters, persist errors and support retry |
| Lost article is silent | scripts/ingest.ts | Missing files and intentional pending entries have the same coverage result | Content can disappear while a release passes | P1 | Report missing IDs separately and add an explicit release completeness check |
| Duplicate index and unhelpful 404 | app/library/page.tsx, scripts/serve.ts | Category index re-exports the homepage. Preview emits plain text for bad routes. | Repeated sitemap content and dead ends | P2 | Give the index a focused view and canonical URL, serve a navigable 404 |
| Missing study context | topic route, roadmap, metadata | Only 3 prerequisite edges, 1,656 entries without outgoing typed links, no difficulty values, 49 repeated case-insensitive titles | Learners cannot infer dependencies or distinguish all results by title | P2 | Surface supplied prerequisites, ancestor paths, revision headings and roadmap status. Leave missing metadata for review |
| Long-page reading friction | components/ArticleTools.tsx, app/globals.css | Per-frame React updates, nested math scroll containers, no return link, linear framework sections | Hard to track position, compare code or revisit key sections | P2 | Update progress without rendering, keep one scroll surface and enhance matching implementation sections progressively |
| Incomplete validation | lib/compile.tsx, scripts/verify.ts | Skipped heading levels silently normalized, no reachability check, undeclared raw MDX attributes | Editorial mistakes pass unnoticed | P2 | Report repairs, guard attributes, check reachability, canonicals and metadata |
| Limited regression coverage | tests/browser, tests/unit | Missing 320 px and wide desktop checks, missing recovery and keyboard cases | Layout and state regressions | P2 | Exercise both themes at seven widths, axe and navigation failures |
| Historical docs | README.md, docs | Prior results cover 92 authored records, no current scale harness | Stale release guidance | P3 | Preserve historical measurements and document this run separately |

## Curriculum review

The roadmap and outline serve different purposes. The three supplied prerequisite edges all point to earlier entries. Level 1 has programming material without a mapped library reading. Repeated titles include Factor Analysis, Isomap and Isolation Forest in separate branches. Preserve their contexts and IDs. All entries have headings, but 948 have a one-minute reading estimate. This is a review queue signal, not a quality judgment. Verify the short entries against their sources before adding missing assumptions, notation, exercises, difficulty, links or citations. Compilation checks syntax and references only. No theorem, numerical result or implementation output was inferred or executed.
