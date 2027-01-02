# ML Reference verification report

## 1. Executive summary

The static library has 17 categories, 1,674 numbered entries, 968 named formulas and 176 lab placements. The outline order, numbers, identifiers, routes and supplied article sources survived the changes. The work preserves the existing App Router, trusted MDX, KaTeX, Shiki and Pagefind architecture. The [initial audit](production-audit.md) records findings before implementation. The [historical measurements](optimization-report.md) used a smaller corpus and are excluded from the comparison.

All 19 unit tests, 12 applicable fixture checks and 30 production browser tests passed. The final warm build took 93.62 seconds. Chrome loaded 18.5% less JavaScript and 38.9% less CSS on the homepage. Simulated mobile LCP still exceeded 2.5 seconds. Treat the results as local static-export evidence. Hosted user experience and full WCAG conformance remain unverified.

## 2. Issues identified and resolved

| Issue | Severity | Root cause | Fix | Status |
| --- | --- | --- | --- | --- |
| Initial payload and simulated mobile paint | P1 | Global math styles and eagerly imported controls | Load math styles on reading and tool routes and import dialogs and menus on interaction | Payload reduced, mobile target open |
| Article verification cost | P1 | Multiple DOM traversals per exported page | Collect metadata, links, assets and anchors in one parser pass | Implemented |
| Excess build work | P1 | Unconditional writes and redundant formula reads | Preserve identical files and pass the catalog to the first batch | Implemented |
| Client work at scale | P1 | Full lab bundle, offscreen branch downloads, repeated linear history lookups | Lazy family modules, viewport-aware branch loading, keyed history and list batches | Implemented |
| Unreliable search | P1 | Previous selection available during debounce, failures obscured | Clear stale selection, rank immediately on Enter, announce status and retry catalog fetches | Implemented |
| Missing content indistinguishable from pending | P1 | Combined coverage count | Separate missing file IDs and optional strict release flag | Implemented |
| Duplicate category index and missing-route handling | P2 | Duplicate homepage content and bare preview errors | Dedicated index, origin-aware metadata, error boundary and linked 404 | Implemented |
| Long pages and examples | P2 | Scroll renders, nested overflow, long code, no review navigation | Update progress directly, isolate scroll regions, add revision links and accessible framework tabs | Implemented |
| Source consistency and navigation validation | P2 | Silent heading corrections, no graph reachability pass | Report repairs, restrict active attributes, check accessibility of routes via static links, validate canonical URLs | Automated checks added, editorial work open |
| Sparse educational metadata | P2 | Missing source relationships and difficulty | Surface existing links and levels, show difficulty filters only with supplied values | Editorial review open |
| Browser coverage and maintenance | P2–P3 | Narrow test matrix and outdated guidance | Expanded tests, benchmarks, documentation and reusable template | Implemented |

## 3. Performance comparison

Measurements use Windows, Node 22.18.0, Next.js 16.5.3 with Webpack and four workers. Both build timings include warm ingestion, static export, Pagefind indexing and verification. Separate fresh ingestion took 313.97 seconds. A preliminary full build took 132.54 seconds during a concurrent clean install. These wall-clock samples depend on filesystem cache and machine load.

The export analyzer counted 1,710 directory index files, including framework error pages. The production verifier checks 1,708 public routes. The script-tag accounting below includes the 112,594-byte legacy polyfill that current Chrome skips.

| Export measure | Before | After | Change |
| --- | ---: | ---: | ---: |
| Full command | 126.00 s | 93.62 s | −25.7% |
| Homepage referenced scripts | 718,202 B | 606,444 B | −15.6% |
| Homepage estimated script gzip | 227,176 B | 189,805 B | −16.5% |
| Category index HTML | 102,005 B | 77,058 B | −24.5% |
| Largest topic HTML | 2,727,427 B | 2,727,395 B | −32 B |
| Entire export | 633,216,878 B | 631,097,235 B | −2,119,643 B |
| Pagefind files | 5,908,835 B | 5,908,893 B | +58 B |
| All JavaScript files | 1,680,093 B | 1,688,418 B | +8,325 B |

The total JavaScript grew slightly with additional interactions and separate chunks. Initial transfer fell because most routes no longer start with the Radix stack. The longest math chapter retains its full static derivations. The uncompressed homepage CSS fell from 59,292 to 36,207 bytes. Topic and tool routes still use KaTeX and now load 61,413 CSS bytes.

### Homepage results

| Metric | Before | After | Improvement |
| --- | ---: | ---: | --- |
| Build time | 126.00 s | 93.62 s | 32.38 s shorter |
| JavaScript loaded | 605,608 B | 493,850 B | 18.5% smaller |
| CSS loaded | 59,292 B | 36,207 B | 38.9% smaller |
| Initial load event, local desktop | 328.7 ms | 135.2 ms | 193.5 ms earlier |
| LCP, simulated mobile | 5.59 s | 4.83 s | 0.76 s earlier, above target |
| INP | Not measured | Not measured | Not measured |
| CLS, simulated mobile | 0.000006 | 0.000006 | Unchanged, below 0.1 |
| Lighthouse performance | 75 | 73 | 2 points lower on first run |
| Lighthouse accessibility | 100 | 100 | Unchanged |
| Lighthouse SEO | 100 | 100 | Unchanged |

The table compares the first Lighthouse 12.8.2 mobile navigation for each build on the same uncompressed loopback preview. Two additional final runs scored 82 and 82, with LCP of 4.76 and 4.77 seconds. Across the three final runs, total blocking time varied from 56 to 376.5 ms. The hero H1 was the largest paint in every run. The baseline has one sample, so there is insufficient evidence for a stable change in score. Total blocking time cannot establish INP.

The desktop comparison used fresh Chrome 159.0.8154.113 contexts at 1440 × 960 with local response interception, uncompressed bytes, no throttling and observation to network idle. The same seven-route harness sampled both exports. Load times are single samples subject to concurrent machine activity. A second final run with the new `npm run measure` command sampled a 141.9 ms homepage load and 448 ms LCP, illustrating this variation. No hosted or field metrics were collected.

| Local desktop route | Load ms before → after | LCP ms before → after | Loaded JS bytes before → after |
| --- | ---: | ---: | ---: |
| Home | 328.7 → 135.2 | 368 → 176 | 605,608 → 493,850 |
| Unsupervised learning category | 427.3 → 281.5 | 332 → 248 | 607,726 → 499,810 |
| Supervised learning | 656.0 → 229.1 | 448 → 204 | 607,726 → 499,810 |
| Other generative architectures | 2,014.1 → 1,025.2 | 1,068 → 768 | 607,726 → 499,810 |
| Ensemble methods | 697.1 → 271.3 | 576 → 224 | 607,726 → 499,810 |
| Search | 245.6 → 129.1 | 168 → 108 | 618,085 → 513,163 |
| Formulas | 420.5 → 323.2 | 344 → 248 | 618,085 → 513,163 |

### Scale probe

`npm run scale` generates unique numbered labels from the real catalog in groups of 100. Navigation time includes parsing, route construction and grouping. Index time measures local title metadata. Query timings use five terms, ten warmups and 100 samples. The final query path includes typo fallback and ancestor labels. The extra work increased p95, while staying below 2 ms in this isolated sample.

| Synthetic topics | Final routes including groups | Final navigation ms | Final index ms | Local query p95 ms before → after |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 101 | 0.765 | 1.065 | 0.036 → 0.064 |
| 1,000 | 1,010 | 3.083 | 2.323 | 0.118 → 0.327 |
| 10,000 | 10,100 | 25.529 | 31.621 | 1.170 → 1.715 |

These are Node microbenchmarks. They exclude browser rendering, debounce, Pagefind, MDX compilation and Next prerendering. Full builds and browser timings use the actual 1,691 entries. No 10,000-page export time is extrapolated.

## 4. Architecture

The site remains an export of individual routes. Server Components resolve the current article and its immediate navigation. Client controls load the topic catalog only for discovery and personal lists. One relationship helper handles both metadata formats in the compiler, prerequisite traversal, graph and article. Formula filtering now includes conditions, and equation downloads settle as a batch. Static markup carries a single highlighted copy of each snippet. The copy button reads that code directly.

The release verifier checks all manifest topics for reachability from the homepage. It checks the exported links, fragments, script and stylesheet targets, expected equation assets, branch files, H1 count, title, description, indexing intent and math errors. With an origin it checks each canonical and Open Graph URL and emits the sitemap. It does not crawl external references or execute supplied programs.

## 5. UI and accessibility

The original visual identity, serif titles, local Inter and theme tokens remain. The category index opens directly into browsing. Keyboard users can traverse the menu, search with Ctrl/Command + K, move through results with arrows, return with Escape and jump to the beginning of a reading. The contents rail tracks visible sections and follows the active link. Wide displays have one scrolling region. Code, tables and equations keep their own horizontal movement on small screens. The syntax palette, line numbers and mobile copy header received contrast and sizing corrections.

## 6. Educational review

- **Learning.** Roadmap completion counts completed and mastered levels. In-progress and revision links return to saved levels. The article exposes declared prerequisites near the introduction. The outline order remains authoritative.
- **Reference.** Search shows ancestor context for repeated titles, accepts one-edit suggestions when local terms fail and merges Pagefind excerpts. Difficulty filters are conditional. Named formulas link back to their original derivations. Framework tabs enhance paired examples with NumPy first and support direct anchors, keyboard selection, static reading and copying.
- **Revision.** The contents filter links to existing definitions, formulation, interpretation, assumptions, practice and review sections. The original prose stays in place. Bookmarks form a personal reading list and the roadmap links to flagged levels.
- **Review queue.** The compiler normalized 213 skipped heading levels in 192 records. The coverage report lists their anchors. All 1,691 records are marked complete. Of those, 948 have a one-minute estimate. There are 49 repeated case-insensitive titles across different contexts, 1,656 entries with no outgoing typed links, three declared prerequisite edges and no difficulty values. No declared prerequisite points later in the outline. The estimates and counts guide manual review. They do not certify mathematical depth or completeness.

## 7. Files changed

Paths below describe this pass, including edits layered onto existing local work.

| Files | Purpose |
| --- | --- |
| `app/error.tsx`, `app/not-found.tsx` (new) | Retry and recovery navigation |
| `app/layout.tsx`, `app/page.tsx`, `app/globals.css` | Metadata, focus, links, scoped styles, typography and responsive reading |
| `app/library/page.tsx`, `app/library/[...path]/page.tsx`, `app/[tool]/page.tsx` | Category index, connections, reading navigation, graph and formula data |
| `components/LibraryDialog.tsx`, `components/ResourceMenu.tsx` (new), `components/Shell.tsx` | Lazy accessible overlays, keyboard return and mobile branch loading |
| `components/Diagrams.tsx`, `components/LevelStatus.tsx`, `components/Roadmap.tsx` | Category count, level progress and saved reading links |
| `components/ArticleTools.tsx`, `components/Personal.tsx`, `lib/implementation.ts` (new) | Reading progress, revision filtering, copy, framework tabs and history |
| `components/Lab.tsx`, `components/UnsupervisedExtrasLab.tsx`, `components/Tools.tsx` | Lab dispatch and formula batching |
| `components/Finder.tsx`, `lib/browser.ts`, `lib/search.ts` | Filter metadata, accessible results, ranking, error handling and spelling suggestions |
| `lib/connections.ts` (new), `lib/compile.tsx`, `lib/library.ts`, `lib/roadmap.tsx` | Relationship rules, heading diagnostics, table and link handling, formula inputs |
| `scripts/ingest.ts`, `scripts/serve.ts`, `scripts/verify.ts` | Fingerprint, coverage, asset reuse, 404 status and export validation |
| `scripts/scale.ts`, `scripts/measure.mjs` (new), `package.json`, `package-lock.json` | Reproducible measurements and direct declaration of the already locked HTML parser |
| `tests/browser/production.spec.ts` (new), `tests/browser/roadmap.spec.ts`, `tests/unit/content.test.ts`, `tests/unit/search.test.ts` | Browser matrix, accessibility, progress, authoring and search regressions |
| `README.md`, `docs/architecture.md`, `docs/content-authoring.md`, `docs/content-schema.md`, `docs/deployment.md`, `docs/design-system.md`, `docs/mathematical-notation.md` | Maintenance and release guidance |
| `docs/production-audit.md`, `docs/production-report.md`, `docs/topic-template.md` (new) | Audit, evidence and reusable template |

No source files were removed. Existing edits to the agent rules, supplied articles, figures, study hubs, controls, site configuration and study tests were retained. Generated assets were rebuilt through project commands. No commit, push or deployment was performed.

## 8. Verification results

| Check | Outcome |
| --- | --- |
| Clean npm install | Passed. Two isolated installs used the baseline and final lockfiles. The final offline install added 644 packages. npm warned about ESLint 9 and whatwg-encoding. |
| `npm run content -- --fresh --require-files` | Passed, all 1,691 records compiled from source. No missing files. |
| `npm run content`, `npm run coverage` | Passed, 1,691 cache hits, 17 categories and zero pending records. |
| `npm run check`, `npm test` | Passed strict TypeScript, ESLint and 19 tests in four unit files. |
| `npm run test:fixture` | Passed at `/ML-Maths` with a local absolute origin, 12 applicable browser tests and 19 intentionally skipped production cases. |
| `npm run build` | Passed after the fixture. Pagefind indexed all 1,691 topics. The verifier checked 1,708 pages and 24,373 distinct internal destinations. No broken targets or orphaned topics. |
| `npm run analyze` | Passed against the final export. |
| `npm run e2e` | Passed all 30 production Chrome cases in 4.5 minutes, including all supplied labs, links, formulas, tabs, copy, history and roadmap persistence, dialogs, retry, no-JS examples and 404 recovery. |
| `npm run scale` and `npm run measure` | Passed the scale probe and four-route Chrome measurement. |
| Responsive layout and axe | Passed layout checks on home, roadmap, Linear Regression, formulas, laboratory, research and search in both themes at 320, 375, 425, 768, 1024, 1440 and 1920 CSS pixels. Axe ran on those pages in both themes at 1920 and in existing selected cases. |
| Manual browser inspection | Reviewed desktop and narrow light and dark views, including the code header. The category index, graph, comparison, glossary, algorithms, derivations, experiments, projects, bibliography, bookmarks and history also fit a 320 px dark viewport. |
| `git diff --check` | Passed. Outline and tracked navigation have no changes. |
| `npm audit --omit=dev` | Failed with four low-severity findings through one advisory. |

The first expanded browser run found insufficient contrast for the light syntax orange and a clipboard expectation sensitive to Windows line endings. The first 320 px visual inspection also showed wrapped language and copy labels. The revision darkens tokens, keeps labels intact and compares the complete copied snippet to its source with normalized newlines. Educational Python code was never executed.

## 9. Remaining issues

1. **P1.** Simulated mobile LCP remains 4.76–4.83 seconds against the 2.5-second target. Real-user LCP, INP and CLS remain unverified.
2. **P2.** `npm audit --omit=dev` exits with four low-severity findings through the [KaTeX advisory](https://github.com/advisories/GHSA-238p-pmpm-9mq7). Both math integrations specify `^0.16.0`. The suggested forced upgrade crosses their declared compatibility range. This pass keeps trusted local input and disabled KaTeX trust.
3. **P2.** Sparse educational metadata and repaired headings require source review. Browser checks cover representative Chrome pages. Manual assistive technology checks and other engines remain outstanding.
4. **P3.** The largest articles and bibliography still carry substantial static markup. Synthetic navigation tests do not predict a complete 10,000-article export.

## 10. Recommendations

**Essential before a public performance or conformance claim.** Measure the real deployment with compression, caching and representative mobile traffic. Verify keyboard and screen reader behavior with multiple engines. Validate a compatible KaTeX and Markdown dependency upgrade with the complete corpus. Review the heading diagnostics and short pages against the supplied sources before adding any inferred metadata.

**Optional enhancements.** Profile full generation with a larger authored corpus, consider partitioning bibliography and search metadata if transfer or DOM measurements justify it, and add host-level performance budgets once a stable baseline is available.
