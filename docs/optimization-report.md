# Static reference library optimization

## Findings and changes

| Priority | Cause and effect | Change |
| --- | --- | --- |
| High | Four assumptions from the supplied dimensionality reduction table were associated with other models, including two unsupported comparison fields. | Matched Factor Analysis, ICA, NMF and Random Projection to their source rows and removed the misplaced assumption fields on Incremental and Randomized PCA. |
| High | The formula tool embedded all 499 KaTeX fragments in HTML and hydration data. | Render twelve results initially, filter the full metadata set and request additional static fragments on demand. Source pages retain complete equations, MathML, anchors and copy controls. |
| High | Strict math failures could become red fallback markup. Trusted MDX previously accepted executable expressions. | Fail on renderer diagnostics, restrict expressions to declarative examples and literal TeX, enforce expansion limits, check image alternatives and reject active markup. Build inputs still require review. |
| Medium | Each visitor downloaded the full topic catalog and build workers parsed a registry containing all article bodies. | Load individual tree branches, read static markup per route, cache article compilation, and validate global references on every run. |
| Medium | Duplicate math text inflated search. Exact acronym matches competed with substring hits. | Ignore duplicate glyphs and interface controls in Pagefind, normalize Unicode and punctuation, rank exact matches, and add source-backed aliases. Static titles still work when full text fails. |
| Medium | Scrolling repeatedly measured every section. Smaller screens lost the contents list. | Recalculate offsets on resize, use binary search on scroll and expose a compact keyboard-operated contents list. Limit prose width, preserve local math scrolling and reserve more space for labs. |
| Medium | Pending leaves could compete with articles in web search. Reading backups lacked full shape checks. | Exclude pending leaves and private tools from the sitemap and mark them noindex. Validate imported IDs, lists, progress and size. |
| Low | The home surface duplicated geometry in static markup. The preview requested a missing icon. | Reduce mesh density and supply the existing brand mark under the hosting prefix. |

## Method

Windows, Node 22.18, installed Chrome 159, Next static export with four workers. Build time includes ingestion, bundling, prerendering, Pagefind and verification. Single wall-clock samples use an existing Next cache. Cache state, file-system contention and machine load affect timings. A separate full compilation of 92 documents took 19.50 s. Warm ingestion reused all 92. Run `npm run analyze` after building for file sizes and the largest bundles. It counts unique script tags per page, including preload or asynchronous references, and estimates gzip per file. Browser figures below count JS resources actually loaded.

The browser comparison used fresh Playwright contexts at 1440 × 960, local export bytes served by request interception, no network or CPU throttle. Observations end at network idle. Each cell gives baseline → optimized. Load is the navigation load event in milliseconds. LCP is the last observed largest paint in milliseconds. CLS sums layout shifts without recent input over the short observation. Timing differences in a single run are directional. No field data or INP sample was collected.

| Page | Loaded JS bytes | HTML bytes | Load ms | LCP ms | CLS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Home | 603042 → 605469 | 237085 → 99464 | 135 → 179 | 332 → 192 | 0.0000 → 0.0002 |
| Unsupervised learning | 603079 → 606177 | 45437 → 45098 | 145 → 125 | 128 → 100 | 0.0200 → 0.0200 |
| Supervised learning | 603079 → 606177 | 137138 → 138948 | 232 → 200 | 212 → 172 | 0.0194 → 0.0224 |
| Nonlinear manifold methods | 603079 → 606177 | 1070160 → 1090130 | 458 → 386 | 360 → 352 | 0.0577 → 0.0578 |
| Ensemble methods | 603079 → 606177 | 253166 → 256634 | 311 → 289 | 260 → 208 | 0.1245 → 0.0708 |
| Search | 611012 → 615644 | 33974 → 33973 | 173 → 105 | 132 → 72 | 0.0008 → 0.0008 |
| Formula reference | 611012 → 615644 | 7353775 → 455034 | 1852 → 204 | 652 → 176 | 0.0005 → 0.0009 |

The final isolated sample followed completion of Playwright tests. During a concurrent run the longest page took 1,169 ms to load. The original homepage downloaded 273,408 bytes of topic JSON and the optimized home requested none. The category overview now loads 9,887 bytes of branch data. Search still needs the full catalog, which grew to 274,977 bytes. Formula DOM nodes dropped from 73,325 to 2,017. Initial JS increased by 2,427 to 4,632 bytes across these routes. The largest math chapter still carries 1.09 MB of HTML because all supplied derivations remain statically available.

| Build measure | Baseline | Final |
| --- | ---: | ---: |
| Production command, seconds | 60.62 | 74.52 |
| Export bytes | 164,111,773 | 152,035,723 |
| Pagefind bytes | 1,447,848 | 1,315,580 |
| Exported index.html files | 1,707 | 1,707 |
| Public routes verified | 1,705 | 1,705 |
| Broken internal targets | 0 | 0 |
| Content validation failures | 0 | 0 |

An earlier optimized run took 56.03 s. The final build took longer than baseline. Full route generation and HTML verification remain material costs. Pagefind indexed all 1,691 outline entries. The production verifier checked 5,294 distinct internal destinations plus generated branches and formula files. External citation destinations were outside the link check. The outline, route IDs and order are unchanged. The 92 supplied drafts leave 1,599 records pending.

## Mobile lab and remaining work

Lighthouse 12.8.2 default simulated mobile navigation against the local production homepage gave **79 performance, 100 accessibility, 100 best practices and 100 SEO**. LCP was 5.4 s, CLS 0 and total blocking time 70 ms. A pre-change Lighthouse score was unavailable. The mobile performance and LCP targets remain open. The static preview serves uncompressed responses without long cache lifetimes. The heading was the largest paint in the diagnostic run. Check compression and immutable caching on the chosen host, then profile unused framework JavaScript and blocking styles before changing the shell. No hosted performance or real-user data was available.

The production npm audit reported four low-severity findings through one [KaTeX advisory](https://github.com/advisories/GHSA-238p-pmpm-9mq7). The suggested automatic fix requires a breaking change. Test the renderer and its Markdown integrations together before upgrading. Keep trust disabled and review incoming MDX. Formula filtering requires JavaScript beyond the first batch. Every source equation remains accessible on its article.

## Release checks

- Strict type checking, ESLint and all 12 unit cases passed. Fresh ingestion compiled 92 records and 499 named equations.
- The prefixed fixture passed seven applicable Chrome tests. Five corpus-specific tests were skipped for the isolated fixture. The normal production build followed it and passed all 11 browser tests on the local preview. The default port was unavailable, so tests used port 54173.
- Tests exercise light and dark appearance, mobile layout, reduced motion, keyboard navigation, selected axe audits, personal reading state, Pagefind, offline title and alias matching, equation anchors, formula batching and the supplied labs.
- Production output is in `out/`. The subpath fixture exercised an absolute origin. The local root export uses the default origin-free mode. Set the real public origin and prefix in the deployment build for canonical metadata and the absolute sitemap.
