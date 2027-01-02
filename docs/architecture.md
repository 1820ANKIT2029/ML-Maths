# Architecture

## Directory map

| Path | Responsibility |
| --- | --- |
| `app/` | Static routes, layout, metadata, recovery views and global styles |
| `components/` | Server-rendered study views, browser controls and mathematical components |
| `lib/` | Outline parser, schemas, relationship traversal, compilers, browser storage and search |
| `content/` | Trusted MDX, the authored roadmap and tracked navigation contract |
| `public/` | Supplied diagrams and generated, fetchable tree, topic and equation files |
| `generated/` | Disposable compilation cache, per-topic bodies, catalogs and diagnostics |
| `scripts/` | Ingestion, export verification, preview and performance measurements |
| `tests/` | Unit cases, isolated renderer fixture and browser suites |
| `out/` | One complete static build, including Pagefind and hosting files |

## Source and identity

The first line of `ML overview.txt` identifies the outline. Unnumbered lines introduce categories. Three spaces add one level of nesting to numbered entries. The standalone anomaly detection sentence is a note on its preceding heading. The first three ML pipeline entries keep their full explanations in the title. The parser retains the original numbers even where a sequence begins at 6.

`lib/outline.ts` builds a preorder array. A node holds its title, number, parent ID, ID, descendant count and optional note. A segment comes from lowercase ASCII letters and digits separated by hyphens, truncated at 64 characters. Dots join segments into IDs. Slashes join them into URLs under `/library/`. The generated manifest guards published IDs, while source order drives sequential navigation. Repeated names under separate parents remain distinct.

## Build stages

1. `scripts/ingest.ts` parses the outline and checks the previous manifest. It discovers local MDX recursively and validates YAML against `lib/schema.ts`.
2. `lib/compile.tsx` evaluates trusted MDX in Node. Remark adds math and GFM. Rehype adds heading anchors and KaTeX. React renders the academic components to HTML. Cheerio records headings, anchors and links. Shiki runs on fenced code blocks. Cross-references are checked after all records load.
3. Ingestion writes `content/navigation.json`, `generated/articles.json`, `generated/coverage.json`, `generated/formulas.json`, `generated/roadmap.json` and `public/topics.json`. Only the navigation contract belongs in version control. Unchanged article bodies and equation batches keep their existing files.
4. `lib/library.ts` loads the registry for Server Components. Next generates every catch-all path and each tool route using static params. Article markup stays static. Client controls handle the explorer, reading data, search and interactive views. The explorer loads a category branch from `public/tree/` on expansion. Search and reading lists use the complete topic catalog on demand.
5. Pagefind indexes only marked topic regions. The query UI merges title and alias matches with Pagefind excerpts and section links. The browser requests fragments on demand. The final verifier reads the exported HTML, checks targets and writes hosting files.

## Boundaries

The library does not discover scientific relationships automatically. The graph explores one topic’s incoming and outgoing metadata at a time. Formula and comparison views derive from validated article records. Article content can be added without changing routes. The plot component is imported when a figure approaches the viewport.

The shell renders primary links up front. It imports the Radix menu, dialogs and finder on demand. The desktop tree waits for a visible desktop layout. Opening the phone drawer loads the current branch. Six lab families are separate asynchronous chunks. A calculator loads only the family it uses. KaTeX styles belong to the topic and tool routes. The homepage and category index do not need mathematical fonts or layout rules.

The contents rail uses measured heading offsets and a binary search while scrolling. Its revision filter uses existing section titles. Implementation tabs enhance a sequence of matching third-level framework headings under Implementation. The same source stays accessible as plain HTML without scripting. Search, article links and bookmarks use the same IDs.

Browser storage holds a theme and per-base-path reading data and expanded IDs. A history entry records the most recent visit per topic. When leaving an authored article, the reader stores the furthest recorded viewport position as a percentage. Bookmarks and history can be backed up in the history view. No personal data is uploaded.

## Ingestion and static delivery

The local `generated/cache/` stores rendered records keyed by source, outline, site settings, compiler inputs, lockfile, Node version and diagram hashes. Ingestion rechecks cross-document links and prerequisite cycles on every run. Use `npm run content -- --fresh` for a cache-independent compilation. Include new render dependencies in the version hash.

The metadata registry carries headings and front matter. Server Components read the individual HTML body from `generated/bodies/` during export. The formulas tool renders twelve results initially and filters the full metadata list. It fetches additional same-origin static equation fragments in content-addressed batches of up to twelve per source. Keep these files together with the HTML from the same export.

Pagefind retains outline titles for pending entries. Pending leaves and personal or search pages carry noindex metadata and stay out of the sitemap. The client ranks exact normalized titles and aliases ahead of prefixes and partial matches, then merges result URLs with section excerpts. Aliases come from front matter and parenthesized title text.

When no title or keyword matches, a normalized query of 4–80 characters can suggest a full title or keyword one edit away. The category constraint applies to Pagefind and local results. Difficulty options come only from supplied metadata and filter loaded results. Full-text search fetches result fragments in batches. The catalog is independent of Pagefind and can be retried after a failed request.

The export verifier uses the event interface of htmlparser2, already in the lockfile through Cheerio. It retains anchors, internal destinations and page metadata without constructing a DOM per route. It traverses links from the homepage to detect orphaned topics and checks absolute canonical and Open Graph URLs when an origin is set. Run the fixture before a release build to cover a prefixed origin.
