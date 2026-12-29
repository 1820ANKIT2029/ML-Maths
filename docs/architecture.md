# Architecture

## Source and identity

The first line of `ML overview.txt` identifies the outline. Unnumbered lines introduce categories. Three spaces add one level of nesting to numbered entries. The standalone anomaly detection sentence is a note on its preceding heading. The first three ML pipeline entries keep their full explanations in the title. The parser retains the original numbers even where a sequence begins at 6.

`lib/outline.ts` builds a preorder array. A node holds its title, number, parent ID, ID, descendant count and optional note. A segment comes from lowercase ASCII letters and digits separated by hyphens, truncated at 64 characters. Dots join segments into IDs. Slashes join them into URLs under `/library/`. The generated manifest guards published IDs, while source order drives sequential navigation. Repeated names under separate parents remain distinct.

## Build stages

1. `scripts/ingest.ts` parses the outline and checks the previous manifest. It discovers local MDX recursively and validates YAML against `lib/schema.ts`.
2. `lib/compile.tsx` evaluates trusted MDX in Node. Remark adds math and GFM. Rehype adds heading anchors and KaTeX. React renders the academic components to HTML. Cheerio records headings, anchors and links. Shiki runs on fenced code blocks. Cross-references are checked after all records load.
3. Ingestion writes `content/navigation.json`, `generated/articles.json`, `generated/coverage.json` and `public/topics.json`. The first file is the versioned navigation contract. The others are disposable.
4. `lib/library.ts` loads the registry for Server Components. Next generates every catch-all path and each tool route using static params. Article markup stays static. Client controls handle the explorer, reading data, search and interactive views. A shared catalog request supplies the complete tree without embedding it in every page.
5. Pagefind indexes only marked topic regions. The query UI merges title and alias matches with Pagefind excerpts and section links. The browser requests fragments on demand. The final verifier reads the exported HTML, checks targets and writes hosting files.

## Boundaries

The library does not discover scientific relationships automatically. The graph explores one topic’s incoming and outgoing metadata at a time. Formula and comparison views derive from validated article records. Article content can be added without changing routes. The plot component is imported when a figure approaches the viewport.

Browser storage holds a theme and per-base-path reading data and expanded IDs. A history entry records the most recent visit per topic. When leaving an authored article, the reader stores the furthest recorded viewport position as a percentage. Bookmarks and history can be backed up in the history view. No personal data is uploaded.
