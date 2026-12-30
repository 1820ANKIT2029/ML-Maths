# Maintaining ML Reference

Read the user’s current request and inspect the working tree before editing. Respect existing changes, including removed files. Preserve the exact outline, its order and numbering, and all supplied mathematics. Keep unsupplied material pending. Do not create relationships, citations, experiments or dates from guesses.

Edit the source outline and trusted MDX. Use `npm run content` to regenerate the navigation manifest, coverage, compiled articles and search metadata. Keep the navigation manifest under version control. Review ID and route changes with the maintainer before accepting a migration. Never edit generated HTML, generated JSON or dependencies as a fix.

Keep articles static and controls small. Use the shared URL helpers with every root-relative link, including links inside search results. Keep the shell usable with a keyboard and with reduced motion. Test both appearance modes. No backend, runtime APIs or server actions belong in this project.

Run `npm run content`, `npm run check`, `npm test`, `npm run build` and `npm run e2e` after relevant changes. For rendering or deployment changes also run `npm run test:fixture` **before** the normal build. Never deploy the fixture export. Keep the documentation and schema aligned with implementation.

When changing the renderer, include any new compilation inputs in the cache fingerprint in `scripts/ingest.ts`. Use `npm run content -- --fresh` to check a clean compile and `npm run coverage` to inspect pending counts. Keep generated tree and equation assets disposable. Run `npm run analyze` against the final export for bundle and page sizes. Keep aliases traceable to supplied text and MDX declarative.

For implementation code examples (e.g., `scikit-learn`, `TensorFlow`/`Keras`, `PyTorch`), place them under a `## Implementation` heading in the topic’s `.mdx` file using `###` subheadings per framework and standard fenced code blocks (with optional `title="filename.py"` metadata). Only include frameworks that genuinely apply to the topic. Keep snippets concise, self-contained, and aligned with the page’s mathematics—no `import`/`export` or JSX expressions in MDX, and no invented benchmark numbers, metrics, dates, or citations. If adding code to a `pending` topic, change its frontmatter `status` to `draft`.
