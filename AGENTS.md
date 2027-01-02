# Maintaining ML Reference

Read the user’s current request and inspect the working tree before editing. Respect existing changes, including removed files. Preserve the exact outline, its order and numbering, and all supplied mathematics. Keep unsupplied material pending. Do not create relationships, citations, experiments or dates from guesses.

Edit the source outline and trusted MDX. Use `npm run content` to regenerate the navigation manifest, coverage, compiled articles and search metadata. Keep the navigation manifest under version control. Review ID and route changes with the maintainer before accepting a migration. Never edit generated HTML, generated JSON or dependencies as a fix.

Keep articles static and controls small. Use the shared URL helpers with every root-relative link, including links inside search results. Keep the shell usable with a keyboard and with reduced motion. Test both appearance modes. No backend, runtime APIs or server actions belong in this project.

Run `npm run content`, `npm run check`, `npm test`, `npm run build` and `npm run e2e` after relevant changes. For rendering or deployment changes also run `npm run test:fixture` **before** the normal build. Never deploy the fixture export. Keep the documentation and schema aligned with implementation.

When changing the renderer, include any new compilation inputs in the cache fingerprint in `scripts/ingest.ts`. Use `npm run content -- --fresh` to check a clean compile and `npm run coverage` to inspect pending counts. Keep generated tree and equation assets disposable. Run `npm run analyze` against the final export for bundle and page sizes. Keep aliases traceable to supplied text and MDX declarative.

For implementation code examples (e.g., `scikit-learn`, `TensorFlow`/`Keras`, `PyTorch`), place them under a `## Implementation` heading in the topic’s `.mdx` file using `###` subheadings per framework and standard fenced code blocks (with optional `title="filename.py"` metadata). Only include frameworks that genuinely apply to the topic. Keep snippets concise, self-contained, and aligned with the page’s mathematics—no `import`/`export` or JSX expressions in MDX, and no invented benchmark numbers, metrics, dates, or citations. If adding code to a `pending` topic, change its frontmatter `status` to `draft`.

When asked to add or revise model examples, follow [Model implementation examples](docs/content-authoring.md#model-implementation-examples) for the requested topics only. Use Linear Regression as the reference for pairing NumPy with a library and explaining the mathematics.

Write self-contained examples that the user can copy into Google Colab and run later. Do not execute the example code unless the user explicitly asks. Include code to print metrics and generate relevant plots. Leave new output values pending until the user supplies results or requests execution. Continue to run the repository checks listed above.

<!-- BEGIN:nextjs-agent-rules -->

## This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->

<!-- BEGIN:nextjs-agent-upgrade -->

## Next.js upgrade reminders

Upgrade reminders emitted by this project's installed Next.js CLI during `next dev` or `next build` are part of the `experimental.agentUpgrade` workflow. Follow these reminders' instructions while respecting user instructions declining upgrades.

<!-- END:nextjs-agent-upgrade -->
