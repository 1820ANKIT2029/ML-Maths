# ML Reference

A static Next.js reference library built from [ML overview.txt](ML%20overview.txt). The source supplies 17 categories and 1,674 numbered entries. They can be browsed, searched and bookmarked before article bodies are available. The generated [navigation manifest](content/navigation.json) preserves the source order and identifies every entry.

## Imported revision notes

The [Types of learning conversation](https://chatgpt.com/share/6b33572b-6330-83ee-861b-9deb615a57fa) supplies the overview and five paradigms. The [supervised learning conversation](https://chatgpt.com/share/6b335633-7fd0-83ec-8bd9-0b317c52ea5a) supplies linear, instance-based, probabilistic, kernel, ensemble and classical neural network notes, plus the decision tree prerequisite. Shared notation, revision tables and practice prompts live on the family pages. Each draft links back to its source.

## Run locally

Use Node 22.18 or later with npm. Run these commands in the project root.

```sh
npm ci
npm run content
npm run dev
```

Open [the development site](http://localhost:3000). Restart the development command after editing content. Pagefind runs during the export. In development the search dialog can fall back to titles, tags and aliases.

## Verify a release

```sh
npm run content
npm run check
npm test
npm run test:fixture
npm run build
npm run e2e
npm run preview
```

Playwright defaults to installed Google Chrome. Set `PW_CHANNEL=chromium` and run `npx playwright install chromium` for bundled Chromium. The tests start their own server on port 4184. Preview the final output at [localhost port 4173](http://127.0.0.1:4173/). Use Ctrl or Command + K for search.

The build creates `out/` and verifies exported pages, internal links, anchors and search assets. Set `NEXT_PUBLIC_SITE_URL` to the deployment origin to emit the sitemap and canonical URLs. See [deployment](docs/deployment.md) for repository subpaths.

For an isolated rendering test run `npm run test:fixture`. It builds with test-only data and exercises the export under `/ML-Maths`. **Run npm run build again before publishing** to replace the test export with the actual library.

## Inspect a build

| Command | Result |
| --- | --- |
| `npm run content -- --fresh` | Recompile every trusted document, validate references and regenerate coverage |
| `npm run coverage` | Display counts by category and editorial status |
| `npm run check` | Run TypeScript and ESLint |
| `npm run build` | Compile content, export all routes, index Pagefind and verify the site |
| `npm run index` | Reindex the current export |
| `npm run verify` | Verify the export with the same origin and prefix used for the build |
| `npm run analyze` | Report export and index bytes, largest HTML files, script bundles and per-route script sizes |

Use `ML_PREVIEW_PORT` for a different browser test port and `PORT` for the standalone preview. Build and test commands share generated files. Run fixture and production builds sequentially.

See the [optimization report](docs/optimization-report.md) for measured changes and limitations.

## Maintenance

- [Architecture](docs/architecture.md)
- [Import and author articles](docs/content-authoring.md)
- [Content schema](docs/content-schema.md)
- [Mathematical notation](docs/mathematical-notation.md)
- [Design system](docs/design-system.md)
- [Deployment](docs/deployment.md)
- [Agent instructions](AGENTS.md)

Inspect `generated/coverage.json` after ingestion for the pending IDs. An entry with a draft has content but is still labeled as a draft. The counts measure publication coverage and browser viewing only.
