# ML Reference

A static Next.js reference library built from [ML overview.txt](ML%20overview.txt). The source supplies 17 categories and 1,674 numbered entries. The generated [navigation manifest](content/navigation.json) preserves the source order and identifies every entry.

Use the roadmap for a study sequence and saved level status. Browse the category index or search with Ctrl/Command + K for a specific topic. On an article, choose **Revision sections** to narrow the table of contents to available definitions, intuition, practice and review material. The article stays intact. Save topics to bookmarks to build a personal revision list.

## Learning roadmap

The home page and tools menu link to `/roadmap/`. The [shared learning roadmap](https://chatgpt.com/share/6b38b127-7520-83ee-a0b6-91c5b0633483) supplies 17 levels, ten career paths, a self-assessment and an optional 18-month schedule. Each level stores its status in the current browser.

Edit [the guide](content/roadmap.md) using second-level headings in the form `Level N — Title | Duration` and third-level headings within a level. Keep the level numbers stable for saved progress and deep links. [Roadmap](components/Roadmap.tsx) maps paths and reading links to the existing library. The content command compiles the guide as Markdown with KaTeX separately from numbered topics.

## Laboratory and Research Hub

The [Laboratory and Research Hub](components/StudyHubs.tsx) are available from the home page, roadmap and More menu. At `/laboratory/`, search by topic, category or control label. The playground reuses the same interactive examples as the articles. Switching examples resets the controls. During ingestion, each MDX `Lab` receives a numbered anchor within its article and a catalog entry with its control kind and anchor.

The `/research/` page links to paper lists, research questions, experiments and ablations using existing article headings. The notebook saves one draft in browser storage and exports it as Markdown. Download the draft before replacing it or clearing browser data. No notes are sent to a server.

## Imported revision notes

The [Types of learning conversation](https://chatgpt.com/share/6b33572b-6330-83ee-861b-9deb615a57fa) supplies the overview and five paradigms. The [supervised learning conversation](https://chatgpt.com/share/6b335633-7fd0-83ec-8bd9-0b317c52ea5a) supplies linear, instance-based, probabilistic, kernel, ensemble and classical neural network notes, plus the decision tree prerequisite. Shared notation, revision tables and practice prompts live on the family pages. The notes link back to their sources.

The deep learning articles include worked examples, derivations and practice problems from four shared conversations.

- [Deep Learning Revision Notes](https://chatgpt.com/share/6b34b024-9304-83e8-9d67-5794b9d215f7) covers core building blocks, convolutional architectures and recurrent networks.
- [Attention and Transformers](https://chatgpt.com/share/6b34b02d-bc3c-83e8-9dd3-8ecc98a3e468) covers attention mechanisms, positional encoding, transformer blocks and encoder-decoder models.
- [Graph neural networks and sequence models](https://chatgpt.com/share/6b34b034-8800-83ec-9ef3-8b32ef9907f6) covers graph networks, state space models and training strategies.
- [Autoencoders and generative architectures](https://chatgpt.com/share/6b34b03b-7d18-83ee-b73a-2efec44cc7e5) covers reconstruction, latent representations, normalizing flows and autoregressive generation.

The [Time Series and Forecasting conversation](https://chatgpt.com/share/6b34b0ba-5888-83ee-81e4-120738f304d6) covers classical, machine learning, deep learning and probabilistic forecasts, anomaly detection, decomposition and preprocessing. Each of the six family pages includes practice problems with expandable solutions.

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
| `npm run content -- --require-files` | Require one MDX record per entry when checking a fully populated release |
| `npm run coverage` | Display counts by category and editorial status |
| `npm run check` | Run TypeScript and ESLint |
| `npm run build` | Compile content, export all routes, index Pagefind and verify the site |
| `npm run index` | Reindex the current export |
| `npm run verify` | Verify the export with the same origin and prefix used for the build |
| `npm run analyze` | Report export and index bytes, largest HTML files, script bundles and per-route script sizes |
| `npm run measure` | Sample unthrottled Chrome page loads directly from the local export |
| `npm run scale` | Exercise outline, route creation and local search at 100, 1,000 and 10,000 synthetic topics |

Use `ML_PREVIEW_PORT` for a different browser test port and `PORT` for the standalone preview. Build and test commands share generated files. Run fixture and production builds sequentially.

See the [production audit](docs/production-audit.md) and [verification report](docs/production-report.md) for the current measurements and limitations. The [earlier report](docs/optimization-report.md) describes a smaller collection.

## Maintenance

- [Architecture](docs/architecture.md)
- [Import and author articles](docs/content-authoring.md)
- [Reusable topic template](docs/topic-template.md)
- [Content schema](docs/content-schema.md)
- [Mathematical notation](docs/mathematical-notation.md)
- [Design system](docs/design-system.md)
- [Deployment](docs/deployment.md)
- [Agent instructions](AGENTS.md)

Inspect `generated/coverage.json` after ingestion for the pending IDs. The status counts distinguish articles with outstanding issues (`draft`) from articles that passed the content review (`complete`). Each status applies to the individual page, including section overviews. The counts measure publication coverage and browser viewing only.
