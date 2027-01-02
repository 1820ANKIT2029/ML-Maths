# Content schema

The optional `lines` boolean in `Experiment` data connects each series in supplied order on shared axes. The series selector highlights a curve and selects its data table. Omit it for independent scatter plots.

The runtime contract for front matter is the strict Zod object in `lib/schema.ts`. Unsupported keys fail ingestion.

| Field | Value |
| --- | --- |
| id | Required full dot-separated manifest ID |
| title | Required exact source title |
| description | Required nonempty supplied description |
| status | Required `pending`, `draft`, `complete` or `under revision` |
| slug, parent | Optional final ID segment and full parent ID. Supplied values must match the outline |
| tags, aliases | Arrays of searchable strings. Include supplied mathematical terminology and acronyms |
| prerequisites, related | Arrays of other topic IDs |
| relationships | Array of objects containing `type` and target `id` |
| references | Array with local `id`, supplied `label` and optional HTTP(S) `url` |
| collections | Any of `glossary`, `algorithms`, `derivations`, `experiments`, `projects` in an array |
| comparison | Mapping of shared property labels to supplied string values |
| updated | Optional ISO calendar date, YYYY-MM-DD |
| difficulty | Optional nonempty string |

The relationship types are `prerequisite`, `related`, `generalization`, `special case`, `alternative method`, `mathematical foundation`, `used by` and `derived from`. Direction runs from the article toward the named target. Self-links and missing targets fail validation.

Use the same comparison keys across models. Typical dimensions include mathematical formulation, objective, assumptions, loss, regularization, optimization, convexity, model family, training complexity, inference complexity, interpretability, advantages and limitations. Only supplied dimensions appear. An absent value in an otherwise present row displays “Not supplied”.

A missing file produces a pending entry. An explicit pending record may supply metadata but must have an empty body. All other statuses require a body. The registry accepts only one article per ID. No date or author is inferred from the filesystem.

Repeated list entries, repeated reference IDs and duplicate typed relationships fail validation. The prerequisite graph must be acyclic. Use different aliases for genuinely different search terms and verify their source in the article. See `generated/coverage.json` for category totals and status counts after ingestion.

The coverage field `pending` includes explicit pending entries and missing records. `missingFiles` lists only IDs with no MDX record. The optional `--require-files` ingestion flag fails on these IDs. `repairedHeadings` records each skipped heading level normalized during rendering, with the article ID and anchor for editorial review. Empty headings, extra H1s, reserved IDs and duplicate anchors fail compilation. The renderer reserves `main`, `section-links`, `topic-list` and `connections`.
