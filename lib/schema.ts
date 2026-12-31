import { z } from "zod";
const text = z.string().trim().min(1);
const list = z
  .array(text)
  .refine((values) => new Set(values).size === values.length, "Duplicate value")
  .default([]);
export const relations = [
  "prerequisite",
  "related",
  "generalization",
  "special case",
  "alternative method",
  "mathematical foundation",
  "used by",
  "derived from",
] as const;
export const metaSchema = z
  .object({
    id: text,
    title: text,
    slug: text.optional(),
    parent: text.optional(),
    description: text,
    tags: list,
    aliases: list,
    prerequisites: list,
    related: list,
    status: z.enum(["draft", "complete", "under revision", "pending"]),
    updated: z.iso.date().optional(),
    difficulty: text.optional(),
    relationships: z
      .array(z.object({ type: z.enum(relations), id: text }).strict())
      .default([]),
    references: z
      .array(
        z
          .object({
            id: text.regex(/^[\w-]+$/),
            label: text,
            url: z.httpUrl().optional(),
          })
          .strict(),
      )
      .default([]),
    comparison: z.record(text, text).optional(),
    collections: z
      .array(
        z.enum([
          "glossary",
          "algorithms",
          "derivations",
          "experiments",
          "projects",
        ]),
      )
      .default([]),
  })
  .strict()
  .superRefine((meta, ctx) => {
    const keys = [
      ...meta.related.map((id) => "related:" + id),
      ...meta.prerequisites.map((id) => "prerequisite:" + id),
      ...meta.relationships.map((r) => r.type + ":" + r.id),
    ];
    for (const [label, values] of [
      ["relationship", keys],
      ["reference", meta.references.map((r) => r.id)],
      ["collection", meta.collections],
    ] as const)
      if (new Set(values).size !== values.length)
        ctx.addIssue({
          code: "custom",
          message: "Duplicate " + label + " in " + meta.id,
        });
  });
export const chartSchema = z.object({
  lines: z.boolean().optional(),
  title: text,
  description: text,
  x: text,
  y: text,
  series: z
    .array(
      z.object({
        label: text,
        points: z.array(z.tuple([z.number(), z.number()])).min(1),
      }),
    )
    .min(1),
});
export type Meta = z.infer<typeof metaSchema>;
export type Formula = {
  id: string;
  name: string;
  tex: string;
  model?: string;
  symbols?: string;
  conditions?: string;
  html: string;
  topic: string;
};
export type IndexedFormula = Omit<Formula, "html"> & { asset: string };
