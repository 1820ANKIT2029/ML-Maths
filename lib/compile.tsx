import { evaluate } from "@mdx-js/mdx";
import * as runtime from "react/jsx-runtime";
import { renderToStaticMarkup } from "react-dom/server";
import { parse } from "yaml";
import { load } from "cheerio";
import gfm from "remark-gfm";
import math from "remark-math";
import slug from "rehype-slug";
import katex from "rehype-katex";
import { renderToString } from "katex";
import { visit } from "unist-util-visit";
import type { Root } from "mdast";
import { academic } from "../components/academic";
import { mathOptions } from "./math";
import { metaSchema, type Formula, type Meta } from "./schema";
import { href, base, type Item, type Heading } from "./site";

function checkMath() {
  return (tree: Root) =>
    visit(tree, (node) => {
      if (node.type === "math" || node.type === "inlineMath")
        renderToString(node.value, {
          ...mathOptions,
          displayMode: node.type === "math",
        });
    });
}
export type Article = {
  meta: Meta;
  html: string;
  headings: Heading[];
  formulas: Formula[];
  anchors: string[];
  links: string[];
};
let highlighter: Promise<typeof import("shiki")> | undefined;
export async function compile(
  raw: string,
  items: Map<string, Item>,
): Promise<Article> {
  const match = raw
    .replace(/^\uFEFF/, "")
    .match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n([\s\S]*)$/);
  if (!match) throw Error("Expected YAML front matter");
  const meta = metaSchema.parse(parse(match[1]));
  const topic = items.get(meta.id);
  if (
    !topic ||
    topic.title !== meta.title ||
    (meta.slug && meta.slug !== meta.id.split(".").at(-1)) ||
    (meta.parent !== undefined && meta.parent !== topic.parent)
  )
    throw Error("Unknown topic or metadata mismatch: " + meta.id);
  for (const id of [
    ...meta.related,
    ...meta.prerequisites,
    ...meta.relationships.map((r) => r.id),
  ])
    if (!items.has(id) || id === meta.id)
      throw Error("Invalid relationship " + id);
  const body = match[2].trim();
  if ((meta.status === "pending") !== !body)
    throw Error(
      "Only pending records may have an empty body, and pending records must be empty",
    );
  const { default: Content } = await evaluate(body, {
    ...runtime,
    remarkPlugins: [gfm, math, checkMath],
    rehypePlugins: [slug, [katex, mathOptions]],
  });
  const formulas: Formula[] = [];
  const components = academic(meta, formulas);
  const $ = load(
    renderToStaticMarkup(<Content components={components} />),
    null,
    false,
  );
  if ($("h1,.katex-error").length)
    throw Error("Invalid math or extra h1 in " + meta.title);
  if (meta.references.length && !$('[id^="ref-"]').length)
    $.root().append(
      renderToStaticMarkup(
        <>
          <h2 id="references">References</h2>
          <components.Bibliography />
        </>,
      ),
    );
  const headings: Heading[] = [];
  $(".katex-display").each((_, el) => {
    if (!$(el).closest(".equation").length) {
      $(el).wrap(
        '<div class="equation"><div tabindex="0" role="region" aria-label="Equation"></div></div>',
      );
      $(el)
        .parent()
        .after(
          $('<button type="button" class="btn">Copy LaTeX</button>').attr(
            "data-copy",
            $(el).find("annotation").text(),
          ),
        );
    }
  });
  $("h2,h3,h4,h5,h6").each((_, el) => {
    const id = $(el).attr("id");
    if (!id) throw Error("Missing heading id");
    const label = $(el).clone();
    label.find(".katex").each((_, math) => {
      $(math).replaceWith(
        label.find(math).find("annotation").text().replace("\\gamma", "γ"),
      );
    });
    headings.push({
      id,
      depth: Number(el.tagName.slice(1)),
      text: label.text(),
    });
  });
  $("table").wrap(
    '<div class="scroll-table" tabindex="0" role="region" aria-label="Data table"></div>',
  );
  for (const el of $("pre > code").toArray()) {
    const lang =
      $(el)
        .attr("class")
        ?.match(/language-([\w+-]+)/)?.[1] || "text";
    const { codeToHtml } = await (highlighter ??= import("shiki"));
    $(el)
      .parent()
      .replaceWith(
        await codeToHtml($(el).text(), { lang, theme: "github-dark" }),
      );
  }
  const anchors = $("[id]")
    .toArray()
    .map((el) => $(el).attr("id")!);
  for (const ref of meta.references)
    if (!anchors.includes("ref-" + ref.id))
      throw Error("Missing bibliography entry " + ref.id);
  if (new Set(anchors).size !== anchors.length)
    throw Error("Duplicate anchor in " + meta.title);
  const links = $("a[href]")
    .toArray()
    .map((el) => $(el).attr("href")!);
  return { meta, html: $.html(), formulas, headings, anchors, links };
}
export function validateLinks(records: Record<string, Article>, items: Item[]) {
  const paths = new Map(items.map((i) => [href(i.id), i.id]));
  for (const [id, article] of Object.entries(records))
    for (const link of article.links) {
      const [path, hash] = link.split("#");
      if (path && !path.startsWith(base + "/library/")) continue;
      const target = path ? paths.get(path) : id;
      if (
        !target ||
        (hash && !records[target]?.anchors.includes(decodeURIComponent(hash)))
      )
        throw Error("Broken reference in " + id + " to " + link);
    }
}
