import { readFileSync } from "node:fs";
import type { Node as SyntaxNode } from "estree";
import { evaluate } from "@mdx-js/mdx";
import * as runtime from "react/jsx-runtime";
import { renderToStaticMarkup } from "react-dom/server";
import { parse } from "yaml";
import { load } from "cheerio";
import { visit } from "unist-util-visit";
import gfm from "remark-gfm";
import math from "remark-math";
import slug from "rehype-slug";
import katex from "rehype-katex";
import { academic } from "../components/academic";
import { connections } from "./connections";
import { Check, Copy } from "lucide-react";
import { mathOptions } from "./math";
import { metaSchema, type Formula, type Meta } from "./schema";
import { href, base, type Item, type Heading } from "./site";

// MDX is repository-owned. Allow declarative plot data and literal TeX only.
function checkExpression(node: SyntaxNode): void {
  switch (node.type) {
    case "Program":
      node.body.forEach(checkExpression);
      return;
    case "ObjectExpression":
      node.properties.forEach(checkExpression);
      return;
    case "ArrayExpression":
      node.elements.forEach((element) => {
        if (element) checkExpression(element);
      });
      return;
    case "ExpressionStatement":
      checkExpression(node.expression);
      return;
    case "TemplateElement":
    case "Literal":
      return;
    case "Property":
      if (
        !node.computed &&
        node.kind === "init" &&
        !node.method &&
        !node.shorthand &&
        node.key.type === "Identifier" &&
        node.key.name !== "__proto__"
      )
        return checkExpression(node.value);
      break;
    case "UnaryExpression":
      if (
        node.operator === "-" &&
        node.argument.type === "Literal" &&
        typeof node.argument.value === "number"
      )
        return;
      break;
    case "CallExpression": {
      const { callee } = node;
      if (
        !node.arguments.length &&
        callee.type === "MemberExpression" &&
        !callee.computed &&
        callee.property.type === "Identifier" &&
        callee.property.name === "trim" &&
        callee.object.type === "TaggedTemplateExpression"
      )
        return checkExpression(callee.object);
      break;
    }
    case "TaggedTemplateExpression": {
      const { tag, quasi } = node;
      if (
        tag.type === "MemberExpression" &&
        !tag.computed &&
        tag.object.type === "Identifier" &&
        tag.object.name === "String" &&
        tag.property.type === "Identifier" &&
        tag.property.name === "raw" &&
        !quasi.expressions.length
      )
        return;
      break;
    }
    case "TemplateLiteral":
      if (!node.expressions.length) return;
      break;
  }
  throw Error("Unsupported MDX expression: " + node.type);
}
export type Article = {
  meta: Meta;
  html: string;
  headings: Heading[];
  repairedHeadings: string[];
  labs?: { kind: string; anchor: string }[];
  formulas: Formula[];
  anchors: string[];
  links: string[];
  readingMinutes?: number;
};
const languageLabels: Record<string, string> = {
  py: "Python",
  python: "Python",
  js: "JavaScript",
  javascript: "JavaScript",
  ts: "TypeScript",
  typescript: "TypeScript",
  tsx: "TSX",
  jsx: "JSX",
  sh: "Shell",
  bash: "Bash",
  shell: "Shell",
  zsh: "Shell",
  json: "JSON",
  yaml: "YAML",
  yml: "YAML",
  sql: "SQL",
  cpp: "C++",
  c: "C",
  rs: "Rust",
  rust: "Rust",
  go: "Go",
  r: "R",
  md: "Markdown",
  markdown: "Markdown",
  html: "HTML",
  css: "CSS",
  text: "Text",
  txt: "Text",
};
function parseCodeMeta(meta?: string): string | undefined {
  if (!meta) return undefined;
  const titled = meta.match(/(?:title|file|filename)=["']([^"']+)["']/i);
  if (titled) return titled[1].trim();
  const bare = meta.trim();
  if (bare && !bare.includes(" ") && /^[\w./-]+$/.test(bare)) return bare;
  return undefined;
}
function estimateReadingMinutes(text: string): number {
  const words = text.trim().split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.ceil(words / 220));
}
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
  for (const { id } of connections(meta))
    if (!items.has(id) || id === meta.id)
      throw Error("Invalid relationship " + id);
  const body = match[2].trim();
  // Imports are deliberately excluded so all compilation inputs are local and explicit.
  if ((meta.status === "pending") !== !body)
    throw Error(
      "Only pending records may have an empty body, and pending records must be empty",
    );
  const { default: Content } = await evaluate(body, {
    ...runtime,
    remarkPlugins: [
      gfm,
      math,
      () => (tree) => {
        visit(tree, (node) => {
          if (String(node.type) === "mdxjsEsm")
            throw Error("MDX module statements are unsupported");
          const element = node as {
            attributes?: { type: string; name?: string; value: unknown }[];
          };
          if (["mdxFlowExpression", "mdxTextExpression"].includes(node.type))
            throw Error("Standalone expressions are unsupported");
          for (const attr of element.attributes ?? []) {
            if (attr.type !== "mdxJsxAttribute")
              throw Error("Spread attributes are unsupported");
            if (
              /^(?:on|dangerouslySetInnerHTML$|srcDoc$)/i.test(attr.name ?? "")
            )
              throw Error("Unsupported active attribute: " + attr.name);
            if (typeof attr.value === "object" && attr.value !== null) {
              const expression = attr.value as {
                data?: { estree?: SyntaxNode };
              };
              if (!expression.data?.estree)
                throw Error("Missing expression tree");
              checkExpression(expression.data.estree);
            }
          }
        });
      },
    ],
    rehypePlugins: [
      slug,
      () => (tree) => {
        visit(
          tree,
          "element",
          (node: {
            tagName?: string;
            data?: { meta?: string };
            properties?: Record<string, unknown>;
          }) => {
            if (node.tagName === "code" && node.data?.meta) {
              node.properties = node.properties ?? {};
              node.properties["data-meta"] = node.data.meta;
            }
          },
        );
      },
      [katex, mathOptions],
      () => (_, file) => {
        const failure = file.messages.find(
          (message) => message.source === "rehype-katex",
        );
        if (failure) throw failure.cause ?? failure;
      },
    ],
  });
  const formulas: Formula[] = [];
  const components = academic(meta, formulas);
  const $ = load(
    renderToStaticMarkup(<Content components={components} />),
    null,
    false,
  );
  if ($("script,iframe,object,embed,base,form,style,link,meta").length)
    throw Error("Disallowed active markup in " + meta.id);
  $("a[href],img[src]").each((_, el) => {
    const attr = el.tagName === "a" ? "href" : "src";
    const url = $(el).attr(attr)!;
    if (
      !url.trim() ||
      url.startsWith("//") ||
      !["https:", "http:", "mailto:"].includes(
        new URL(url, "https://local.invalid").protocol,
      )
    )
      throw Error("Unsafe or empty URL in " + meta.id);
    if (attr === "src") {
      if (!$(el).attr("alt")?.trim())
        throw Error("Missing image alternative in " + meta.id);
      if (!$(el).closest(".diagram").length && url.startsWith("/"))
        $(el).attr(attr, base + url);
    }
  });
  if ($("h1,.katex-error").length)
    throw Error(
      "Invalid math or extra h1 in " +
        meta.title +
        " " +
        $(".katex-error").first().attr("title"),
    );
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
          $(
            '<button type="button" aria-label="Copy LaTeX" title="Copy LaTeX"></button>',
          )
            .attr("data-copy", $(el).find("annotation").text())
            .html(
              renderToStaticMarkup(
                <>
                  <Copy
                    size={15}
                    strokeWidth={1.75}
                    aria-hidden="true"
                    className="copy-icon"
                  />
                  <Check
                    size={15}
                    strokeWidth={2}
                    aria-hidden="true"
                    className="check-icon"
                  />
                </>,
              ),
            ),
        );
    }
  });
  let lastDepth = 1;
  const repairedHeadings: string[] = [];
  $("h2,h3,h4,h5,h6").each((_, el) => {
    const depth = Math.min(Number(el.tagName.slice(1)), lastDepth + 1);
    if (depth !== Number(el.tagName.slice(1))) {
      repairedHeadings.push(
        el.tagName + " → h" + depth + " #" + $(el).attr("id"),
      );
      el.tagName = "h" + depth;
    }
    lastDepth = depth;
    const id = $(el).attr("id");
    if (!id) throw Error("Missing heading id");
    if (!$(el).text().trim()) throw Error("Empty heading " + id);
    if (["topic-list", "connections", "main", "section-links"].includes(id))
      throw Error("Reserved heading id " + id);
    const label = $(el).clone();
    label.find(".katex").each((_, math) => {
      $(math).replaceWith(
        $(math)
          .find("annotation")
          .text()
          .replaceAll("\\varepsilon", "ε")
          .replaceAll("\\gamma", "γ"),
      );
    });
    headings.push({
      id,
      depth: Number(el.tagName.slice(1)),
      text: label.text(),
    });
  });
  for (const formula of formulas) {
    const equation = $('[id="eq-' + formula.id + '"]');
    if (!equation.length) throw Error("Missing equation " + formula.id);
    formula.html = equation.toString();
  }
  $("table").wrap(
    '<div class="scroll-table" tabindex="0" role="region" aria-label="Data table"></div>',
  );
  for (const el of $("pre > code").toArray()) {
    const rawLang =
      $(el)
        .attr("class")
        ?.match(/language-([\w+-]+)/)?.[1] || "text";
    const lang = rawLang.toLowerCase();
    const filename = parseCodeMeta($(el).attr("data-meta"));
    const code = $(el).text();
    const trimmed = code.replace(/\r?\n$/, "");
    const lineCount = trimmed ? trimmed.split(/\r?\n/).length : 0;
    const { codeToHtml } = await (highlighter ??= import("shiki"));
    let highlighted: string;
    try {
      highlighted = await codeToHtml(trimmed, {
        lang,
        themes: { light: "github-light", dark: "github-dark" },
        defaultColor: false,
      });
    } catch {
      highlighted = await codeToHtml(trimmed, {
        lang: "text",
        themes: { light: "github-light", dark: "github-dark" },
        defaultColor: false,
      });
    }
    const label = languageLabels[lang] ?? rawLang;
    const wrapper = $('<figure class="code-block"></figure>').attr(
      "data-lang",
      lang,
    );
    if (lineCount > 1) wrapper.attr("data-numbered", "true");
    const head = $(
      '<figcaption class="code-head" data-pagefind-ignore=""></figcaption>',
    );
    const metaBox = $('<span class="code-meta"></span>');
    metaBox.append($('<span class="code-lang"></span>').text(label));
    if (filename)
      metaBox.append($('<span class="code-file"></span>').text(filename));
    head.append(metaBox);
    head.append(
      $(
        '<button type="button" class="code-copy" aria-label="Copy code" data-copy-code="">Copy</button>',
      ),
    );
    wrapper.append(head);
    wrapper.append(
      $(highlighted).attr({
        tabindex: "0",
        role: "region",
        "aria-label": filename ?? label + " code",
      }),
    );
    $(el).parent().replaceWith(wrapper);
  }
  $("img").each((_, el) => {
    const src = $(el).attr("src");
    if (!src) throw Error("Missing image URL");
    if (src.startsWith(base + "/figures/") && src.endsWith(".svg")) {
      const file = src.slice(base.length + 1);
      if (!/^figures\/[a-zA-Z0-9_-]+\.svg$/.test(file))
        throw Error("Invalid diagram path " + file);
      const dimensions = readFileSync("public/" + file, "utf8").match(
        /viewBox="[^"]*?\s([\d.]+)\s([\d.]+)"/,
      );
      if (dimensions)
        $(el).attr({ width: dimensions[1], height: dimensions[2] });
    }
  });
  const labs = $("[data-lab]")
    .toArray()
    .map((el, i) => {
      const kind = $(el).attr("data-lab")!;
      const anchor = "interactive-lab-" + (i + 1);
      $(el).attr("id", anchor);
      return { kind, anchor };
    });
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
  $("h2,h3,h4,h5,h6").each((_, el) => {
    $(el).attr("tabindex", "-1");
  });
  $("button[data-copy],button[data-copy-code],[data-chart]").attr(
    "data-pagefind-ignore",
    "",
  );
  $(".katex-html, .katex-mathml math > semantics > :not(annotation)").attr(
    "data-pagefind-ignore",
    "",
  );
  const proseClone = $.root().clone();
  proseClone
    .find(".katex-mathml, .code-head, button, [data-chart], script, style")
    .remove();
  const readingMinutes = estimateReadingMinutes(proseClone.text());
  return {
    meta,
    html: $.html(),
    formulas,
    headings,
    repairedHeadings,
    ...(labs.length ? { labs } : {}),
    anchors,
    links,
    readingMinutes,
  };
}
export function validateLinks(records: Record<string, Article>, items: Item[]) {
  const paths = new Map(items.map((i) => [href(i.id), i.id]));
  for (const [id, article] of Object.entries(records))
    for (const link of article.links) {
      const url = new URL(link, "https://local.invalid" + href(id));
      if (url.origin !== "https://local.invalid") continue;
      const path = url.pathname,
        hash = url.hash.slice(1);
      if (path === base + "/library/") continue;
      if (path && !path.startsWith(base + "/library/")) continue;
      const target = path ? paths.get(path) : id;
      if (
        !target ||
        (hash && !records[target]?.anchors.includes(decodeURIComponent(hash)))
      )
        throw Error("Broken reference in " + id + " to " + link);
    }
}
