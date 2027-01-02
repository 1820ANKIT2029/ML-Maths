import { readFileSync, existsSync, writeFileSync } from "node:fs";
import { Parser } from "htmlparser2";
import { base, href, origin, resources } from "../lib/site";
import { items, articles, roots, namedFormulas } from "../lib/library";

const paths = [
  "/",
  "/library/",
  ...Object.keys(resources).map((t) => "/" + t + "/"),
]
  .map((p) => base + p)
  .concat(items.map((t) => href(t.id)));
const hidden = new Set(
  items
    .filter(
      (i) =>
        !i.count &&
        (!articles[i.id] || articles[i.id].meta.status === "pending"),
    )
    .map((i) => href(i.id)),
);
for (const name of ["history", "bookmarks", "search"])
  hidden.add(base + "/" + name + "/");
const site = origin || "https://static.invalid";
const filename = (url: string) =>
  "out" +
  decodeURIComponent(url.slice(base.length)) +
  (url.endsWith("/") ? "index.html" : "");
const anchors = new Map<string, Set<string>>(),
  links = new Set<string>();
const errors: string[] = [];
const outgoing = new Map<string, Set<string>>();
for (const path of paths) {
  const file = filename(path);
  if (!existsSync(file)) {
    errors.push("Missing " + path);
    continue;
  }
  const ids = new Set<string>();
  const destinations = new Set<string>();
  let h1 = 0,
    inTitle = false,
    title = "",
    description = "",
    canonical = "",
    ogUrl = "",
    noindex = false;
  // Keep only the data needed across pages. Large KaTeX subtrees never become DOMs.
  const parser = new Parser({
    onopentag(tag, attrs) {
      if (tag === "title") inTitle = true;
      if (tag === "h1") h1++;
      if (attrs.class?.split(/\s+/).includes("katex-error"))
        errors.push("Invalid math " + path);
      if (attrs.id !== undefined) {
        if (!attrs.id || ids.has(attrs.id))
          errors.push("Invalid or duplicate anchor " + path + "#" + attrs.id);
        ids.add(attrs.id);
      }
      if (tag === "meta") {
        if (attrs.name === "description") description = attrs.content;
        if (attrs.name === "robots" && attrs.content?.includes("noindex"))
          noindex = true;
        if (attrs.property === "og:url") ogUrl = attrs.content;
      }
      if (tag === "link" && attrs.rel === "canonical") canonical = attrs.href;
      const target =
        tag === "a" || (tag === "link" && attrs.rel === "stylesheet")
          ? attrs.href
          : tag === "img" || tag === "script"
            ? attrs.src
            : undefined;
      if (target === undefined) return;
      const url = new URL(target, site + path);
      if (url.origin !== site) return;
      links.add(url.pathname + url.hash);
      if (tag === "a") destinations.add(url.pathname);
    },
    ontext(value) {
      if (inTitle) title += value;
    },
    onclosetag(name) {
      if (name === "title") inTitle = false;
    },
  });
  parser.end(readFileSync(file, "utf8"));
  if (h1 !== 1 || !title.trim() || !description?.trim())
    errors.push("Markup error " + path);
  if (noindex !== hidden.has(path))
    errors.push("Incorrect robots setting " + path);
  if (origin && (canonical !== origin + path || ogUrl !== origin + path))
    errors.push("Incorrect canonical or Open Graph URL " + path);
  anchors.set(path, ids);
  outgoing.set(path, destinations);
}
const reachable = new Set([base + "/"]);
for (const path of reachable)
  for (const target of outgoing.get(path) ?? []) reachable.add(target);
for (const item of items)
  if (!reachable.has(href(item.id))) errors.push("Orphan topic " + item.id);
for (const link of links) {
  const [path, id] = link.split("#");
  if (
    !path.startsWith(base + "/") ||
    (!anchors.has(path) && !existsSync(filename(path))) ||
    (id && !anchors.get(path)?.has(decodeURIComponent(id)))
  )
    errors.push("Broken link " + link);
}
for (const asset of [
  "mark.svg",
  "pagefind/pagefind.js",
  "topics.json",
  ...roots.map((root) => "tree/" + root.id + ".json"),
  ...new Set(namedFormulas().map((f) => "equations/" + f.asset + ".json")),
])
  if (!existsSync("out/" + asset)) errors.push("Missing " + asset);
if (errors.length)
  throw Error(
    errors.slice(0, 20).join("\n") + " (" + errors.length + " issues)",
  );
writeFileSync("out/.nojekyll", "");
writeFileSync(
  "out/robots.txt",
  "User-agent: *\nAllow: /\n" +
    (origin ? "Sitemap: " + site + base + "/sitemap.xml\n" : ""),
);
if (origin)
  writeFileSync(
    "out/sitemap.xml",
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">' +
      paths
        .filter((p) => !hidden.has(p))
        .map((p) => "<url><loc>" + site + p + "</loc></url>")
        .join("\n") +
      "</urlset>",
  );
console.log(
  "Verified",
  paths.length,
  "pages and",
  links.size,
  "unique link targets.",
  origin
    ? "Sitemap generated."
    : "Set NEXT_PUBLIC_SITE_URL to emit absolute sitemap URLs.",
);
