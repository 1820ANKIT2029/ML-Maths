import { readFileSync, existsSync, writeFileSync } from "node:fs";
import { load } from "cheerio";
import { base, href, origin, resources } from "../lib/site";
import { items } from "../lib/library";

const paths = [
  "/",
  "/library/",
  ...Object.keys(resources).map((t) => "/" + t + "/"),
]
  .map((p) => base + p)
  .concat(items.map((t) => href(t.id)));
const site = origin || "https://static.invalid";
const filename = (url: string) =>
  "out" +
  decodeURIComponent(url.slice(base.length)) +
  (url.endsWith("/") ? "index.html" : "");
const anchors = new Map<string, Set<string>>(),
  links = new Set<string>();
const errors: string[] = [];
for (const path of paths) {
  const file = filename(path);
  if (!existsSync(file)) {
    errors.push("Missing " + path);
    continue;
  }
  const $ = load(readFileSync(file, "utf8"));
  if ($("h1").length !== 1 || !$("title").text() || $(".katex-error").length)
    errors.push("Markup error " + path);
  const ids = new Set<string>();
  $("[id]").each((_, el) => {
    const id = $(el).attr("id")!;
    if (ids.has(id)) errors.push("Duplicate anchor " + path + "#" + id);
    ids.add(id);
  });
  anchors.set(path, ids);
  $("a[href],img[src],script[src],link[rel=stylesheet]").each((_, el) => {
    const url = new URL(
      $(el).attr("href") || $(el).attr("src") || "",
      site + path,
    );
    if (url.origin === site) links.add(url.pathname + url.hash);
  });
}
for (const link of links) {
  const [path, id] = link.split("#");
  if (
    !path.startsWith(base + "/") ||
    (!anchors.has(path) && !existsSync(filename(path))) ||
    (id && !anchors.get(path)?.has(decodeURIComponent(id)))
  )
    errors.push("Broken link " + link);
}
for (const asset of ["pagefind/pagefind.js", "topics.json"])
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
      paths.map((p) => "<url><loc>" + site + p + "</loc></url>").join("\n") +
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
