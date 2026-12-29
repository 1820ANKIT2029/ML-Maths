import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { gzipSync } from "node:zlib";

const bytes = (path) => statSync(path).size;
const files = readdirSync("out", { recursive: true, withFileTypes: true })
  .filter((entry) => entry.isFile())
  .map((entry) => join(entry.parentPath, entry.name));
const total = (paths) => paths.reduce((sum, path) => sum + bytes(path), 0);
const routes = files.filter((path) => path.endsWith("index.html"));
const bundles = new Map();
const pages = routes.map((file) => {
  const html = readFileSync(file, "utf8");
  const scripts = new Set(
    Array.from(
      html.matchAll(/<script[^>]+src="[^"]*?\/_next\/([^"?]+\.js)/g),
      (match) => join("out", "_next", decodeURIComponent(match[1])),
    ),
  );
  let js = 0,
    gzip = 0;
  for (const script of scripts) {
    if (!bundles.has(script))
      bundles.set(script, {
        raw: bytes(script),
        gzip: gzipSync(readFileSync(script)).length,
      });
    const size = bundles.get(script);
    js += size.raw;
    gzip += size.gzip;
  }
  return { file, html: bytes(file), js, gzip };
});
console.log({
  routes: routes.length,
  exportBytes: total(files),
  pagefindBytes: total(files.filter((file) => file.includes("pagefind"))),
  scriptBytes: total(files.filter((file) => file.endsWith(".js"))),
});
console.table(
  pages.filter((row) =>
    /^(out\/(?:formulas\/|search\/|library\/)?)index.html$/.test(
      row.file.replaceAll("\\", "/"),
    ),
  ),
);
console.table(pages.sort((a, b) => b.html - a.html).slice(0, 5));
console.table(
  [...bundles]
    .map(([file, size]) => ({ file, ...size }))
    .sort((a, b) => b.raw - a.raw)
    .slice(0, 8),
);
