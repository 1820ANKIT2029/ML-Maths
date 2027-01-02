import { createServer } from "node:http";
import { resolve, sep, extname } from "node:path";
import { readFile } from "node:fs/promises";
import { base } from "../lib/site";
const mime: Record<string, string> = {
  ".js": "text/javascript",
  ".css": "text/css",
  ".html": "text/html; charset=utf-8",
  ".woff2": "font/woff2",
  ".json": "application/json",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
  ".xml": "application/xml",
  ".txt": "text/plain",
};
const root = resolve("out"),
  port = Number(process.env.PORT || 4173);
createServer(async (req, res) => {
  try {
    const path = decodeURIComponent(
      new URL(req.url!, "http://localhost").pathname,
    );
    if (!path.startsWith(base + "/")) throw Error();
    const file = resolve(
      root,
      path.slice(base.length + 1) + (path.endsWith("/") ? "index.html" : ""),
    );
    if (!file.startsWith(root + sep)) throw Error();
    const data = await readFile(file);
    res.writeHead(200, {
      "Content-Type": mime[extname(file)] || "application/octet-stream",
    });
    res.end(data);
  } catch {
    const fallback = await readFile(resolve(root, "404.html")).catch(
      () => "Not found",
    );
    res.writeHead(404, { "Content-Type": mime[".html"] });
    res.end(fallback);
  }
}).listen(port, "127.0.0.1", () =>
  console.log("http://127.0.0.1:" + port + base + "/"),
);
