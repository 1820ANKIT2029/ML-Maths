# Static deployment

Use Node 22.18 or later for building. Run `npm ci` then `npm run build`. The host serves only the contents of `out/`. Preserve directory indexes, the `_next` directory, `pagefind`, `topics.json`, fonts and `.nojekyll`. Do not use an SPA fallback. Opening individual files with a file URL will not exercise browser fetch or module loading correctly.

## GitHub Pages

1. In [repository Pages settings](https://github.com/1820ANKIT2029/ML-Maths/settings/pages), choose **GitHub Actions** under **Build and deployment → Source**.
2. Push the application, content, lockfile and [Pages workflow](../.github/workflows/pages.yml) to `main`. Subsequent pushes to `main` publish automatically. To redeploy manually, open **Actions → Deploy ML Reference to GitHub Pages → Run workflow** and select `main`.
3. Open the deployment URL in the completed workflow. The default project URL is [1820ankit2029.github.io/ML-Maths/](https://1820ankit2029.github.io/ML-Maths/).

The build job reads the Pages origin and base path, installs locked dependencies, runs type checks, linting and unit tests, then builds and verifies the export. Only `out/` is uploaded. The separate deployment job uses the built-in GitHub token. Keep generated files out of Git.

## Build settings

Set environment variables in the shell or build service so ingestion, Next and the export verifier all see the same values.

| Variable | Meaning |
| --- | --- |
| NEXT_PUBLIC_BASE_PATH | Empty at the origin root. Use a leading slash and no final slash for a repository mount |
| NEXT_PUBLIC_SITE_URL | Absolute deployment origin without a path. Enables canonical metadata and an absolute sitemap |
| NEXT_PUBLIC_REPO | GitHub repository URL. Defaults to the configured source remote. An empty value hides the link |
| PORT | Optional local preview port, default 4173 |

For example, a PowerShell build for a GitHub project site would use the following settings. Confirm the Pages origin with the hosting configuration first.

```powershell
$env:NEXT_PUBLIC_SITE_URL = "https://1820ankit2029.github.io"
$env:NEXT_PUBLIC_BASE_PATH = "/ML-Maths"
npm run build
npm run e2e
npm run preview
```

Open [the local subpath preview](http://127.0.0.1:4173/ML-Maths/). Use a new shell or clear the two variables before building a root deployment. When no public origin is supplied, the verifier still emits robots.txt and omits absolute sitemap and canonical URLs.

For Cloudflare Pages or Netlify, set the build command to `npm run build` and the publish directory to `out`. Use an empty base path for a root deployment. Set the origin to the final host and rebuild after any path or domain change. Preserve the case of every URL.

## Validation

Serve `404.html` for unknown routes with HTTP status 404. The local preview does this for missing files. Keep the origin and prefix identical across build and verify. The verifier checks canonical and Open Graph URLs for a configured origin before writing the sitemap. Without an origin, the preview deliberately omits absolute metadata. Check the host's compression and caching separately. Use long immutable caching for content-hashed assets only. Refresh HTML, branch lists, the topic catalog and Pagefind metadata together.

`npm run e2e` launches the preview server for the current export on port 4184. Keep the same base path used for the build. Chrome tests exercise discovery, theme persistence, keyboard control, bookmarks, history, responsive layouts and selected axe checks. The test fixture command uses a local origin and a repository prefix. Always follow it with the normal production build.

Publish a complete export atomically. Revalidate HTML, topic metadata and Pagefind files together so that a cached index does not point at older pages. No database, runtime Node server, API credentials or account system is needed.
