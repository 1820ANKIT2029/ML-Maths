import { execFileSync } from "node:child_process";
const env = {
  ...process.env,
  ML_FIXTURE: "1",
  NEXT_PUBLIC_BASE_PATH: "/ML-Maths",
  NEXT_PUBLIC_SITE_URL:
    "http://127.0.0.1:" + (process.env.ML_PREVIEW_PORT || "4184"),
};
for (const task of ["build", "e2e"])
  execFileSync(process.execPath, [process.env.npm_execpath, "run", task], {
    env,
    stdio: "inherit",
  });
