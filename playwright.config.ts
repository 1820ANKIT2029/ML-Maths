import { defineConfig } from "@playwright/test";
const url =
  "http://127.0.0.1:4184" + (process.env.NEXT_PUBLIC_BASE_PATH || "") + "/";
export default defineConfig({
  testDir: "tests/browser",
  testIgnore: process.env.ML_FIXTURE === "1" ? [] : ["**/article.spec.ts"],
  workers: 1,
  timeout: 45000,
  webServer: {
    env: { PORT: "4184" },
    command: "npm run preview",
    url,
    reuseExistingServer: false,
  },
  use: {
    baseURL: url,
    channel: process.env.PW_CHANNEL || "chrome",
    colorScheme: "light",
  },
});
