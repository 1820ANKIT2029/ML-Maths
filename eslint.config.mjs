import next from "eslint-config-next/core-web-vitals";
import ts from "eslint-config-next/typescript";
const config = [
  ...next,
  ...ts,
  {
    ignores: [
      ".next/**",
      "out/**",
      "generated/**",
      "next-env.d.ts",
      "public/**",
      "test-results/**",
    ],
  },
  { rules: { "@next/next/no-html-link-for-pages": "off" } },
];

export default config;
