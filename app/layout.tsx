import "@fontsource-variable/inter/wght.css";
import "./globals.css";
import Shell from "@/components/Shell";
import { roots } from "@/lib/library";
import { origin, base } from "@/lib/site";
import type { Metadata } from "next";
export const metadata: Metadata = {
  icons: { icon: base + "/mark.svg" },
  title: {
    default: "Machine Learning Reference Library",
    template: "%s | ML Reference",
  },
  description:
    "Browse machine learning theory, mathematical prerequisites, algorithms and applications.",
  ...(origin
    ? {
        metadataBase: new URL(origin),
        alternates: { canonical: origin + base + "/" },
      }
    : {}),
  openGraph: {
    type: "website",
    siteName: "ML Reference",
    title: "Machine Learning Reference Library",
    description:
      "Browse machine learning theory, mathematical prerequisites, algorithms and applications.",
    ...(origin ? { url: origin + base + "/" } : {}),
  },
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <script
          dangerouslySetInnerHTML={{
            __html:
              'try{document.documentElement.dataset.theme=localStorage.getItem("ml-theme")||(matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light")}catch{}',
          }}
        />
      </head>
      <body>
        <a className="skip" href="#main">
          Skip to content
        </a>
        <Shell roots={roots} />
        <main id="main" tabIndex={-1}>
          {children}
        </main>
      </body>
    </html>
  );
}
