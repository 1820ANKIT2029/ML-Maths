"use client";

import { base } from "@/lib/site";

export default function PageError({ retry }: { retry: () => void }) {
  return (
    <div className="tool">
      <h1>This page could not load</h1>
      <div className="links">
        <button className="btn" onClick={retry}>
          Try again
        </button>
        <a href={base + "/library/"}>Browse categories</a>
      </div>
    </div>
  );
}
