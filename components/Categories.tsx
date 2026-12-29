"use client";
import { LayoutGrid, List, ArrowRight } from "lucide-react";
import { useState } from "react";
import { href, type Item } from "@/lib/site";
export function Categories({ items }: { items: Item[] }) {
  const [rows, setRows] = useState(false);
  return (
    <section className="browse" id="categories">
      <div className="flex items-center justify-between">
        <h2>Browse by category</h2>
        <div className="toggle">
          <button
            aria-label="Grid view"
            aria-pressed={!rows}
            onClick={() => setRows(false)}
          >
            <LayoutGrid size={16} />
          </button>
          <button
            aria-label="List view"
            aria-pressed={rows}
            onClick={() => setRows(true)}
          >
            <List size={18} />
          </button>
        </div>
      </div>
      <div className={rows ? "tiles rows" : "tiles"}>
        {items.map((r, i) => (
          <a key={r.id} href={href(r.id)}>
            <svg className="mini" aria-hidden="true" viewBox="0 0 60 44">
              <use href={"#diagram" + i} />
            </svg>
            <h3>{r.title}</h3>
            <span>
              {r.count.toLocaleString("en-US")}{" "}
              {r.count === 1 ? "topic" : "topics"}
            </span>
            <ArrowRight size={18} aria-hidden />
          </a>
        ))}
      </div>
    </section>
  );
}
