"use client";
import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import type { Heading } from "@/lib/site";
import { read, save } from "@/lib/browser";

export function Enhancements() {
  useEffect(() => {
    async function copy(e: MouseEvent) {
      const button = (e.target as HTMLElement).closest<HTMLButtonElement>(
        "button[data-copy]",
      );
      if (!button) return;
      try {
        await navigator.clipboard.writeText(button.dataset.copy!);
        button.innerText = "Copied";
      } catch {
        window.prompt("Copy LaTeX", button.dataset.copy);
      }
      setTimeout(() => (button.innerText = "Copy LaTeX"), 1500);
    }
    document.addEventListener("click", copy);
    const controller = new AbortController();
    document
      .querySelectorAll<HTMLInputElement>("[data-task]")
      .forEach((input) => {
        const key = "revision:" + input.dataset.task;
        input.checked = read(key, false);
        input.addEventListener("change", () => save(key, input.checked), {
          signal: controller.signal,
        });
      });
    const roots: ReturnType<typeof createRoot>[] = [];
    let live = true;
    const watcher = new IntersectionObserver((entries) =>
      entries.forEach(async (e) => {
        if (!e.isIntersecting) return;
        watcher.unobserve(e.target);
        const kind = e.target.getAttribute("data-lab");
        if (kind) {
          const { Lab } = await import("./Lab");
          if (!live) return;
          const root = createRoot(e.target);
          roots.push(root);
          root.render(<Lab kind={kind} />);
          return;
        }
        const { Chart } = await import("./Chart");
        if (!live) return;
        const root = createRoot(e.target);
        roots.push(root);
        root.render(
          <Chart data={JSON.parse(e.target.getAttribute("data-chart")!)} />,
        );
      }),
    );
    document
      .querySelectorAll("[data-chart], [data-lab]")
      .forEach((el) => watcher.observe(el));
    return () => {
      live = false;
      controller.abort();
      document.removeEventListener("click", copy);
      watcher.disconnect();
      roots.forEach((r) => r.unmount());
    };
  }, []);
  return null;
}
export function Contents({ headings }: { headings: Heading[] }) {
  const [active, set] = useState(headings[0]?.id);
  useEffect(() => {
    const update = () =>
      set(
        headings
          .filter(
            (h) =>
              (document.getElementById(h.id)?.getBoundingClientRect().top ??
                Infinity) < 140,
          )
          .at(-1)?.id ?? headings[0]?.id,
      );
    update();
    window.addEventListener("scroll", update, { passive: true });
    return () => window.removeEventListener("scroll", update);
  }, [headings]);
  return headings.length ? (
    <nav aria-label="On this page" className="toc">
      <h2>On this page</h2>
      {headings.map((h) => (
        <a
          key={h.id}
          aria-current={active === h.id ? "location" : undefined}
          style={{ paddingLeft: 12 + (h.depth - 2) * 12 }}
          href={"#" + h.id}
        >
          {h.text}
        </a>
      ))}
    </nav>
  ) : null;
}
