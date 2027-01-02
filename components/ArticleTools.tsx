"use client";
import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import type { Heading } from "@/lib/site";
import { read, save } from "@/lib/browser";
import { enhanceImplementation } from "@/lib/implementation";

export function Enhancements() {
  useEffect(() => {
    async function copy(e: MouseEvent) {
      const target = e.target as HTMLElement;
      const texBtn = target.closest<HTMLButtonElement>("button[data-copy]");
      if (texBtn) {
        const value = texBtn.dataset.copy!;
        try {
          await navigator.clipboard.writeText(value);
          texBtn.dataset.copied = "true";
          texBtn.setAttribute("aria-label", "LaTeX copied");
          texBtn.setAttribute("title", "Copied");
        } catch {
          window.prompt("Copy LaTeX", value);
        }
        setTimeout(() => {
          delete texBtn.dataset.copied;
          texBtn.setAttribute("aria-label", "Copy LaTeX");
          texBtn.setAttribute("title", "Copy LaTeX");
        }, 1500);
        return;
      }
      const codeBtn = target.closest<HTMLButtonElement>(
        "button[data-copy-code]",
      );
      if (codeBtn) {
        const value = codeBtn
          .closest("figure")
          ?.querySelector("pre code")?.textContent;
        if (!value) return;
        try {
          await navigator.clipboard.writeText(value);
          codeBtn.innerText = "Copied";
          codeBtn.dataset.copied = "true";
          codeBtn.setAttribute("aria-label", "Code copied");
        } catch {
          window.prompt("Copy code", value);
        }
        setTimeout(() => {
          codeBtn.innerText = "Copy";
          delete codeBtn.dataset.copied;
          codeBtn.setAttribute("aria-label", "Copy code");
        }, 1600);
      }
    }
    document.addEventListener("click", copy);
    const controller = new AbortController();
    const implementation = document.querySelector<HTMLElement>(
      ".article > h2#implementation",
    );
    if (implementation)
      enhanceImplementation(implementation, controller.signal);
    document
      .querySelectorAll<HTMLInputElement>("[data-task]")
      .forEach((input) => {
        const key = "revision:" + input.dataset.task;
        input.checked = read(key, false);
        input.addEventListener("change", () => save(key, input.checked), {
          signal: controller.signal,
        });
      });
    document.querySelectorAll(".revision-progress").forEach((header) => {
      const group = header.closest(".revision-tasks")!;
      const meter = header.querySelector("progress")!;
      const count = header.querySelector("output")!;
      function refresh() {
        meter.value = group.querySelectorAll("[data-task]:checked").length;
        count.value = meter.value + "/" + meter.max;
      }
      refresh();
      group.addEventListener("change", refresh, { signal: controller.signal });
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
export function ReadingProgress() {
  const bar = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const article = document.querySelector("article");
    if (!article) return;
    let raf = 0;
    function update() {
      raf = 0;
      const rect = article!.getBoundingClientRect();
      const total = Math.max(1, rect.height - window.innerHeight);
      const passed = Math.min(total, Math.max(0, -rect.top));
      if (bar.current)
        bar.current.style.transform = "scaleX(" + passed / total + ")";
    }
    function schedule() {
      if (!raf) raf = requestAnimationFrame(update);
    }
    update();
    const observer = new ResizeObserver(schedule);
    observer.observe(article);
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule, { passive: true });
    return () => {
      if (raf) cancelAnimationFrame(raf);
      observer.disconnect();
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
    };
  }, []);
  return <div className="read-progress" aria-hidden="true" ref={bar} />;
}
export function Contents({ headings }: { headings: Heading[] }) {
  const [active, set] = useState(headings[0]?.id);
  const [open, toggle] = useState(false);
  const [review, setReview] = useState(false);
  const revision = headings.filter((h) =>
    /\b(revision|review|summary|definitions?|formulas?|formulation|notation|intuition|interpretation|assumptions?|advantages?|limitations?|pitfalls?|mistakes?|failure cases?|interview|exercises?|practice|quiz|key points|takeaways?)\b/i.test(
      h.text,
    ),
  );
  const toc = useRef<HTMLElement>(null);
  useEffect(() => {
    const panel = toc.current;
    const link = panel?.querySelector<HTMLElement>("[aria-current]");
    if (!panel || !link || panel.scrollHeight <= panel.clientHeight) return;
    const top =
      link.getBoundingClientRect().top - panel.getBoundingClientRect().top;
    if (top < 0 || top + link.offsetHeight > panel.clientHeight)
      panel.scrollTop += top - panel.clientHeight / 2;
  }, [active, review]);
  useEffect(() => {
    const sections = headings
      .map((h) => document.getElementById(h.id))
      .filter((el) => el !== null);
    if (!sections.length) return;
    let offsets: { id: string; y: number }[] = [];
    let padding = 0;
    function update() {
      if (!offsets.length) return;
      const threshold = window.scrollY + padding;
      let low = 0,
        high = offsets.length;
      while (low < high) {
        const mid = Math.floor((low + high) / 2);
        if (offsets[mid].y <= threshold) low = mid + 1;
        else high = mid;
      }
      set(offsets[Math.max(0, low - 1)].id);
    }
    function measure() {
      padding =
        parseFloat(
          getComputedStyle(document.documentElement).scrollPaddingTop,
        ) + 12;
      offsets = sections
        .filter((el) => el.getClientRects().length)
        .map((el) => ({
          id: el.id,
          y: el.getBoundingClientRect().top + window.scrollY,
        }));
      update();
    }
    const observer = new ResizeObserver(measure);
    observer.observe(document.querySelector("article")!);
    measure();
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", measure);
    document.addEventListener("studysectionchange", measure);
    return () => {
      observer.disconnect();
      window.removeEventListener("scroll", update);
      window.removeEventListener("resize", measure);
      document.removeEventListener("studysectionchange", measure);
    };
  }, [headings]);
  return headings.length ? (
    <nav aria-label="On this page" className="toc" ref={toc}>
      <h2>On this page</h2>
      <button
        className="btn"
        aria-expanded={open}
        aria-controls="section-links"
        onClick={() => toggle(!open)}
      >
        On this page {open ? "−" : "+"}
      </button>
      <div id="section-links" data-open={open}>
        {!!revision.length && revision.length < headings.length && (
          <button
            className="revision-filter"
            aria-pressed={review}
            onClick={() => setReview(!review)}
          >
            {review ? "Show all sections" : "Revision sections"} ·{" "}
            {review ? headings.length : revision.length}
          </button>
        )}
        {(review ? revision : headings).map((h) => (
          <a
            key={h.id}
            aria-current={active === h.id ? "location" : undefined}
            style={{ paddingLeft: 12 + (h.depth - 2) * 12 }}
            onClick={() => toggle(false)}
            href={"#" + h.id}
          >
            {h.text}
          </a>
        ))}
        <a className="back-top" href="#main" onClick={() => toggle(false)}>
          ↑ Back to top
        </a>
      </div>
    </nav>
  ) : null;
}
