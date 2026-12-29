"use client";
import { useEffect, useState } from "react";
import { Bookmark } from "lucide-react";
import { read, save, topics, type Entry } from "@/lib/browser";
import { href } from "@/lib/site";
type Data = {
  bookmarks: string[];
  history: string[];
  progress: Record<string, number>;
};
const get = () =>
  read<Data>("reading", { bookmarks: [], history: [], progress: {} });
export function Track({ id, article }: { id: string; article: boolean }) {
  const [saved, set] = useState(false);
  useEffect(() => {
    const data = get();
    data.history = [id, ...data.history.filter((i) => i !== id)];
    save("reading", data);
    const timer = setTimeout(() => set(data.bookmarks.includes(id)), 0);
    function record() {
      if (!article) return;
      const el = document.querySelector(".article")?.getBoundingClientRect();
      if (!el) return;
      const current = get();
      current.progress[id] = Math.max(
        current.progress[id] || 0,
        Math.min(100, Math.round((100 * (innerHeight - el.top)) / el.height)),
      );
      save("reading", current);
    }
    window.addEventListener("pagehide", record);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("pagehide", record);
    };
  }, [id, article]);
  return (
    <button
      className="icon"
      title="Bookmark"
      aria-label="Bookmark topic"
      aria-pressed={saved}
      onClick={() => {
        const data = get();
        data.bookmarks = saved
          ? data.bookmarks.filter((i) => i !== id)
          : [id, ...data.bookmarks];
        if (save("reading", data)) set(!saved);
      }}
    >
      <Bookmark fill={saved ? "var(--accent)" : "none"} />
    </button>
  );
}
export function Recent({
  mode = "recent",
}: {
  mode?: "recent" | "history" | "bookmarks";
}) {
  const [data, update] = useState<Data>();
  const [list, index] = useState<Entry[]>([]);
  const [message, notify] = useState("");
  useEffect(() => {
    topics().then((items) => {
      index(items);
      update(get());
    });
  }, []);
  if (!data) return null;
  const ids = mode === "recent" ? data.history.slice(0, 3) : data[mode];
  if (mode === "recent" && !ids.length) return null;
  return (
    <section>
      {mode === "recent" && <h2>Continue reading</h2>}
      {!ids.length && (
        <p>
          {mode === "history"
            ? "Visit a topic to start your history."
            : "Select the bookmark icon on a topic to save it here."}
        </p>
      )}
      {ids.map((id) => (
        <a key={id} href={href(id)} className="list-row">
          {list.find((i) => i.id === id)?.title || id}
          {data.progress[id] !== undefined && (
            <small>{data.progress[id]}% viewed</small>
          )}
        </a>
      ))}
      {mode === "history" && (
        <>
          <h2>Personal data</h2>
          <p>
            History, bookmarks and reading progress stay in this browser.
            Importing a file replaces these lists. Progress records how much of
            an article has appeared on screen.
          </p>
          <a
            className="btn"
            download="ml-reading.json"
            href={
              "data:application/json;charset=utf-8," +
              encodeURIComponent(JSON.stringify(data))
            }
          >
            Export JSON
          </a>
          <label className="block mt-4">
            Import JSON{" "}
            <input
              type="file"
              accept=".json"
              onChange={async (e) => {
                const file = e.target.files?.[0];
                if (!file) return;
                try {
                  const parsed = JSON.parse(await file.text());
                  const valid = (id: string) => list.some((t) => t.id === id);
                  if (
                    ![parsed.history, parsed.bookmarks].every(
                      (a) => Array.isArray(a) && a.every(valid),
                    ) ||
                    !parsed.progress ||
                    Array.isArray(parsed.progress) ||
                    typeof parsed.progress !== "object" ||
                    !Object.entries(parsed.progress).every(
                      ([id, n]) =>
                        valid(id) &&
                        typeof n === "number" &&
                        n >= 0 &&
                        n <= 100,
                    )
                  )
                    throw Error();
                  if (!save("reading", parsed)) throw Error();
                  update(parsed);
                  notify("Reading data imported.");
                } catch {
                  notify("Import failed. Check the file and topic IDs.");
                }
              }}
            />
          </label>
          <p role="status">{message}</p>
        </>
      )}
    </section>
  );
}
